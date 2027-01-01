// Texture storage, uploads, views and sampler states.
#import "gl/texture.h"
#include "gl/internal_shaders.h"
#include <cmath>
#include <mutex>
#include "mtl/compress.h"
#include "mtl/spi.h"
#include "util/log.h"
#include "util/live_settings.h"
#include "util/stats.h"

namespace mgl {

// Highest anisotropy samplers get: 16, 4 with TURBOHAX, 2 with SPEEDDEMON.
static int maxAnisotropyCap() {
    static const int cap = [] {
        Device* d = Device::get();
        return d && d->caps.speedDemon() ? 2 : d && d->caps.turbo() ? 4 : 16;
    }();
    return cap;
}


Texture::~Texture() {
    if (hasHandle && buffer) --buffer->handleRefs;
    dropViews();
    if (iosurface) CFRelease(iosurface);
    if (mtl) Device::get()->releaseAfter(mtl, std::max(lastUse, lastGpuWrite));
    if (sparse && mtl && !viewParent) {
        Device::get()->sparseTextures--;
        releaseSparseTiles(this, std::max(lastUse, lastGpuWrite));
        Device::get()->retainSparse(mtl, std::max(lastUse, lastGpuWrite));
        if (sparseRead) {
            Device::get()->releaseAfter(sparseRead, std::max(lastUse, lastGpuWrite));
            Device::get()->retainSparse(sparseRead, std::max(lastUse, lastGpuWrite));
        }
    }
    if (fbSnapshot) Device::get()->releaseAfter(fbSnapshot, std::max(lastUse, lastGpuWrite));
    if (msShadow) Device::get()->releaseAfter(msShadow, std::max(lastUse, lastGpuWrite));
    for (auto& [k, v] : fbSnapshotViews) Device::get()->retainUntil(v, std::max(lastUse, lastGpuWrite));
}

void Texture::dropViews() {
    Device* d = Device::get();
    if (hasHandle) d->handleViewEpoch.fetch_add(1, std::memory_order_relaxed);
    uint64_t s = std::max(lastUse, lastGpuWrite);
    for (auto& [k, v] : views) d->retainUntil(v, s);
    @autoreleasepool {  // views whose last use completed are deallocated here (mtl/device.h)
        views.clear();
    }
    sampleMemo.valid = false;
}

Renderbuffer::~Renderbuffer() {
    if (mtl) Device::get()->releaseAfter(mtl, lastUse);
}

bool SamplerState::operator==(const SamplerState& o) const { return memcmp(this, &o, sizeof *this) == 0; }

static int mipCount(int w, int h, int d) {
    int m = std::max(w, std::max(h, d));
    int n = 1;
    while (m > 1) {
        m >>= 1;
        n++;
    }
    return n;
}

MTLTextureType mtlTextureType(GLenum target, int samples) {
    switch (target) {
    case GL_TEXTURE_1D: return MTLTextureType2D;
    case GL_TEXTURE_1D_ARRAY: return MTLTextureType2DArray;
    case GL_TEXTURE_2D: case GL_TEXTURE_RECTANGLE: return MTLTextureType2D;
    case GL_TEXTURE_3D: return MTLTextureType3D;
    case GL_TEXTURE_2D_ARRAY: return MTLTextureType2DArray;
    case GL_TEXTURE_CUBE_MAP: return MTLTextureTypeCube;
    case GL_TEXTURE_CUBE_MAP_ARRAY: return MTLTextureTypeCubeArray;
    case GL_TEXTURE_2D_MULTISAMPLE: return MTLTextureType2DMultisample;
    case GL_TEXTURE_2D_MULTISAMPLE_ARRAY: return MTLTextureType2DMultisampleArray;
    case GL_TEXTURE_BUFFER: return MTLTextureTypeTextureBuffer;
    default: return MTLTextureType2D;
    }
}

// Layers (Metal "slices" excluding cube faces) for a level-0 spec.
static int specLayers(const Texture* t, const TexImageLevel& l) {
    switch (t->target) {
    case GL_TEXTURE_1D_ARRAY: return l.height;
    case GL_TEXTURE_2D_ARRAY: case GL_TEXTURE_2D_MULTISAMPLE_ARRAY: return l.depth;
    case GL_TEXTURE_CUBE_MAP_ARRAY: return l.depth / 6;
    default: return 1;
    }
}

static void specDims(const Texture* t, const TexImageLevel& l, int& w, int& h, int& d) {
    w = l.width;
    h = l.height;
    d = 1;
    switch (t->target) {
    case GL_TEXTURE_1D: h = 1; break;
    case GL_TEXTURE_1D_ARRAY: h = 1; break;
    case GL_TEXTURE_3D: d = l.depth; break;
    default: break;
    }
}

// First defined image of a level (cube maps: any face; faces may be specified in any order).
static const TexImageLevel* definedImage(const Texture* t, int level) {
    int faces = t->target == GL_TEXTURE_CUBE_MAP ? 6 : 1;
    for (int f = 0; f < faces; f++)
        if (t->levels[f][level].defined()) return &t->levels[f][level];
    return nullptr;
}

int textureStorageLevelFor(const Texture* t) {
    // Level whose spec defines the storage: level 0 if defined, else the base level.
    if (t->immutable || definedImage(t, 0)) return 0;
    int b = std::clamp(t->baseLevel, 0, Texture::kMaxLevels - 1);
    if (definedImage(t, b)) return b;
    for (int l = 0; l < Texture::kMaxLevels; l++)
        if (definedImage(t, l)) return l;
    return -1;
}

// Metal reports wrong residency (sparse_sample().resident()) for shader-writable placement sparse
// textures whose tiles aren't square (2- and 8-byte texels); the read-only twin of such a texture,
// mapped to the same tiles (the memory layout is the same), reports it correctly.
static id<MTLTexture> sparseReadAlias(Context* ctx, MTLTextureDescriptor* td, id<MTLTexture> tex) {
    if (!(td.usage & MTLTextureUsageShaderWrite)) return nil;
    MTLSize ts = [ctx->dev->mtl sparseTileSizeWithTextureType:tex.textureType pixelFormat:tex.pixelFormat sampleCount:tex.sampleCount
                                              sparsePageSize:Device::kSparsePageSize];
    if (ts.width == ts.height) return nil;
    MTLTextureDescriptor* rd = [td copy];
    rd.usage = MTLTextureUsageShaderRead | (td.usage & MTLTextureUsagePixelFormatView);
    id<MTLTexture> r = [ctx->dev->mtl newTextureWithDescriptor:rd];
    if (!r || r.firstMipmapInTail != tex.firstMipmapInTail || r.tailSizeInBytes != tex.tailSizeInBytes) return nil;
    ctx->dev->makeResident(r);
    return r;
}

bool imageFitsStorage(const Texture* t, const TexImageLevel& L, int level) {
    if (!t->storageFmt || L.fmt != t->storageFmt || level >= t->storageLevels) return false;
    int w, h, d;
    specDims(t, L, w, h, d);
    return w == std::max(1, t->storageW >> level) && h == std::max(1, t->storageH >> level) && d == std::max(1, t->storageD >> level) &&
           specLayers(t, L) == t->storageLayers;
}

Texture* looseImage(Context* ctx, Texture* t, int face, int level) {
    if (t->immutable || t->viewParent || t->iosurface || t->samples > 0 || t->target == GL_TEXTURE_BUFFER) return nullptr;
    const TexImageLevel& L = t->levels[face][level];
    if (!L.defined() || imageFitsStorage(t, L, level)) return nullptr;
    Ref<Texture>& own = t->looseImages[face << 8 | level];
    if (!own) {
        own = new Texture();
        own->target = t->target == GL_TEXTURE_CUBE_MAP ? GL_TEXTURE_2D : t->target;
        own->levels[0][0] = L;
        own->immutable = true;
        own->immutableLevels = 1;
    }
    return ensureTextureStorage(ctx, own.get()) ? own.get() : nullptr;
}

// Moves the images that fit the new storage into it.
static void adoptLooseImages(Context* ctx, Texture* t) {
    for (auto it = t->looseImages.begin(); it != t->looseImages.end();) {
        const int face = it->first >> 8, level = it->first & 0xff;
        const TexImageLevel& L = t->levels[face][level];
        Texture* own = it->second.get();
        if (!imageFitsStorage(t, L, level)) {
            ++it;
            continue;
        }
        if (own->mtl) {
            if (own->bitExact) requireBitExact(ctx, t);
            id<MTL4ComputeCommandEncoder> e = ctx->computeEncoder();
            const NSUInteger slices = t->target == GL_TEXTURE_CUBE_MAP ? 1 : (NSUInteger)std::max(1, specLayers(t, L)) * (t->isCube() ? 6 : 1);
            [e copyFromTexture:own->mtl sourceSlice:0 sourceLevel:0 toTexture:t->mtl destinationSlice:face destinationLevel:level
                    sliceCount:slices levelCount:1];
            [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit | MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            markTextureWrite(ctx, own);
            markTextureWrite(ctx, t);
        }
        it = t->looseImages.erase(it);
    }
}

bool ensureTextureStorage(Context* ctx, Texture* t) {
    if (t->target == GL_TEXTURE_BUFFER) return ensureBufferTexture(ctx, t);
    if (t->viewParent) {
        // A view follows its root's storage, which may have been reallocated (format view /
        // shader write usage): recreate the Metal view when its parent changed.
        Texture* root = t->viewParent.get();
        if (!ensureTextureStorage(ctx, root) || !t->storageFmt) return t->mtl != nil;
        if (t->mtl && t->mtl.parentTexture == root->mtl) return true;
        MTLTextureType vt = mtlTextureType(t->target, root->samples);
        id<MTLTexture> v = [root->mtl newTextureViewWithPixelFormat:t->storageFmt->mtl textureType:vt
                                                             levels:NSMakeRange(t->viewMinLevel, t->viewNumLevels)
                                                             slices:NSMakeRange(t->viewMinLayer, vt == MTLTextureType3D ? 1 : t->viewNumLayers)];
        if (!v) return t->mtl != nil;
        if (t->mtl) ctx->dev->retainUntil(t->mtl, std::max(t->lastUse, t->lastGpuWrite));
        t->dropViews();
        t->mtl = v;
        return true;
    }
    if (t->iosurface) {
        if (!t->storageDirty && t->mtl) return true;
        // Respecified: the texture leaves the surface (new storage, as on Apple's OpenGL).
        if (t->mtl) ctx->dev->releaseAfter(t->mtl, std::max(t->lastUse, t->lastGpuWrite));
        t->mtl = nil;
        t->storageFmt = nullptr;
        CFRelease(t->iosurface);
        t->iosurface = nullptr;
        t->iosurfacePlane = 0;
    }
    if (!t->storageDirty && t->mtl) return true;
    int ref = textureStorageLevelFor(t);
    if (ref < 0) return false;
    const TexImageLevel& L = t->immutable ? t->levels[0][ref] : *definedImage(t, ref);
    int w, h, d;
    specDims(t, L, w, h, d);
    w = std::max(1, w << ref);
    if (t->target != GL_TEXTURE_1D && t->target != GL_TEXTURE_1D_ARRAY) h = std::max(1, h << ref);
    if (t->target == GL_TEXTURE_3D) d = std::max(1, d << ref);
    int layers = specLayers(t, L);
    const FormatInfo* fmt = L.fmt;
    int levels;
    if (t->immutable) levels = t->immutableLevels;
    else if (t->samples > 0 || t->target == GL_TEXTURE_RECTANGLE) levels = 1;
    else {
        levels = mipCount(w, (t->target == GL_TEXTURE_1D || t->target == GL_TEXTURE_1D_ARRAY) ? 1 : h, d);
    }
    bool same = t->mtl && t->storageFmt == fmt && t->storageW == w && t->storageH == h && t->storageD == d &&
                t->storageLayers == layers && t->storageLevels == levels;
    if (same) {
        t->storageDirty = false;
        return true;
    }
    MTLTextureDescriptor* td = [MTLTextureDescriptor new];
    td.textureType = mtlTextureType(t->target, t->samples);
    td.pixelFormat = fmt->mtl;
    td.width = w;
    td.height = h;
    td.depth = d;
    td.arrayLength = std::max(1, layers);
    td.mipmapLevelCount = levels;
    if (t->samples > 0) td.sampleCount = t->samples;
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    MTLTextureUsage usage = MTLTextureUsageShaderRead;
    if (fmt->renderable) usage |= MTLTextureUsageRenderTarget;
    if (t->needsShaderWrite) {
        usage |= MTLTextureUsageShaderWrite;
        // Metal allows texture atomics only on 32-bit integer single-channel formats.
        if (fmt->mtl == MTLPixelFormatR32Uint || fmt->mtl == MTLPixelFormatR32Sint) usage |= MTLTextureUsageShaderAtomic;
    }
    if (fmt->srgb || t->needsFormatView || fmt->kind == FmtKind::DepthStencil) usage |= MTLTextureUsagePixelFormatView;
    const bool sparse = t->sparse && t->immutable && ctx->dev->caps.sparse;
    if (sparse) {
        usage |= sparseTextureUsage(fmt);
        td.placementSparsePageSize = Device::kSparsePageSize;
        // With bindless images, two mappings of a non-square tile can
        // fault the AGX queue after decommit. Keep one sparse mapping and
        // use imageSliceCopy for writable image bindings in that case.
        if ((usage & MTLTextureUsageShaderWrite) && t->target == GL_TEXTURE_2D && envFlagCached("METALGLDRV_EXPERIMENTAL_BINDLESS", false)) {
            auto ts = [ctx->dev->mtl sparseTileSizeWithTextureType:td.textureType pixelFormat:td.pixelFormat sampleCount:1 sparsePageSize:Device::kSparsePageSize];
            if (ts.width != ts.height) usage &= ~MTLTextureUsageShaderWrite;
        }
        if (t->samples > 0) {
            td.textureType = MTLTextureType2DArray;
            td.arrayLength = std::max(1, layers) * t->samples;
            td.sampleCount = 1;
            t->msArray = true;
        }
    }
    // Metal only permits atomic exchange on integer textures. Back a writable
    // bindless R32F image with the same bits in R32Uint storage and keep the
    // float view for ordinary sampling, rendering, image loads and stores.
    bool atomicFloat = fmt->mtl == MTLPixelFormatR32Float && t->needsShaderWrite && !sparse &&
                       !t->samples && envFlagCached("METALGLDRV_EXPERIMENTAL_BINDLESS", false);
    if (atomicFloat) {
        td.pixelFormat = MTLPixelFormatR32Uint;
        usage |= MTLTextureUsageShaderAtomic | MTLTextureUsagePixelFormatView;
    }
    td.usage = usage;
    // 32-bit float formats get no "GPU-optimized" layout (lossless compression): engines keep G-buffer data in them
    // (depth, packed normals) and fetch it at scattered places, where the compressed layout costs several times the
    // memory traffic: Unigine Heaven's SSAO (32 scattered texelFetches of an RG32F buffer per pixel) runs 1.6x as
    // fast, the whole benchmark ~9%. Without compression everywhere, render target loads and stores cost more than
    // that saves (SuperTuxKart -17%). METALGLDRV_GPU_OPTIMIZED_TEXTURES=1 keeps Metal's default for these too.
    // Formats the compression doesn't round-trip get none either for bit-exact textures (requireBitExact).
    bool f32 = fmt->mtl == MTLPixelFormatR32Float || fmt->mtl == MTLPixelFormatRG32Float || fmt->mtl == MTLPixelFormatRGBA32Float;
    if ((f32 && !live::optimizedTextures.enabled()) || (!losslessCompressionSafe(fmt->mtl) && t->bitExact))
        td.allowGPUOptimizedContents = NO;
    id<MTLTexture> nt = [ctx->dev->mtl newTextureWithDescriptor:td];
    if (atomicFloat) nt = [nt newTextureViewWithPixelFormat:MTLPixelFormatR32Float];
    if (nt && g_statsEnabled) statAddCaller("newTexture KB", __builtin_return_address(0), nt.allocatedSize >> 10);
    if (!nt) {
        ctx->setError(GL_OUT_OF_MEMORY, "texture allocation failed (%dx%dx%d, %d layers, %d levels, fmt %d)", w, h, d, layers, levels, (int)fmt->mtl);
        return false;
    }
    if (!t->label.empty()) nt.label = @(t->label.c_str());
    ctx->dev->makeResident(nt);
    id<MTLTexture> old = t->mtl;
    // Migrate compatible contents from the previous storage.
    if (old && t->storageFmt == fmt && old.textureType == nt.textureType && old.sampleCount == nt.sampleCount) {
        id<MTL4ComputeCommandEncoder> e = ctx->computeEncoder();
        int faces = t->target == GL_TEXTURE_CUBE_MAP ? 6 : 1;
        for (int l = 0; l < std::min((int)old.mipmapLevelCount, levels); l++) {
            int ow = std::max(1, (int)old.width >> l), oh = std::max(1, (int)old.height >> l);
            int nw = std::max(1, w >> l), nh = std::max(1, h >> l);
            if (ow != nw || oh != nh) continue;
            int slices = std::min((int)old.arrayLength, std::max(1, layers)) * faces;
            if (t->target == GL_TEXTURE_CUBE_MAP_ARRAY) slices = std::min((int)old.arrayLength, layers) * 6;
            [e copyFromTexture:old sourceSlice:0 sourceLevel:l toTexture:nt destinationSlice:0 destinationLevel:l sliceCount:slices levelCount:1];
        }
        [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit | MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
        ctx->dev->releaseAfter(old, ctx->serial());
    } else if (old) {
        ctx->dev->releaseAfter(old, std::max(t->lastUse, t->lastGpuWrite));
    }
    t->mtl = nt;
    t->storageFmt = fmt;
    t->storageW = w;
    t->storageH = h;
    t->storageD = d;
    t->storageLayers = layers;
    t->storageLevels = levels;
    t->storageDirty = false;
    if (sparse) {
        t->sparseLevels = std::min(levels, (int)nt.firstMipmapInTail);
        if (!old) ctx->dev->sparseTextures++;
        t->sparseRead = sparseReadAlias(ctx, td, nt);
    }
    t->dropViews();
    t->lastUse = ctx->serial();
    if (!t->looseImages.empty()) adoptLooseImages(ctx, t);
    return true;
}

bool textureFromIOSurface(Context* ctx, Texture* t, GLenum internalFormat, const FormatInfo* f, int w, int h, IOSurfaceRef surface,
                          uint32_t plane) {
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f->mtl width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    // Every usage it may need later, since this storage can't be reallocated: image stores, format views.
    const MTLTextureUsage base = MTLTextureUsageShaderRead | (f->renderable ? MTLTextureUsageRenderTarget : 0);
    td.usage = base | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    id<MTLTexture> nt = [ctx->dev->mtl newTextureWithDescriptor:td iosurface:surface plane:plane];
    if (!nt) {
        td.usage = base;
        nt = [ctx->dev->mtl newTextureWithDescriptor:td iosurface:surface plane:plane];
    }
    if (!nt) return false;
    if (!t->label.empty()) nt.label = @(t->label.c_str());
    ctx->dev->makeResident(nt);
    if (t->mtl) ctx->dev->releaseAfter(t->mtl, std::max(t->lastUse, t->lastGpuWrite));
    if (t->iosurface) CFRelease(t->iosurface);
    for (auto& face : t->levels)
        for (auto& L : face) L = TexImageLevel();
    t->levels[0][0] = TexImageLevel{w, h, 1, internalFormat, f};
    t->specVersion++;
    t->mtl = nt;
    t->storageFmt = f;
    t->storageW = w;
    t->storageH = h;
    t->storageD = 1;
    t->storageLayers = 1;
    t->storageLevels = 1;
    t->storageDirty = false;
    t->needsShaderWrite = (td.usage & MTLTextureUsageShaderWrite) != 0;
    t->needsFormatView = (td.usage & MTLTextureUsagePixelFormatView) != 0;
    t->iosurface = (void*)CFRetain(surface);
    t->iosurfacePlane = plane;
    t->dropViews();
    t->lastUse = t->lastGpuWrite = ctx->serial();
    return true;
}

bool ensureBufferTexture(Context* ctx, Texture* t) {
    if (!t->buffer || !t->buffer->mtl) return false;
    const FormatInfo* f = formatInfo(t->bufferFormat);
    if (!f) return false;
    Buffer* b = t->buffer.get();
    bool rgb32 = bufferTexelBytes(f) == 12;
    // Metal can't view a sparse buffer as a texture: sample a copy of its committed part instead
    // (texels past it read as zero, as uncommitted memory does).
    bool copied = rgb32 || b->sparse;
    if (t->mtl && t->bufferGeneration == b->generation &&
        (!copied || (!b->mappedForWrite() && t->expandedVersion == b->contentVersion && t->expandedGpuWrite == b->lastGpuWrite)))
        return true;
    GLsizeiptr size = t->bufferSize < 0 ? b->size - t->bufferOffset : t->bufferSize;
    size = std::min<GLsizeiptr>(size, b->size - t->bufferOffset);
    if (b->sparse) {
        size_t last = b->sparsePages.size();
        while (last > 0 && !b->sparsePages[last - 1].count) last--;
        size = std::min<GLsizeiptr>(size, (GLsizeiptr)(last * ctx->dev->sparseTileBytes) - t->bufferOffset);
    }
    size_t texels = size > 0 ? size / bufferTexelBytes(f) : 0;
    texels = std::min<size_t>(texels, (size_t)1 << 27);
    if (texels == 0) texels = 1;
    if (rgb32) {
        size_t need = texels * 16;
        if (!t->bufferExpanded || t->bufferExpanded.length < need || t->bufferGeneration != b->generation || !t->mtl) {
            if (t->bufferExpanded) ctx->dev->releaseAfter(t->bufferExpanded, t->lastUse);
            t->bufferExpanded = ctx->dev->newBuffer(need);
            if (!t->bufferExpanded) return false;
            MTLTextureDescriptor* td = textureBufferDescriptor(f->mtl, texels, MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked,
                                                               MTLTextureUsageShaderRead);
            id<MTLTexture> nt = [t->bufferExpanded newTextureWithDescriptor:td offset:0 bytesPerRow:need];
            if (!nt) return false;
            if (t->mtl) ctx->dev->retainUntil(t->mtl, t->lastUse);
            t->mtl = nt;
        }
        uint32_t one = f->kind == FmtKind::Float ? 0x3f800000u : 1u;
        size_t avail = std::max<GLsizeiptr>(0, size) / 12;
        expandRgb32(ctx, b->gpuAddress() + t->bufferOffset, t->bufferExpanded.gpuAddress, (uint32_t)std::min(avail, texels), one);
        b->lastUse = ctx->serial();
        t->expandedVersion = b->contentVersion;
        t->expandedGpuWrite = b->lastGpuWrite;
        t->bufferGeneration = b->generation;
        t->storageFmt = f;
        return true;
    }
    if (b->sparse) {
        size_t need = (texels * f->bytesPerPixel + 15) & ~(size_t)15;
        if (!t->bufferExpanded || t->bufferExpanded.length < need || t->bufferGeneration != b->generation || !t->mtl) {
            if (t->bufferExpanded) ctx->dev->releaseAfter(t->bufferExpanded, t->lastUse);
            t->bufferExpanded = ctx->dev->newBuffer(need, MTLResourceStorageModePrivate);
            if (!t->bufferExpanded) return false;
            MTLTextureDescriptor* td = textureBufferDescriptor(f->mtl, texels, MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked,
                                                               MTLTextureUsageShaderRead);
            id<MTLTexture> nt = [t->bufferExpanded newTextureWithDescriptor:td offset:0 bytesPerRow:need];
            if (!nt) return false;
            if (t->mtl) ctx->dev->retainUntil(t->mtl, t->lastUse);
            t->mtl = nt;
        }
        if (size > 0) {
            id<MTL4ComputeCommandEncoder> e = ctx->computeEncoder();
            [e copyFromBuffer:b->mtl sourceOffset:t->bufferOffset toBuffer:t->bufferExpanded destinationOffset:0
                         size:std::min<size_t>((size_t)size, need)];
            [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit | MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            b->lastUse = ctx->serial();
        }
        t->expandedVersion = b->contentVersion;
        t->expandedGpuWrite = b->lastGpuWrite;
        t->bufferGeneration = b->generation;
        t->storageFmt = f;
        return true;
    }
    MTLTextureDescriptor* td = textureBufferDescriptor(f->mtl, texels, MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked,
                                                       MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    size_t bpr = texels * f->bytesPerPixel;
    bpr = (bpr + 15) & ~(size_t)15;
    id<MTLTexture> nt = [b->mtl newTextureWithDescriptor:td offset:t->bufferOffset bytesPerRow:bpr];
    if (!nt) {
        MGL_ERR("buffer texture view failed (offset %ld, texels %zu)", (long)t->bufferOffset, texels);
        return false;
    }
    if (t->mtl) ctx->dev->retainUntil(t->mtl, t->lastUse);
    t->mtl = nt;
    t->bufferGeneration = b->generation;
    t->storageFmt = f;
    return true;
}

// ---------------------------------------------------------------------------
// sampling views
// ---------------------------------------------------------------------------
static MTLTextureSwizzle glSwizzleToMTL(GLenum s, MTLTextureSwizzleChannels base) {
    switch (s) {
    case GL_RED: return base.red;
    case GL_GREEN: return base.green;
    case GL_BLUE: return base.blue;
    case GL_ALPHA: return base.alpha;
    case GL_ZERO: return MTLTextureSwizzleZero;
    case GL_ONE: return MTLTextureSwizzleOne;
    default: return MTLTextureSwizzleRed;
    }
}

static bool isMipmapFilter(GLenum f) { return f != GL_NEAREST && f != GL_LINEAR; }

static bool mipmapCompleteWalk(const Texture* t, int base, int maxLevel, int* lastLevel);

// Draws ask for every bound texture: the last answer is kept until a level's specification changes.
static bool mipmapComplete(const Texture* t, int base, int maxLevel, int* lastLevel) {
    Texture::MipCompleteMemo& m = const_cast<Texture*>(t)->mipMemo;
    if (m.version != t->specVersion || m.base != base || m.maxLevel != maxLevel) {
        m.complete = mipmapCompleteWalk(t, base, maxLevel, &m.last);
        m.version = t->specVersion;
        m.base = base;
        m.maxLevel = maxLevel;
    }
    *lastLevel = m.last;
    return m.complete;
}

static bool mipmapCompleteWalk(const Texture* t, int base, int maxLevel, int* lastLevel) {
    const TexImageLevel& b = t->levels[0][base];
    int w = b.width, h = b.height, d = b.depth;
    int l = base;
    *lastLevel = base;
    int faces = t->faces();
    while (true) {
        for (int f = 0; f < faces; f++) {
            const TexImageLevel& L = t->levels[f][l];
            if (!L.defined() || L.fmt != b.fmt) return false;
            int ew = w, eh = h, ed = d;
            if (L.width != ew || L.height != eh || L.depth != ed) return false;
        }
        *lastLevel = l;
        if (l >= maxLevel) break;
        bool is1D = t->target == GL_TEXTURE_1D || t->target == GL_TEXTURE_1D_ARRAY;
        if (w == 1 && (is1D || h == 1) && (t->target != GL_TEXTURE_3D || d == 1)) break;
        w = std::max(1, w / 2);
        if (!is1D) h = std::max(1, h / 2);
        if (t->target == GL_TEXTURE_3D) d = std::max(1, d / 2);
        l++;
        if (l >= Texture::kMaxLevels) break;
    }
    return true;
}

// Texture completeness per GL 4.6 §8.17.
bool textureComplete(const Texture* t, const SamplerState& s, int* firstLevel, int* lastLevel) {
    if (s.reductionMode != GL_WEIGHTED_AVERAGE_ARB && t->storageFmt && !t->samples && t->target != GL_TEXTURE_BUFFER) {
        FmtKind k = t->storageFmt->kind;
        if (k == FmtKind::SInt || k == FmtKind::UInt || k == FmtKind::Stencil ||
            ((k == FmtKind::Depth || k == FmtKind::DepthStencil) && !Device::get()->caps.samplerReduction)) return false;
    }
    if (t->target == GL_TEXTURE_BUFFER) {
        *firstLevel = *lastLevel = 0;
        return t->buffer && t->buffer->mtl;
    }
    if (t->viewParent) {
        *firstLevel = std::min(t->baseLevel, t->viewNumLevels - 1);
        *lastLevel = std::min(t->maxLevel, t->viewNumLevels - 1);
        return true;
    }
    int base = t->baseLevel;
    if (t->immutable) {
        base = std::min(base, t->immutableLevels - 1);
        int maxl = std::min(t->maxLevel, t->immutableLevels - 1);
        *firstLevel = base;
        *lastLevel = isMipmapFilter(s.minFilter) ? std::max(base, maxl) : base;
        return base <= maxl || !isMipmapFilter(s.minFilter);
    }
    if (base >= Texture::kMaxLevels || base > t->maxLevel) return false;
    const TexImageLevel& b = t->levels[0][base];
    if (!b.defined() || b.width == 0 || b.height == 0 || b.depth == 0) return false;
    if (t->target == GL_TEXTURE_CUBE_MAP) {
        for (int f = 1; f < 6; f++) {
            const TexImageLevel& L = t->levels[f][base];
            if (!L.defined() || L.fmt != b.fmt || L.width != b.width || L.height != b.height) return false;
        }
        if (b.width != b.height) return false;
    }
    *firstLevel = base;
    *lastLevel = base;
    if (!isMipmapFilter(s.minFilter) || t->samples > 0 || t->target == GL_TEXTURE_RECTANGLE) return true;
    int last;
    if (!mipmapComplete(t, base, t->maxLevel, &last)) return false;
    *lastLevel = last;
    return true;
}

static MTLTextureType viewTypeFor(GLenum samplerTarget, MTLTextureType storage) {
    switch (samplerTarget) {
    case GL_TEXTURE_1D: case GL_TEXTURE_2D: case GL_TEXTURE_RECTANGLE: return MTLTextureType2D;
    case GL_TEXTURE_1D_ARRAY: case GL_TEXTURE_2D_ARRAY: return MTLTextureType2DArray;
    case GL_TEXTURE_3D: return MTLTextureType3D;
    case GL_TEXTURE_CUBE_MAP: return MTLTextureTypeCube;
    case GL_TEXTURE_CUBE_MAP_ARRAY: return MTLTextureTypeCubeArray;
    case GL_TEXTURE_2D_MULTISAMPLE: return MTLTextureType2DMultisample;
    case GL_TEXTURE_2D_MULTISAMPLE_ARRAY: return MTLTextureType2DMultisampleArray;
    case GL_TEXTURE_BUFFER: return MTLTextureTypeTextureBuffer;
    default: return storage;
    }
}

// The view lives as long as the texture's storage (t->mtl, t->views): returned unretained, which saves the retain /
// autorelease of returning an object (every draw asks for every texture it samples).
// The memo covers textures with plain storage: views follow their parent, IOSurface textures and buffer textures
// their memory, which a memo key wouldn't see change.
static bool sampleMemoUsable(const Texture* t) {
    return t->mtl && !t->storageDirty && !t->viewParent && !t->iosurface && t->target != GL_TEXTURE_BUFFER;
}

static bool sampleMemoHit(const Texture* t, const SamplerState& ss, GLenum samplerTarget) {
    const Texture::SampleMemo& m = t->sampleMemo;
    return m.valid && m.specVersion == t->specVersion && m.samplerTarget == samplerTarget && m.mtl == t->mtl &&
           m.sparseRead == t->sparseRead && m.baseLevel == t->baseLevel && m.maxLevel == t->maxLevel &&
           m.depthStencilMode == t->depthStencilMode &&
           !memcmp(m.swizzle, t->swizzle, sizeof m.swizzle) && m.sampler == ss;
}

static void textureSamplingViewUncached(Context* ctx, Texture* t, const SamplerState& ss, GLenum samplerTarget, bool stencilSampling,
                                        bool* complete, __unsafe_unretained id<MTLTexture>* out);

void textureSamplingViewInto(Context* ctx, Texture* t, const SamplerState& ss, GLenum samplerTarget, bool stencilSampling, bool* complete,
                             __unsafe_unretained id<MTLTexture>* out) {
    // Stencil sampling is rare (and keys a different view); it always takes the full path.
    if (!stencilSampling && sampleMemoUsable(t) && sampleMemoHit(t, ss, samplerTarget)) {
        *complete = t->sampleMemo.complete;
        *out = t->sampleMemo.view;
        return;
    }
    textureSamplingViewUncached(ctx, t, ss, samplerTarget, stencilSampling, complete, out);
    if (!stencilSampling && sampleMemoUsable(t)) {
        Texture::SampleMemo& m = t->sampleMemo;
        m.valid = true;
        m.complete = *complete;
        m.view = *out;
        m.specVersion = t->specVersion;
        m.samplerTarget = samplerTarget;
        m.mtl = t->mtl;
        m.sparseRead = t->sparseRead;
        m.baseLevel = t->baseLevel;
        m.maxLevel = t->maxLevel;
        m.depthStencilMode = t->depthStencilMode;
        memcpy(m.swizzle, t->swizzle, sizeof m.swizzle);
        m.sampler = ss;
    }
}

static void textureSamplingViewUncached(Context* ctx, Texture* t, const SamplerState& ss, GLenum samplerTarget, bool stencilSampling,
                                        bool* complete, __unsafe_unretained id<MTLTexture>* out) {
    *complete = false;
    *out = nil;
    int first, last;
    if (!textureComplete(t, ss, &first, &last)) return;
    if (!ensureTextureStorage(ctx, t)) return;
    if (t->target == GL_TEXTURE_BUFFER) {
        *complete = true;
        *out = t->mtl;
        return;
    }
    const FormatInfo* f = t->storageFmt ? t->storageFmt : formatInfo(GL_RGBA8);
    __unsafe_unretained id<MTLTexture> mt = t->sparseRead ? t->sparseRead : t->mtl;  // owned by t
    const Texture::MtlProps& mp = t->propsOf(mt);
    MTLTextureSwizzleChannels base = f->swizzle;
    MTLPixelFormat pf = mp.pixelFormat;
    bool depthStencilFmt = f->kind == FmtKind::DepthStencil;
    bool sampleStencil = stencilSampling || (depthStencilFmt && t->depthStencilMode == GL_STENCIL_INDEX) || f->kind == FmtKind::Stencil;
    if (sampleStencil) {
        if (pf == MTLPixelFormatDepth32Float_Stencil8) pf = MTLPixelFormatX32_Stencil8;
        base = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleZero, MTLTextureSwizzleZero, MTLTextureSwizzleOne);
    } else if (depthStencilFmt) {
        pf = MTLPixelFormatDepth32Float_Stencil8;  // depth aspect is sampled
    }
    if (!sampleStencil && isDepthOrStencil(f) && !ctx->coreProfile) {
        // DEPTH_TEXTURE_MODE: which kind of color texture a depth texture reads as
        switch (t->depthMode) {
        case GL_LUMINANCE: base = {MTLTextureSwizzleRed, MTLTextureSwizzleRed, MTLTextureSwizzleRed, MTLTextureSwizzleOne}; break;
        case GL_INTENSITY: base = {MTLTextureSwizzleRed, MTLTextureSwizzleRed, MTLTextureSwizzleRed, MTLTextureSwizzleRed}; break;
        case GL_ALPHA: base = {MTLTextureSwizzleZero, MTLTextureSwizzleZero, MTLTextureSwizzleZero, MTLTextureSwizzleRed}; break;
        default: break;  // GL_RED
        }
    }
    if (f->srgb && ss.srgbDecode == GL_SKIP_DECODE_EXT) pf = linearPixelFormat(pf);
    MTLTextureSwizzleChannels sw;
    sw.red = glSwizzleToMTL(t->swizzle[0], base);
    sw.green = glSwizzleToMTL(t->swizzle[1], base);
    sw.blue = glSwizzleToMTL(t->swizzle[2], base);
    sw.alpha = glSwizzleToMTL(t->swizzle[3], base);
    MTLTextureType vt = t->msArray ? MTLTextureType2DArray : viewTypeFor(samplerTarget, mp.type);
    int levelStart = first, levelCount = last - first + 1;
    levelStart = std::min(levelStart, (int)mp.levels - 1);
    levelCount = std::max(1, std::min(levelCount, (int)mp.levels - levelStart));
    NSUInteger slices = mp.arrayLength;
    if (mp.type == MTLTextureTypeCube) slices = 6;
    if (mp.type == MTLTextureTypeCubeArray) slices = mp.arrayLength * 6;
    bool identity = pf == mp.pixelFormat && vt == mp.type && levelStart == 0 &&
                    levelCount == (int)mp.levels && sw.red == MTLTextureSwizzleRed &&
                    sw.green == MTLTextureSwizzleGreen && sw.blue == MTLTextureSwizzleBlue && sw.alpha == MTLTextureSwizzleAlpha;
    *complete = true;
    if (identity) {
        *out = mt;
        return;
    }
    Texture::ViewKey key{(uint64_t)pf | (uint64_t)vt << 16 | (uint64_t)levelStart << 24 | (uint64_t)levelCount << 32,
                         (uint64_t)sw.red | (uint64_t)sw.green << 8 | (uint64_t)sw.blue << 16 | (uint64_t)sw.alpha << 24};
    auto it = t->views.find(key);
    if (it != t->views.end()) {
        *out = it->second;
        return;
    }
    id<MTLTexture> v = [mt newTextureViewWithPixelFormat:pf textureType:vt levels:NSMakeRange(levelStart, levelCount)
                                                     slices:NSMakeRange(0, slices) swizzle:sw];
    if (!v) {
        MGL_ERR("texture view creation failed");
        *complete = false;
        return;
    }
    t->views[key] = v;
    *out = v;
}

// ---------------------------------------------------------------------------
// sampler states
// ---------------------------------------------------------------------------
static MTLSamplerAddressMode addressMode(GLenum wrap) {
    switch (wrap) {
    case GL_REPEAT: return MTLSamplerAddressModeRepeat;
    case GL_MIRRORED_REPEAT: return MTLSamplerAddressModeMirrorRepeat;
    case GL_CLAMP_TO_EDGE: return MTLSamplerAddressModeClampToEdge;
    case GL_CLAMP_TO_BORDER: return MTLSamplerAddressModeClampToBorderColor;
    case GL_MIRROR_CLAMP_TO_EDGE: return MTLSamplerAddressModeMirrorClampToEdge;
    case GL_CLAMP: return MTLSamplerAddressModeClampToEdge;  // compat GL_CLAMP approximated
    default: return MTLSamplerAddressModeRepeat;
    }
}

// The sampler state for `s` (cached for the process) and its gpuResourceID, unretained: draws ask for every sampler.
void samplerStateInto(const SamplerState& s, bool isInteger, __unsafe_unretained id<MTLSamplerState>* sampler, MTLResourceID* rid) {
    static std::mutex m;
    static std::unordered_map<std::string, id<MTLSamplerState>> cache;
    // The key holds only what reaches the Metal descriptor, with LOD clamps quantized to 1/256
    // (argument-buffer samplers come from a small device-wide pool).
    auto q = [](float v, float lo, float hi) { return (int32_t)lroundf(std::clamp(v, lo, hi) * 256.0f); };
    const float* bc = s.borderColor;
    int border = bc[3] < 0.5f ? 0 : bc[0] + bc[1] + bc[2] > 1.5f ? 1 : 2;
    int32_t k[] = {(int32_t)s.minFilter, (int32_t)s.magFilter, (int32_t)s.wrapS, (int32_t)s.wrapT, (int32_t)s.wrapR,
                   q(s.minLod, 0.0f, 1000.0f), q(s.maxLod, 0.0f, 1000.0f), 0,
                   s.compareMode == GL_COMPARE_REF_TO_TEXTURE ? (int32_t)s.compareFunc : 0,
                   (int32_t)std::clamp(lroundf(s.maxAnisotropy), 1L, (long)maxAnisotropyCap()), border, isInteger ? 1 : 0, (int32_t)s.reductionMode,
                   !s.seamless && spi::cubeSeamsSupported()};
    // every draw asks for each of its samplers: the last few answers per thread, before the shared cache
    struct Recent {
        int32_t k[sizeof k / sizeof k[0]];
        id<MTLSamplerState> sampler;
        MTLResourceID rid;
    };
    thread_local Recent recent[8];
    uint32_t h = 0;
    for (int32_t x : k) h = (h ^ (uint32_t)x) * 0x9e3779b1u;
    uint32_t slot = h >> 29;
    if (recent[slot].sampler && !memcmp(recent[slot].k, k, sizeof k)) {
        *sampler = recent[slot].sampler;
        *rid = recent[slot].rid;
        return;
    }
    std::string key((const char*)k, sizeof k);
    std::lock_guard<std::mutex> g(m);
    auto it = cache.find(key);
    if (it != cache.end()) {
        memcpy(recent[slot].k, k, sizeof k);
        recent[slot].sampler = it->second;
        recent[slot].rid = it->second.gpuResourceID;
        *sampler = recent[slot].sampler;
        *rid = recent[slot].rid;
        return;
    }
    MTLSamplerDescriptor* d = [MTLSamplerDescriptor new];
    bool linearMin = s.minFilter == GL_LINEAR || s.minFilter == GL_LINEAR_MIPMAP_NEAREST || s.minFilter == GL_LINEAR_MIPMAP_LINEAR;
    d.minFilter = linearMin && !isInteger ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    d.magFilter = s.magFilter == GL_LINEAR && !isInteger ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    switch (s.minFilter) {
    case GL_NEAREST_MIPMAP_NEAREST: case GL_LINEAR_MIPMAP_NEAREST: d.mipFilter = MTLSamplerMipFilterNearest; break;
    case GL_NEAREST_MIPMAP_LINEAR: case GL_LINEAR_MIPMAP_LINEAR: d.mipFilter = isInteger ? MTLSamplerMipFilterNearest : MTLSamplerMipFilterLinear; break;
    default: d.mipFilter = MTLSamplerMipFilterNotMipmapped; break;
    }
    d.sAddressMode = addressMode(s.wrapS);
    d.tAddressMode = addressMode(s.wrapT);
    d.rAddressMode = addressMode(s.wrapR);
    // Metal only has three border colors; pick the closest.
    const float* b = s.borderColor;
    if (b[3] < 0.5f) d.borderColor = MTLSamplerBorderColorTransparentBlack;
    else if (b[0] + b[1] + b[2] > 1.5f) d.borderColor = MTLSamplerBorderColorOpaqueWhite;
    else d.borderColor = MTLSamplerBorderColorOpaqueBlack;
    d.lodMinClamp = k[5] / 256.0f;
    d.lodMaxClamp = std::max(d.lodMinClamp, k[6] / 256.0f);
    // No lodBias: shaders add GL_TEXTURE_LOD_BIAS (SlotKind::LodBias); a sampler bias combined with
    // a shader bias() loses LOD precision on Apple GPUs.
    d.maxAnisotropy = std::clamp((NSUInteger)lroundf(s.maxAnisotropy), (NSUInteger)1, (NSUInteger)maxAnisotropyCap());
    if (d.maxAnisotropy > 1 && d.mipFilter == MTLSamplerMipFilterNotMipmapped) d.maxAnisotropy = 1;
    if (s.compareMode == GL_COMPARE_REF_TO_TEXTURE) d.compareFunction = compareFunc(s.compareFunc);
    if (s.reductionMode != GL_WEIGHTED_AVERAGE_ARB && !isInteger) {
        if (!Device::get()->caps.samplerReduction) {
            // The shader selects texels and mip levels. Let Metal handle
            // addressing, border color, sRGB conversion and swizzles.
            d.minFilter = d.magFilter = MTLSamplerMinMagFilterNearest;
            d.mipFilter = MTLSamplerMipFilterNearest;
            d.lodMinClamp = 0;
            d.lodMaxClamp = 1000;
            d.maxAnisotropy = 1;
        } else {
            // ARB_texture_filter_minmax. Metal ignores the reduction mode without mipmap filtering,
            // so a non-mipmapped GL_LINEAR lookup becomes a linear-mip one confined to the base level.
            d.reductionMode = s.reductionMode == GL_MIN ? MTLSamplerReductionModeMinimum : MTLSamplerReductionModeMaximum;
            if (d.mipFilter == MTLSamplerMipFilterNotMipmapped) {
                d.mipFilter = MTLSamplerMipFilterLinear;
                d.lodMinClamp = d.lodMaxClamp = 0;
            }
        }
    }
    // cube maps without TEXTURE_CUBE_MAP_SEAMLESS filter within the face (otherwise the shader does it; draw.mm LodBias)
    if (!s.seamless) spi::forceCubeSeams(d);
    d.supportArgumentBuffers = YES;
    d.normalizedCoordinates = YES;
    id<MTLSamplerState> st = [Device::get()->mtl newSamplerStateWithDescriptor:d];
    cache[key] = st;
    memcpy(recent[slot].k, k, sizeof k);
    recent[slot].sampler = st;
    recent[slot].rid = st.gpuResourceID;
    *sampler = recent[slot].sampler;
    *rid = recent[slot].rid;
}

id<MTLSamplerState> samplerStateFor(const SamplerState& s, bool isInteger) {
    __unsafe_unretained id<MTLSamplerState> st = nil;
    MTLResourceID rid;
    samplerStateInto(s, isInteger, &st, &rid);
    return st;
}

// ---------------------------------------------------------------------------
// dummy textures for incomplete bindings (sample as 0,0,0,1)
// ---------------------------------------------------------------------------
id<MTLTexture> dummyTexture(Context* ctx, MTLTextureType type, FmtKind kind) {
    static std::mutex m;
    static std::unordered_map<uint32_t, id<MTLTexture>> cache;
    uint32_t key = (uint32_t)type << 8 | (uint32_t)kind;
    std::lock_guard<std::mutex> g(m);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    MTLPixelFormat pf = kind == FmtKind::UInt ? MTLPixelFormatRGBA8Uint : kind == FmtKind::SInt ? MTLPixelFormatRGBA8Sint
                        : kind == FmtKind::Depth ? MTLPixelFormatDepth32Float : MTLPixelFormatRGBA8Unorm;
    Device* d = ctx->dev;
    MTLTextureDescriptor* td = [MTLTextureDescriptor new];
    td.textureType = type == MTLTextureTypeTextureBuffer ? MTLTextureType2D : type;
    td.pixelFormat = pf;
    td.width = td.height = 1;
    td.depth = 1;
    td.arrayLength = 1;
    if (type == MTLTextureType2DMultisample || type == MTLTextureType2DMultisampleArray) td.sampleCount = 4;
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (kind == FmtKind::Depth) td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex;
    if (type == MTLTextureTypeTextureBuffer) {
        id<MTLBuffer> buf = d->newBuffer(64);
        uint8_t* p = (uint8_t*)bufferContents(buf);
        memset(p, 0, 64);
        p[3] = kind == FmtKind::Unorm ? 255 : 1;
        MTLTextureDescriptor* bd = textureBufferDescriptor(pf, 1, MTLResourceStorageModeShared,
                                                           MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        tex = [buf newTextureWithDescriptor:bd offset:0 bytesPerRow:64];
    } else {
        tex = [d->mtl newTextureWithDescriptor:td];
        if (td.storageMode == MTLStorageModeShared && td.sampleCount <= 1) {
            uint8_t px[4] = {0, 0, 0, (uint8_t)(kind == FmtKind::Unorm ? 255 : 1)};
            int slices = type == MTLTextureTypeCube ? 6 : type == MTLTextureTypeCubeArray ? 6 : 1;
            for (int s = 0; s < slices; s++)
                [tex replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1) mipmapLevel:0 slice:s withBytes:px bytesPerRow:4 bytesPerImage:4];
        }
    }
    d->makeResident(tex);
    cache[key] = tex;
    return tex;
}

// ---------------------------------------------------------------------------
// uploads
// ---------------------------------------------------------------------------
// Bytes of one datum of `type` (a whole pixel for packed types): PBO offsets must be multiples.
static int typeDatumBytes(GLenum type) {
    switch (type) {
    case GL_UNSIGNED_BYTE: case GL_BYTE: case GL_UNSIGNED_BYTE_3_3_2: case GL_UNSIGNED_BYTE_2_3_3_REV: return 1;
    case GL_UNSIGNED_SHORT: case GL_SHORT: case GL_HALF_FLOAT: case GL_UNSIGNED_SHORT_5_6_5: case GL_UNSIGNED_SHORT_5_6_5_REV:
    case GL_UNSIGNED_SHORT_4_4_4_4: case GL_UNSIGNED_SHORT_4_4_4_4_REV: case GL_UNSIGNED_SHORT_5_5_5_1: case GL_UNSIGNED_SHORT_1_5_5_5_REV:
        return 2;
    case GL_FLOAT_32_UNSIGNED_INT_24_8_REV: return 8;
    default: return 4;
    }
}

bool pboOffsetMisaligned(const Buffer* pbo, const void* pixels, GLenum type) {
    return pbo && ((uintptr_t)pixels % typeDatumBytes(type)) != 0;
}

PixelStore pixelStoreFor(const PixelStore& ps, GLenum target) {
    PixelStore r = ps;
    if (target != GL_TEXTURE_3D && target != GL_TEXTURE_2D_ARRAY && target != GL_TEXTURE_CUBE_MAP_ARRAY) r.skipImages = r.imageHeight = 0;
    return r;
}

// Preflight multi-image transfers and level redefinitions before mutating any
// texture state. Checking the range must not wait for pending GPU writes.
bool validateUnpackRange(Context* ctx, const void* pixels, size_t needed) {
    Buffer* pbo = ctx->pixelUnpackBuffer.get();
    if (!pbo) return true;
    if (pbo->mapped && !(pbo->mapAccess & GL_MAP_PERSISTENT_BIT)) {
        ctx->setError(GL_INVALID_OPERATION, "unpack buffer is mapped");
        return false;
    }
    if (!pbo->containsRange((size_t)pixels, needed)) {
        ctx->setError(GL_INVALID_OPERATION, "unpack buffer too small");
        return false;
    }
    return true;
}

static const void* resolveUnpackSource(Context* ctx, const void* pixels, size_t needed) {
    if (Buffer* pbo = ctx->pixelUnpackBuffer.get()) {
        size_t off = (size_t)pixels;
        if (pbo->lastGpuWrite && !ctx->dev->isComplete(pbo->lastGpuWrite)) ctx->waitForResource(pbo->lastGpuWrite);
        return pbo->cpu ? pbo->cpu + off : bufferBytes(ctx, pbo, off, needed);
    }
    return pixels;
}

void requireBitExact(Context* ctx, Texture* t) {
    Texture* root = t->viewParent ? t->viewParent.get() : t;
    if (root->bitExact) return;
    root->bitExact = true;
    id<MTLTexture> old = root->mtl;
    if (!old || losslessCompressionSafe(old.pixelFormat) || !old.allowGPUOptimizedContents || root->sparse ||
        root->target == GL_TEXTURE_BUFFER || root->iosurface)
        return;
    // Reallocate without compression, copying the contents (as for added usages, api_texture.mm).
    const FormatInfo* oldFmt = root->storageFmt;
    root->mtl = nil;
    root->storageFmt = nullptr;
    root->storageDirty = true;
    if (ensureTextureStorage(ctx, root) && oldFmt == root->storageFmt) {
        ctx->endEncoder();
        id<MTL4ComputeCommandEncoder> e = ctx->computeEncoder();
        [e copyFromTexture:old toTexture:root->mtl];
        [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit | MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    }
    ctx->dev->releaseAfter(old, ctx->serial());
    if (t != root) ensureTextureStorage(ctx, t);  // the view follows the new storage
}

// Copies a converted image (already in storage layout in `up`) into the texture.
static void copyStagingToTexture(Context* ctx, Texture* t, const UploadAlloc& up, size_t rowBytes, size_t imageBytes, int level,
                                 int slice, int x, int y, int z, int w, int h, int d, MTLBlitOption opt = MTLBlitOptionNone) {
    requireBitExact(ctx, t);
    id<MTL4ComputeCommandEncoder> e = ctx->computeEncoder();
    bool is3D = t->mtl.textureType == MTLTextureType3D;
    if (is3D) {
        [e copyFromBuffer:up.buffer sourceOffset:up.offset sourceBytesPerRow:rowBytes sourceBytesPerImage:imageBytes
                sourceSize:MTLSizeMake(w, h, d) toTexture:t->mtl destinationSlice:0 destinationLevel:level
         destinationOrigin:MTLOriginMake(x, y, z) options:opt];
    } else {
        for (int i = 0; i < d; i++)
            [e copyFromBuffer:up.buffer sourceOffset:up.offset + i * imageBytes sourceBytesPerRow:rowBytes sourceBytesPerImage:imageBytes
                    sourceSize:MTLSizeMake(w, h, 1) toTexture:t->mtl destinationSlice:slice + i destinationLevel:level
             destinationOrigin:MTLOriginMake(x, y, 0) options:opt];
    }
    [e barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit | MTLStageDispatch
             visibilityOptions:t->sparseRead ? MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias : MTL4VisibilityOptionDevice];
    t->lastUse = ctx->serial();
    t->lastGpuWrite = t->lastUse;
}

// Pixel unpack buffer uploads whose data needs no conversion copy from the buffer on the GPU, in stream
// order, instead of waiting for the GPU to finish writing it and reading it on the CPU (DOOM 2016 fills
// PBOs with a transcoding compute shader and uploads compressed pages from them every frame). `off` is the
// byte offset of the first block/pixel, `rowStride`/`imageStride` the source pitches; `unit` the bytes of
// one block (compressed) or pixel, which Metal requires offsets and pitches to be multiples of.
// Returns false (nothing done) when the copy can't be expressed; the caller then takes the CPU path.
static bool copyFromUnpackBuffer(Context* ctx, Texture* t, size_t off, size_t rowStride, size_t imageStride,
                                 size_t unit, int level, int slice, int x, int y, int z, int w, int h, int d) {
    Buffer* pbo = ctx->pixelUnpackBuffer.get();
    if (!pbo || !pbo->mtl || !pbo->cpu || pbo->sparse || !t->mtl || t->sparse) return false;
    if (!unit || off % unit || rowStride % unit || imageStride % unit || off % 4 || rowStride % 4 || imageStride % 4)
        return false;
    id<MTL4ComputeCommandEncoder> e = ctx->computeEncoder();
    // The buffer may have been written by a dispatch earlier in this encoder (shader storage or image
    // stores), possibly without the PIXEL_BUFFER_BARRIER_BIT barrier GL asks for.
    if (pbo->lastGpuWrite == ctx->serial())
        [e barrierAfterEncoderStages:MTLStageDispatch | MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
    UploadAlloc src{pbo->mtl, pbo->cpu + off, pbo->gpuAddress() + off, off};
    MGL_TRACE("unpack buffer %u -> texture %u level %d on the GPU (+%zu, %dx%dx%d)", pbo->name, t->name, level, off, w, h, d);
    copyStagingToTexture(ctx, t, src, rowStride, imageStride, level, slice, x, y, z, w, h, d);
    pbo->lastUse = ctx->serial();
    return true;
}

// Metal slice for (face/layer). For cube maps face is the slice; for arrays z selects slices.
void uploadTexSubImage(Context* ctx, Texture* t, int level, int face, int x, int y, int z, int w, int h, int d, GLenum format,
                       GLenum type, const void* pixels) {
    if (w <= 0 || h <= 0 || d <= 0) return;
    if (!ensureTextureStorage(ctx, t)) return;
    if (Texture* own = looseImage(ctx, t, face, level)) return uploadTexSubImage(ctx, own, 0, 0, x, y, z, w, h, d, format, type, pixels);
    const FormatInfo* f = t->storageFmt;
    // 1D arrays: GL "height" is the layer index.
    int sliceBase = face, mx = x, my = y, mz = z, mw = w, mh = h, md = d;
    if (t->target == GL_TEXTURE_1D_ARRAY) {
        sliceBase = y;
        my = 0;
        mh = 1;
        md = h;
    } else if (t->target == GL_TEXTURE_2D_ARRAY || t->target == GL_TEXTURE_CUBE_MAP_ARRAY) {
        sliceBase = z;
        mz = 0;
    }
    if (level >= t->storageLevels) return;
    const PixelStore ps = pixelStoreFor(ctx->unpack, t->target);
    ClientLayout cl = clientLayout(format, type, w, h, ps);
    size_t need = clientImageSize(format, type, w, h, d, ps);
    if (ctx->pixelUnpackBuffer && !validateUnpackRange(ctx, pixels, need)) return;
    if (ctx->pixelUnpackBuffer && f->comp != Comp::D32F_S8 && f->comp != Comp::Compressed && !ctx->unpack.swapBytes &&
        directUploadCompatible(f, format, type) && t->target != GL_TEXTURE_1D_ARRAY && need >= cl.skipBytes &&
        copyFromUnpackBuffer(ctx, t, (size_t)pixels + cl.skipBytes, cl.rowStride, cl.imageStride, f->bytesPerPixel, level,
                             sliceBase, mx, my, mz, mw, mh, md))
        return;
    const uint8_t* src = (const uint8_t*)resolveUnpackSource(ctx, pixels, need);
    if (!src) return;
    src += cl.skipBytes;
    size_t rowBytes = storageRowBytes(f, w);
    size_t imageBytes = rowBytes * h;
    if (f->comp == Comp::D32F_S8) {
        // Depth and stencil go through separate staging planes.
        const size_t image = (size_t)w * mh;  // texels per slice (a row of a 1D array)
        UploadAlloc dp = ctx->upload((size_t)w * 4 * h * d, 16);
        UploadAlloc sp = ctx->upload((size_t)w * h * d, 16);
        std::vector<uint8_t> tmp((size_t)w * 8 * h);
        for (int i = 0; i < d; i++) {
            convertToStorage(f, format, type, src + i * cl.imageStride, cl.rowStride, cl.imageStride, tmp.data(), (size_t)w * 8, 0, w, h, 1,
                             ctx->unpack.swapBytes);
            for (int p = 0; p < w * h; p++) {
                memcpy(dp.cpu + (size_t)i * w * h * 4 + p * 4, tmp.data() + p * 8, 4);
                sp.cpu[(size_t)i * w * h + p] = tmp[p * 8 + 4];
            }
        }
        bool hasDepth = format != GL_STENCIL_INDEX, hasStencil = format == GL_DEPTH_STENCIL || format == GL_STENCIL_INDEX;
        if (hasDepth)
            copyStagingToTexture(ctx, t, dp, (size_t)w * 4, image * 4, level, sliceBase, mx, my, mz, mw, mh, md, MTLBlitOptionDepthFromDepthStencil);
        if (hasStencil)
            copyStagingToTexture(ctx, t, sp, (size_t)w, image, level, sliceBase, mx, my, mz, mw, mh, md, MTLBlitOptionStencilFromDepthStencil);
        return;
    }
    if (f->comp == Comp::Compressed) {
        // Compressed image from uncompressed data: decode to RGBA float, then block-encode.
        const FormatInfo* ff = formatInfo(GL_RGBA32F);
        size_t cRow = storageRowBytes(f, w), cImg = storageImageBytes(f, w, h);
        std::vector<float> tmp((size_t)w * h * 4);
        UploadAlloc up = ctx->upload(cImg * d, 16);
        for (int i = 0; i < d; i++) {
            convertToStorage(ff, format, type, src + i * cl.imageStride, cl.rowStride, cl.imageStride, tmp.data(), (size_t)w * 16,
                             (size_t)w * h * 16, w, h, 1, ctx->unpack.swapBytes);
            compressImage(f, tmp.data(), w, h, up.cpu + i * cImg);
        }
        // Metal copy sizes: block-aligned, clamped to the level size.
        int lw = std::max(1, t->storageW >> level), lh = std::max(1, t->storageH >> level);
        copyStagingToTexture(ctx, t, up, cRow, cImg, level, sliceBase, mx, my, mz, std::min(w, lw - x), std::min(h, lh - y), md);
        return;
    }
    UploadAlloc up = ctx->upload(imageBytes * d, 16);
    convertToStorage(f, format, type, src, cl.rowStride, cl.imageStride, up.cpu, rowBytes, imageBytes, w, h, d, ctx->unpack.swapBytes);
    if (t->target == GL_TEXTURE_1D_ARRAY)
        copyStagingToTexture(ctx, t, up, rowBytes, rowBytes, level, sliceBase, mx, 0, 0, mw, 1, md);
    else
        copyStagingToTexture(ctx, t, up, rowBytes, imageBytes, level, sliceBase, mx, my, mz, mw, mh, md);
}

void uploadCompressedSubImage(Context* ctx, Texture* t, int level, int face, int x, int y, int z, int w, int h, int d, GLsizei imageSize,
                              const void* data) {
    if (!ensureTextureStorage(ctx, t)) return;
    if (Texture* own = looseImage(ctx, t, face, level)) return uploadCompressedSubImage(ctx, own, 0, 0, x, y, z, w, h, d, imageSize, data);
    const FormatInfo* f = t->storageFmt;
    size_t rowBytes = storageRowBytes(f, w);
    size_t imgBytes = storageImageBytes(f, w, h);
    if ((size_t)imageSize < imgBytes * d) {
        ctx->setError(GL_INVALID_VALUE, "compressed image size mismatch");
        return;
    }
    int dims = t->target == GL_TEXTURE_1D ? 1
             : (t->target == GL_TEXTURE_3D || t->target == GL_TEXTURE_2D_ARRAY || t->target == GL_TEXTURE_CUBE_MAP_ARRAY) ? 3
                                                                                                                           : 2;
    CompressedLayout cl = compressedLayout(f, w, h, dims, ctx->unpack);
    int slice = face, mz = z;
    if (t->target == GL_TEXTURE_2D_ARRAY || t->target == GL_TEXTURE_CUBE_MAP_ARRAY) {
        slice = z;
        mz = 0;
    }
    // Metal requires block-aligned copy sizes clamped to the level size.
    int lw = std::max(1, t->storageW >> level), lh = std::max(1, t->storageH >> level);
    int cw = std::min(w, lw - x), ch = std::min(h, lh - y);
    const size_t need = std::max((size_t)imageSize, cl.extent(d));
    if (ctx->pixelUnpackBuffer && !validateUnpackRange(ctx, data, need)) return;
    if (ctx->pixelUnpackBuffer && cl.rowBytes == rowBytes &&
        copyFromUnpackBuffer(ctx, t, (size_t)data + cl.skipBytes, cl.rowStride,
                             d > 1 ? cl.imageStride : cl.rowStride * cl.rows, storageRowBytes(f, f->blockW), level, slice, x, y, mz, cw, ch, d))
        return;
    const uint8_t* src = (const uint8_t*)resolveUnpackSource(ctx, data, need);
    if (!src) return;
    UploadAlloc up = ctx->upload(imgBytes * d, 16);
    if (cl.skipBytes == 0 && cl.rowStride == rowBytes && cl.imageStride == imgBytes) {
        memcpy(up.cpu, src, imgBytes * d);
    } else {
        for (int k = 0; k < d; k++)
            for (int r = 0; r < cl.rows; r++)
                memcpy(up.cpu + k * imgBytes + r * rowBytes, src + cl.skipBytes + k * cl.imageStride + r * cl.rowStride, rowBytes);
    }
    copyStagingToTexture(ctx, t, up, rowBytes, imgBytes, level, slice, x, y, mz, cw, ch, d);
}

// Reads back a region of `d` consecutive slices (3D: depth planes) in storage layout into CPU memory, image after image.
// Synchronous.
bool readTextureRegion(Context* ctx, id<MTLTexture> tex, int level, int slice, int x, int y, int w, int h, std::vector<uint8_t>& out,
                       size_t& rowBytes, const FormatInfo* f, MTLBlitOption opt, int d) {
    size_t bpp = f->bytesPerPixel;
    if (opt == MTLBlitOptionDepthFromDepthStencil) bpp = 4;
    if (opt == MTLBlitOptionStencilFromDepthStencil) bpp = 1;
    rowBytes = (size_t)w * bpp;
    if (f->comp == Comp::Compressed) rowBytes = storageRowBytes(f, w);
    const size_t imgBytes = f->comp == Comp::Compressed ? storageImageBytes(f, w, h) : rowBytes * h;
    id<MTLBuffer> buf = ctx->dev->newBuffer(std::max<size_t>(imgBytes * d, 16));
    if (!buf) return ctx->setError(GL_OUT_OF_MEMORY), false;
    if (tex.sampleCount > 1) MGL_WARN("readback of multisampled texture not resolved");
    id<MTL4ComputeCommandEncoder> e = ctx->computeEncoder();
    // Sparse textures: writes to unmapped tiles linger in the (virtually tagged) GPU caches until
    // flushed with ResourceAlias visibility (see readBuffer).
    if (tex.isSparse)
        [e barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit
                 visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
    const bool is3D = tex.textureType == MTLTextureType3D;  // its GL layers are depth planes, not slices
    for (int i = 0; i < (is3D ? 1 : d); i++)
        [e copyFromTexture:tex sourceSlice:is3D ? 0 : slice + i sourceLevel:level sourceOrigin:MTLOriginMake(x, y, is3D ? slice : 0)
                sourceSize:MTLSizeMake(w, h, is3D ? d : 1) toBuffer:buf destinationOffset:i * imgBytes destinationBytesPerRow:rowBytes
            destinationBytesPerImage:imgBytes options:opt];
    ctx->finish();
    out.resize(imgBytes * d);
    memcpy(out.data(), bufferContents(buf), imgBytes * d);
    ctx->dev->releaseAfter(buf, 0);
    return true;
}

void markTextureWrite(Context* ctx, Texture* t) {
    t->lastUse = ctx->serial();
    t->lastGpuWrite = t->lastUse;
}

id<MTLTexture> attachmentWriteView(Context* ctx, const Attachment& a, id<MTLTexture> t) {
    if (ctx->framebufferSRGB || !t || !(t.usage & MTLTextureUsagePixelFormatView)) return t;
    const MTLPixelFormat lin = linearPixelFormat(t.pixelFormat);
    if (lin == t.pixelFormat) return t;
    if (a.type == GL_RENDERBUFFER && a.rb) {
        if (!a.rb->linearView) a.rb->linearView = [t newTextureViewWithPixelFormat:lin];
        return a.rb->linearView;
    }
    if (a.type == GL_TEXTURE && a.tex) {
        Texture* tx = a.tex.get();
        const Texture::ViewKey key{~0ull, (uint64_t)lin};  // not produced by sampling views
        auto it = tx->views.find(key);
        if (it != tx->views.end()) return it->second;
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:lin];
        tx->views[key] = v;
        return v;
    }
    return t;
}

id<MTLTexture> attachmentTexture(Context* ctx, const Attachment& a, const FormatInfo** fmt, int* w, int* h) {
    if (a.type == GL_RENDERBUFFER && a.rb) {
        Renderbuffer* rb = a.rb.get();
        *fmt = rb->fmt;
        *w = rb->width;
        *h = rb->height;
        rb->lastUse = ctx->serial();
        return rb->mtl;
    }
    if (a.type == GL_TEXTURE && a.tex) {
        Texture* t = a.tex.get();
        if (!ensureTextureStorage(ctx, t)) return nil;
        *fmt = t->storageFmt;
        *w = std::max(1, (t->target == GL_TEXTURE_1D || t->target == GL_TEXTURE_1D_ARRAY ? t->storageW : t->storageW) >> a.level);
        *h = std::max(1, t->storageH >> a.level);
        if (t->target == GL_TEXTURE_1D || t->target == GL_TEXTURE_1D_ARRAY) *h = 1;
        markTextureWrite(ctx, t);
        return t->mtl;
    }
    return nil;
}

}  // namespace mgl
