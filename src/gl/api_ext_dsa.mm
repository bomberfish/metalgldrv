// Legacy EXT DSA selectors. The generated wrappers reuse the driver's
// ordinary entry points with scoped object and unit selection.
#import "gl/context.h"

using namespace mgl;
#define API extern "C" __attribute__((visibility("default")))

Texture* mglExtTexture(Context* ctx, GLenum target, GLuint name);
bool mglExtProxyTarget(GLenum target);

namespace {
// EXT_direct_state_access has explicit targets and can initialize unused
// names. Share Tex* validation (including cube faces and pixel transfer)
// while preserving both the active unit and the old target binding.
struct ExtTexture {
    Ref<Texture>* slot = nullptr;
    Ref<Texture> saved;
    bool valid = false;
    ExtTexture(Context* ctx, GLuint name, GLenum target) {
        if (mglExtProxyTarget(target)) {
            if (name) ctx->setError(GL_INVALID_OPERATION);
            else valid = true;
            return;
        }
        GLenum type = target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z ? GL_TEXTURE_CUBE_MAP : target;
        int i = texTargetIndex(type);
        if (i < 0) {
            ctx->setError(GL_INVALID_ENUM);
            return;
        }
        std::lock_guard<std::recursive_mutex> guard(ctx->share->mutex);
        Texture* t = mglExtTexture(ctx, type, name);
        if (!t || t->target != type) {
            ctx->setError(GL_INVALID_OPERATION);
            return;
        }
        slot = &ctx->textures[ctx->activeTexture][i];
        saved.swap(*slot);
        *slot = t;
        valid = true;
    }
    ~ExtTexture() { if (slot) saved.swap(*slot); }
};

struct ExtUnit {
    Context* ctx;
    GLuint saved;
    bool valid;
    ExtUnit(Context* c, GLenum unit) : ctx(c), saved(c->activeTexture), valid(unit - GL_TEXTURE0 < kMaxTextureUnits) {
        if (valid) ctx->activeTexture = unit - GL_TEXTURE0;
        else ctx->setError(GL_INVALID_ENUM);
    }
    ~ExtUnit() { ctx->activeTexture = saved; }
};

void extBuffer(Context* ctx, GLuint name) {
    if (!name || ctx->share->buffers.get(name)) return;
    std::lock_guard<std::recursive_mutex> guard(ctx->share->mutex);
    if (!ctx->share->buffers.get(name)) ctx->share->buffers.create(name, new Buffer());
}

void extRenderbuffer(Context* ctx, GLuint name) {
    if (!name) return;
    std::lock_guard<std::recursive_mutex> guard(ctx->share->mutex);
    if (!ctx->share->renderbuffers.get(name)) ctx->share->renderbuffers.create(name, new Renderbuffer());
}

Framebuffer* extFramebuffer(Context* ctx, GLuint name) {
    if (!name) return ctx->defaultFramebuffer();
    if (Framebuffer* fb = ctx->framebuffers.get(name)) return fb;
    return ctx->framebuffers.create(name, new Framebuffer());
}
}  // namespace

API void APIENTRY glClearNamedBufferSubDataEXT(GLuint b, GLenum internal, GLsizeiptr off, GLsizeiptr size,
                                               GLenum format, GLenum type, const void* data) {
    MGL_CTX();
    extBuffer(ctx, b);
    glClearNamedBufferSubData(b, internal, off, size, format, type, data);
}

// This EXT query takes draw/read buffer selectors, unlike the core query.
API void APIENTRY glGetFramebufferParameterivEXT(GLuint name, GLenum pname, GLint* out) {
    MGL_CTX();
    Framebuffer* fb = extFramebuffer(ctx, name);
    if (!fb) return ctx->setError(GL_INVALID_OPERATION);
    if (pname == GL_READ_BUFFER) *out = fb->readBuffer;
    else if (pname == GL_DRAW_BUFFER) *out = fb->drawBuffers[0];
    else if (pname >= GL_DRAW_BUFFER0 && pname < GL_DRAW_BUFFER0 + kMaxDrawBuffers) *out = fb->drawBuffers[pname - GL_DRAW_BUFFER0];
    else ctx->setError(GL_INVALID_ENUM);
}


namespace {
struct ExtMatrix {
    Context* ctx;
    GLuint unit;
    GLint previous = GL_MODELVIEW;
    bool valid;
    ExtMatrix(Context* c, GLenum mode) : ctx(c), unit(c->activeTexture), valid(false) {
        if (mode - GL_TEXTURE0 < 8) {
            ctx->activeTexture = mode - GL_TEXTURE0;
            mode = GL_TEXTURE;
        }
        if (mode != GL_MODELVIEW && mode != GL_PROJECTION && mode != GL_TEXTURE && mode != GL_COLOR) {
            ctx->setError(GL_INVALID_ENUM);
            return;
        }
        glGetIntegerv(GL_MATRIX_MODE, &previous);
        glMatrixMode(mode);
        valid = true;
    }
    ~ExtMatrix() {
        ctx->activeTexture = unit;
        if (valid) glMatrixMode(previous);
    }
};

struct ExtProgram {
    Ref<ArbProgram>& slot;
    Ref<ArbProgram> saved;
    bool valid = false;
    ExtProgram(Context* c, GLenum target, GLuint name)
        : slot(target == GL_VERTEX_PROGRAM_ARB ? c->arbVP : c->arbFP), saved(slot) {
        if (target != GL_VERTEX_PROGRAM_ARB && target != GL_FRAGMENT_PROGRAM_ARB) {
            c->setError(GL_INVALID_ENUM);
            return;
        }
        glBindProgramARB(target, name);
        valid = !name || (slot && slot->name == name);
    }
    ~ExtProgram() { slot.swap(saved); }
};

struct ExtVao {
    Context* ctx;
    Ref<VertexArray> saved;
    Ref<Buffer> oldBuffer;
    bool valid = false;
    ExtVao(Context* c, GLuint name) : ctx(c), saved(c->vao), oldBuffer(c->arrayBuffer) {
        if (!name && c->coreProfile) {
            c->setError(GL_INVALID_OPERATION);
            return;
        }
        glBindVertexArray(name);
        valid = !name || (ctx->vao && ctx->vao->name == name);
    }
    bool select(GLuint buffer, GLintptr offset) {
        if (!valid) return false;
        if (buffer && offset < 0) return ctx->setError(GL_INVALID_VALUE), false;
        extBuffer(ctx, buffer);
        ctx->arrayBuffer = buffer ? ctx->share->buffers.get(buffer) : nullptr;
        return true;
    }
    ~ExtVao() {
        ctx->arrayBuffer.swap(oldBuffer);
        ctx->vao.swap(saved);
    }
};
}  // namespace

#include "gl_ext_dsa.inc"

#define EXT_ARRAY_OFFSET(name, args, call)                     \
    API void APIENTRY glVertexArray##name##OffsetEXT args {    \
        MGL_CTX();                                              \
        ExtVao binding(ctx, vao);                               \
        if (!binding.select(buffer, offset)) return;            \
        const void* ptr = reinterpret_cast<const void*>(offset); \
        call;                                                  \
    }
#define EXT_ARRAY_FIXED(name) \
    EXT_ARRAY_OFFSET(name, (GLuint vao, GLuint buffer, GLint size, GLenum type, GLsizei stride, GLintptr offset), \
                     gl##name##Pointer(size, type, stride, ptr))
EXT_ARRAY_FIXED(Vertex)
EXT_ARRAY_FIXED(Color)
EXT_ARRAY_FIXED(TexCoord)
EXT_ARRAY_FIXED(SecondaryColor)
EXT_ARRAY_OFFSET(Normal, (GLuint vao, GLuint buffer, GLenum type, GLsizei stride, GLintptr offset), glNormalPointer(type, stride, ptr))
EXT_ARRAY_OFFSET(Index, (GLuint vao, GLuint buffer, GLenum type, GLsizei stride, GLintptr offset), glIndexPointer(type, stride, ptr))
EXT_ARRAY_OFFSET(FogCoord, (GLuint vao, GLuint buffer, GLenum type, GLsizei stride, GLintptr offset), glFogCoordPointer(type, stride, ptr))
EXT_ARRAY_OFFSET(EdgeFlag, (GLuint vao, GLuint buffer, GLsizei stride, GLintptr offset), glEdgeFlagPointer(stride, ptr))
EXT_ARRAY_OFFSET(MultiTexCoord, (GLuint vao, GLuint buffer, GLenum unit, GLint size, GLenum type, GLsizei stride, GLintptr offset),
                 glMultiTexCoordPointerEXT(unit, size, type, stride, ptr))
EXT_ARRAY_OFFSET(VertexAttrib, (GLuint vao, GLuint buffer, GLuint idx, GLint size, GLenum type, GLboolean norm, GLsizei stride, GLintptr offset),
                 glVertexAttribPointer(idx, size, type, norm, stride, ptr))
EXT_ARRAY_OFFSET(VertexAttribI, (GLuint vao, GLuint buffer, GLuint idx, GLint size, GLenum type, GLsizei stride, GLintptr offset),
                 glVertexAttribIPointer(idx, size, type, stride, ptr))
EXT_ARRAY_OFFSET(VertexAttribL, (GLuint vao, GLuint buffer, GLuint idx, GLint size, GLenum type, GLsizei stride, GLintptr offset),
                 glVertexAttribLPointer(idx, size, type, stride, ptr))
#undef EXT_ARRAY_FIXED
#undef EXT_ARRAY_OFFSET

static void extClientArray(Context* ctx, GLuint vao, GLenum cap, bool enable) {
    ExtVao binding(ctx, vao);
    if (!binding.valid) return;
    if (cap - GL_TEXTURE0 < 8) {
        if (enable) glEnableClientStateiEXT(GL_TEXTURE_COORD_ARRAY, cap - GL_TEXTURE0);
        else glDisableClientStateiEXT(GL_TEXTURE_COORD_ARRAY, cap - GL_TEXTURE0);
    } else if (enable) glEnableClientState(cap);
    else glDisableClientState(cap);
}
API void APIENTRY glEnableVertexArrayEXT(GLuint vao, GLenum cap) { MGL_CTX(); extClientArray(ctx, vao, cap, true); }
API void APIENTRY glDisableVertexArrayEXT(GLuint vao, GLenum cap) { MGL_CTX(); extClientArray(ctx, vao, cap, false); }

API void APIENTRY glGetVertexArrayIntegeri_vEXT(GLuint vao, GLuint index, GLenum pname, GLint* param) {
    MGL_CTX();
    ExtVao binding(ctx, vao);
    if (!binding.valid) return;
    switch (pname) {
    case GL_TEXTURE_COORD_ARRAY: case GL_TEXTURE_COORD_ARRAY_SIZE: case GL_TEXTURE_COORD_ARRAY_TYPE:
    case GL_TEXTURE_COORD_ARRAY_STRIDE: case GL_TEXTURE_COORD_ARRAY_BUFFER_BINDING: {
        if (index >= 8) return ctx->setError(GL_INVALID_VALUE);
        GLint old = GL_TEXTURE0;
        glGetIntegerv(GL_CLIENT_ACTIVE_TEXTURE, &old);
        glClientActiveTexture(GL_TEXTURE0 + index);
        glGetIntegerv(pname, param);
        glClientActiveTexture(old);
        break;
    }
    default: glGetVertexAttribiv(index, pname, param);
    }
}

API void APIENTRY glGetVertexArrayPointeri_vEXT(GLuint vao, GLuint index, GLenum pname, void** out) {
    MGL_CTX();
    ExtVao binding(ctx, vao);
    if (!binding.valid) return;
    if (pname == GL_TEXTURE_COORD_ARRAY_POINTER) glGetPointeri_vEXT(pname, index, out);
    else glGetVertexAttribPointerv(index, pname, out);
}
