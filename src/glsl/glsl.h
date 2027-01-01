// metalgldrv GLSL compiler: public interface used by the GL runtime.
//
// The compiler is split in two phases mirroring GL:
//   compile()  - glCompileShader: preprocess, parse, type-check one shader object.
//   link()     - glLinkProgram: cross-stage validation, interface matching,
//                resource layout assignment and reflection.
// MSL is generated per *pipeline variant* (generateMSL), because some stage
// combinations (GS -> mesh, tessellation -> compute + mesh) and some fixed
// function state (vertex fetch formats for the non-stage_in paths) change the
// generated code.
//
// Coordinate conventions (shared with the runtime, see docs/ARCHITECTURE.md):
//   * Every texture/renderbuffer stores GL row 0 in Metal row 0. Vertex-ish
//     stages emit position.y = -y so GL window y == Metal raster row; the
//     runtime flips once when presenting the default framebuffer.
//   * Clip-space z is remapped to [0,1] by the shader using MGLSys::depthMode.
//   * Front-face winding is inverted by the runtime to compensate for the flip.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace glsl {

// Task and Mesh (EXT_mesh_shader) come after Compute so the classic stages keep their indices.
enum class Stage : uint8_t { Vertex, TessControl, TessEval, Geometry, Fragment, Compute, Task, Mesh, Count };
constexpr int kClassicStageCount = 6;  // stages without Task/Mesh (program pipeline argument table size)

// ---------------------------------------------------------------------------
// Shader objects
// ---------------------------------------------------------------------------
struct Shader;  // opaque, immutable after compile

struct CompileResult {
    std::shared_ptr<const Shader> shader;  // null on failure
    std::string infoLog;
    std::vector<std::string> unsupportedExtensions;  // #extension names this compiler doesn't support
};

// Implementation limits the compiler enforces (must match the runtime's GL_MAX_* queries, src/gl/context.h).
namespace limits_detail {
enum : int {
#define X(name, glenum, value) name##_v = value,
#include "glsl/limits.def"
#undef X
};
}  // namespace limits_detail
constexpr int kMaxCombinedTextureImageUnits = limits_detail::gl_MaxCombinedTextureImageUnits_v;
constexpr int kMaxImageUnits = limits_detail::gl_MaxImageUnits_v;
// GL_MAX_IMAGE_SAMPLES / gl_MaxImageSamples under METALGLDRV_STRICT (limits.def has the default, 0):
// multisample images through per-sample shadows (src/gl/draw.mm).
constexpr int kStrictMaxImageSamples = 4;  // must match mgl::kMaxImageUnits (static_assert in context.mm)
constexpr int kMaxUniformBufferBindings = 84;
constexpr int kMaxShaderStorageBufferBindings = 16;
constexpr int kMaxAtomicCounterBufferBindings = limits_detail::gl_MaxAtomicCounterBindings_v;

// Leniency for applications whose shaders break GLSL rules, set by per-application profiles
// (src/gl/app_profiles.cpp). Names in comments are the Mesa driconf options they mirror. All off by default.
struct Quirks {
    bool forceExtensionsWarn = false;  // force_glsl_extensions_warn: "#extension X : require" of an unsupported X only warns
    bool vsPositionAlwaysInvariant = false;  // vs_position_always_invariant: gl_Position is invariant in every program
};

struct CompileOptions {
    bool sparseTexture = false;  // GL_ARB_sparse_texture2 / GL_ARB_sparse_texture_clamp (device supports sparse textures)
    // Extensions this device supports beyond supportedExtensions() (#extension and predefined macros).
    const std::vector<std::string>* deviceExtensions = nullptr;
    // METALGLDRV_STRICT level (DeviceCaps::strictLevel): strict() limits that differ (gl_MaxImageSamples) and
    // strict-only extensions; superStrict() the extensions of the most expensive emulations.
    int strictLevel = 0;
    bool strict() const { return strictLevel >= 1; }
    bool superStrict() const { return strictLevel >= 2; }
    // Extensions an application profile hides (names; a trailing '*' is a prefix): not accepted by
    // #extension and not predefined as macros.
    const std::vector<std::string>* hiddenExtensions = nullptr;
    Quirks quirks;
};
// Shader extensions that exist only when CompileOptions::sparseTexture is set.
const std::vector<std::string>& sparseTextureExtensions();

// KHR_blend_equation_advanced equations (GL enums), in the bit order of Layout::blendSupport /
// Reflection::blendSupport and the index order of VariantKey::advancedBlend.
constexpr uint32_t kAdvancedBlendEquations[15] = {
    0x9294 /* MULTIPLY */,  0x9295 /* SCREEN */,     0x9296 /* OVERLAY */,    0x9297 /* DARKEN */,
    0x9298 /* LIGHTEN */,   0x9299 /* COLORDODGE */, 0x929A /* COLORBURN */,  0x929B /* HARDLIGHT */,
    0x929C /* SOFTLIGHT */, 0x929E /* DIFFERENCE */, 0x92A0 /* EXCLUSION */,  0x92AD /* HSL_HUE */,
    0x92AE /* HSL_SATURATION */, 0x92AF /* HSL_COLOR */, 0x92B0 /* HSL_LUMINOSITY */};
// VariantKey::advancedBlend flags above the equation number.
enum : uint8_t { kAdvancedBlendEquationMask = 0x1f, kAdvancedBlendNoDstAlpha = 0x20, kAdvancedBlendClamp = 0x40 };

CompileResult compile(Stage stage, const std::vector<std::string>& sources, const CompileOptions& opts = {});
// Approximate AST storage for cache budgets, including nodes created by macro expansion.
size_t shaderArenaBytes(const Shader& shader);

// ---------------------------------------------------------------------------
// SPIR-V shader modules (ARB_gl_spirv). glShaderBinary stores a parsed module;
// glSpecializeShader selects an entry point, applies specialization constants and
// decompiles it to GLSL 4.60 that compile() consumes (src/glsl/spirv.cpp).
// ---------------------------------------------------------------------------
struct SpirvModule;  // opaque, immutable

// Checks the header and instruction stream; null (and *error) when malformed.
std::shared_ptr<const SpirvModule> parseSpirv(const void* data, size_t bytes, std::string* error);

enum class SpecializeStatus : uint8_t {
    Ok,             // result.compile.shader is set
    BadEntryPoint,  // no entry point with that name for the stage (GL_INVALID_VALUE)
    BadConstantId,  // a constant index names no specialization constant (GL_INVALID_VALUE)
    Failed,         // module could not be translated (compile status FALSE, see infoLog)
};
struct SpecializeResult {
    SpecializeStatus status = SpecializeStatus::Failed;
    CompileResult compile;
    std::string glsl;  // generated GLSL (debugging; METALGLDRV_DUMP_SPIRV prints it)
};
SpecializeResult specializeSpirv(const SpirvModule& module, Stage stage, const std::string& entryPoint,
                                 const std::vector<std::pair<uint32_t, uint32_t>>& constants, const CompileOptions& opts = {});
// SPIR-V extensions accepted in OpExtension (GL_SPIR_V_EXTENSIONS).
const std::vector<std::string>& supportedSpirvExtensions();

// ---------------------------------------------------------------------------
// Program reflection. All "type" fields are GL enums (GL_FLOAT_VEC4, GL_SAMPLER_2D...).
// ---------------------------------------------------------------------------

// Each program owns an argument buffer made of 8-byte slots, laid out by the
// linker. Slot contents are written by the runtime before every draw/dispatch:
//   Ubo/Ssbo/AtomicCounter/DefaultUniforms : GPU address (uint64)
//   Texture/Image                          : MTLResourceID of the bound view
//   Sampler                                : MTLResourceID of the sampler state
//   BufferSize                             : uint64 byte size of the bound SSBO range
//                                            (for runtime-sized arrays .length())
//   LodBias                                : float (low 32 bits) texture LOD bias of the sampler
//                                            (Metal sampler states carry no bias; shaders add it)
enum class SlotKind : uint8_t { Handle, HandleTable, DefaultUniforms, SystemValues, Ubo, Ssbo, AtomicCounter, Texture, Sampler, Image, BufferSize, XfbBuffer,
                                SubroutineIndices /* index = Stage: GPU address of uint[numLocations] selected subroutine indices */,
                                LodBias /* like Sampler: float (low 32 bits) GL_TEXTURE_LOD_BIAS of the unit's effective sampler */,
                                SamplerBorder /* integer samplers: GPU address of int4[2] {border color, clamp-to-border axis mask} */,
                                ImageSamples /* multisample images: uint2 {sample count of the bound image, 0} */ };

struct Slot {
    SlotKind kind;
    uint32_t index;  // UBO/SSBO: block index; Texture/Sampler/Image: uniform index (+array element in `element`)
    uint32_t element = 0;
    uint32_t textureTarget = 0;  // for textures: GL_TEXTURE_2D etc expected by the sampler type
};

struct Attribute {  // active vertex shader inputs
    std::string name;
    uint32_t type;       // GL_FLOAT_VEC4 ...
    int arraySize;       // 1 for non-arrays
    int location;        // assigned (explicit, glBindAttribLocation, or by linker)
    int locationsUsed;   // matrices/arrays/dvec use several
};

struct FragOutput {
    std::string name;
    uint32_t type;
    int arraySize;
    int location;
    int index;  // dual source blend index
};

struct Uniform {  // GL "active uniform" (default block or block member)
    std::string name;       // full name, arrays get "[0]"
    uint32_t type;
    int arraySize;          // 1 for non-arrays
    int blockIndex = -1;    // -1: default block
    int offset = -1;        // byte offset in its block (default block uses MSL layout)
    int arrayStride = 0;
    int matrixStride = 0;
    bool rowMajor = false;
    int location = -1;      // default block only; arrays occupy [location, location+arraySize)
    int handleGroupSize = 0;
    int handleSlot = -1;    // bindless handle or index of the unit fallback
    int slot = -1;          // sampler/image uniforms: first argument slot (array elements follow)
    int binding = 0;        // initial texture unit / image unit / atomic counter binding
    int atomicCounterBufferIndex = -1;
    uint32_t stageMask = 0; // 1 << Stage referencing it
};

struct Block {  // uniform block or shader storage block
    std::string name;       // block name (arrays: "Name[0]" entries are separate blocks)
    int binding = 0;        // initial binding from layout(binding=)
    uint32_t dataSize = 0;  // GL_BUFFER_DATA_SIZE (std140/std430/shared)
    std::vector<int> activeUniforms;  // indices into LinkedProgram::uniforms (UBO) or bufferVariables (SSBO)
    int slot = -1;          // argument slot holding the buffer address
    int sizeSlot = -1;      // SSBO: slot receiving bound range size (or -1)
    uint32_t stageMask = 0;
};

struct BufferVariable {  // GL_BUFFER_VARIABLE program interface
    std::string name;
    uint32_t type;
    int arraySize, blockIndex, offset, arrayStride, matrixStride;
    bool rowMajor;
    int topLevelArraySize, topLevelArrayStride;
};

struct AtomicCounterBuffer {
    int binding;
    uint32_t dataSize;
    std::vector<int> activeUniforms;
    int slot;
    uint32_t stageMask;
};

struct XfbVarying {
    std::string name;
    uint32_t type;
    int arraySize;
    int buffer, offset;
};

// GL_PROGRAM_INPUT / GL_PROGRAM_OUTPUT resources: active inputs of the first stage and active
// outputs of the last stage, built-ins included (gl_VertexID, gl_PerVertex.gl_Position, ...).
struct InterfaceVar {
    std::string name;      // arrays end in "[0]"; block members are "Block.member"
    uint32_t type = 0;
    int arraySize = 1;
    int location = -1;     // -1 for built-ins and variables without a location
    int locationIndex = -1;  // fragment outputs: dual-source index; -1 otherwise
    int component = 0;
    bool perPatch = false;
    uint32_t stageMask = 0;
};

struct LinkInput {
    bool operator==(const LinkInput&) const = default;
    std::vector<std::shared_ptr<const Shader>> shaders;
    std::map<std::string, int> attribBindings;    // glBindAttribLocation
    std::map<std::string, int> fragDataBindings;  // glBindFragDataLocation(Indexed)
    std::map<std::string, int> fragDataIndices;
    std::vector<std::string> xfbVaryings;         // glTransformFeedbackVaryings
    bool xfbInterleaved = true;
    bool separable = false;
    // METALGLDRV_STRICT level: strict() emits the accuracy features that cost performance and aren't
    // needed for conformance (integer border colors, ...); superStrict() the most expensive ones.
    int strictLevel = 0;
    bool strict() const { return strictLevel >= 1; }
    bool superStrict() const { return strictLevel >= 2; }
    // texelFetch outside the texture / mip range returns zero (robust access; on under strict).
    bool robustTexelFetch = false;
};

struct LinkedProgram;  // opaque compiled program state (holds the per-stage IR)

// Additional reflection for multi-pass pipelines (filled by the linker).
struct MultiPassInfo {
    uint32_t tcsVertexOutBytes = 0;   // bytes per control point record in MGLDrawInfo::tcsVertexOut
    uint32_t tcsPatchOutBytes = 0;    // bytes per patch record in MGLDrawInfo::tcsPatchOut (levels at 0: outer[4], inner[2])
    uint32_t tcsOutputVertices = 0;   // control points per output patch (patch input size when there is no TCS: 0 = use patchVertices)
    uint32_t xfbStride[4] = {0, 0, 0, 0};
    uint32_t xfbBufferMask = 0;       // buffers written by transform feedback
    uint32_t xfbBufferStream[4] = {0, 0, 0, 0};  // vertex stream captured into each buffer
    uint32_t tesVertexOutBytes = 0;   // bytes per TES output record (tessellation feeding a GS or transform feedback)
};

// A tessellation level the TCS writes as a function of constants and default-block uniforms, as a
// postfix program over floats the runtime evaluates at draw time (Reflection::tessLevels).
struct TessLevelOp {
    enum Kind : uint8_t {
        Const,              // push value
        Float, Int, UInt,   // push the default-block uniform at `offset` (integers converted to float)
        Neg, Add, Sub, Mul, Div, Min, Max, Clamp,
    } kind = Const;
    uint32_t offset = 0;
    float value = 0;
};

// ARB_shader_subroutine (per stage)
struct SubroutineUniform {
    std::string name;
    int location = -1;               // GL subroutine uniform location (per stage); arrays occupy [location, location+arraySize)
    int arraySize = 1;               // total elements (arrays of arrays are flattened)
    std::vector<int> dims;           // array dimensions, outermost first (empty: not an array)
    std::vector<int> compatible;     // indices into StageSubroutines::functions
};
struct StageSubroutines {
    std::vector<std::string> functions;      // GL subroutine index = position
    std::vector<SubroutineUniform> uniforms;
    int numLocations = 0;                    // GL_ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS
    int slot = -1;                           // argument slot holding a GPU address of `uint index[numLocations]`
};

struct Reflection {
    int numViews = 1;
    uint32_t stageMask = 0;
    std::vector<Attribute> attributes;
    std::vector<FragOutput> fragOutputs;
    std::vector<Uniform> uniforms;
    std::vector<Block> uniformBlocks;
    std::vector<Block> storageBlocks;
    std::vector<BufferVariable> bufferVariables;
    std::vector<AtomicCounterBuffer> atomicCounterBuffers;
    std::vector<XfbVarying> xfbVaryings;  // gl_NextBuffer / gl_SkipComponentsN entries have type 0
    std::vector<InterfaceVar> programInputs, programOutputs;
    std::vector<Slot> slots;              // argument buffer layout (slot i at byte offset 8*i)
    uint32_t defaultUniformSize = 0;      // bytes of the default uniform block (MSL layout)
    int localSize[3] = {1, 1, 1};         // compute
    // geometry
    uint32_t gsInputPrimitive = 0, gsOutputPrimitive = 0;  // GL_TRIANGLES...
    int gsMaxVertices = 0, gsInvocations = 1;
    // tessellation
    int tcsOutputVertices = 0;
    uint32_t tesPrimitiveMode = 0, tesSpacing = 0, tesOrder = 0;
    bool tesPointMode = false;
    // Tessellation fast path (VariantKey::tessFused). tessFusable: the program allows it (VS + TES, no GS;
    // triangles or quads, not point_mode; no TCS barrier(); at most 4 TCS output vertices; no memory writes
    // or subgroup operations before rasterization; the TES doesn't write gl_Layer / gl_ViewportIndex; the
    // fragment shader doesn't read gl_PrimitiveID and its inputs fit a classic vertex function). A draw takes
    // it when its levels make every patch one primitive at the domain corners, or, with tesAffine (every TES
    // output used later is affine in gl_TessCoord, and those the fragment shader doesn't interpolate
    // perspective-correctly at the pixel centre are constant per patch), whenever no patch is culled.
    // tessLevels: gl_TessLevelOuter[0..3] (0-3) and gl_TessLevelInner[0..1] (4, 5) as the TCS writes them,
    // for the levels the domain uses (empty when the CPU can't compute them; without a TCS the levels are
    // GL_PATCH_DEFAULT_OUTER/INNER_LEVEL).
    bool tessFusable = false, tesAffine = false;
    // The VS and TCS have no memory writes or subgroup operations, so the emulation may run several patches in one
    // object threadgroup (EntryPoint::patchesPerObjectGroup).
    bool tessBatchable = false;
    // Metal's tessellator can run the program (VariantKey::tessMetal): VS + TES, no GS, triangles or quads, not
    // point_mode; the TES has no memory writes or subgroup operations and doesn't write gl_Layer /
    // gl_ViewportIndex; the fragment shader doesn't read gl_PrimitiveID and its inputs fit a classic vertex function.
    bool tessMetal = false;
    std::vector<TessLevelOp> tessLevels[6];
    // mesh shaders (EXT_mesh_shader)
    int taskLocalSize[3] = {1, 1, 1}, meshLocalSize[3] = {1, 1, 1};
    int meshMaxVertices = 0, meshMaxPrimitives = 0;
    uint32_t meshOutputPrimitive = 0;  // GL_POINTS / GL_LINES / GL_TRIANGLES
    bool usesFragDepth = false, earlyFragmentTests = false, usesDiscard = false;
    // The fragment shader only computes its color outputs: no discard, gl_FragDepth, gl_SampleMask, memory writes or
    // subgroup operations. Without color attachments (or with all of them masked) it changes nothing: a depth-only
    // pass (shadow maps) runs without it.
    bool fsOutputOnly = false;
    // ARB_post_depth_coverage (super strict): the fragment shader declares post_depth_coverage and reads
    // gl_SampleMaskIn, which must hold only the samples that passed the early depth/stencil tests (VariantKey::pdc).
    bool postDepthCoverage = false;
    uint16_t blendSupport = 0;              // fragment shader blend_support_* qualifiers (KHR_blend_equation_advanced)
    bool usesFp64 = false;
    bool usesFlatShading = false;           // any flat-qualified input reaching the fragment shader
    bool writesLayer = false, writesViewportIndex = false;  // by the last pre-rasterization stage
    // EXT_fragment_shading_rate (METALGLDRV_STRICT): the last pre-rasterization stage writes
    // gl_PrimitiveShadingRateEXT; the fragment shader forces the 1x1 rate (writes gl_FragDepth or
    // gl_SampleMask, shades per sample, or reads gl_FragCoord without enabling the extension).
    bool writesPrimitiveShadingRate = false, fsrForce1x1 = false;
    // VS + FS only, but the fragment inputs exceed what a classic Metal vertex function can pass (124 scalars):
    // draw through PipelineKind::MeshGeometry, which runs the vertex shader in a mesh stage and spills the excess.
    bool vsMeshPassthrough = false;
    MultiPassInfo multipass;
    std::vector<uint8_t> defaultUniformInit;  // initial contents of the default uniform block (defaultUniformSize bytes)
    StageSubroutines subroutines[(int)Stage::Count];
};

struct LinkResult {
    std::shared_ptr<const LinkedProgram> program;  // null on failure
    Reflection reflection;
    std::string infoLog;
};

LinkResult link(const LinkInput& input);

// ---------------------------------------------------------------------------
// MSL generation
// ---------------------------------------------------------------------------

// Metal vertex formats are expressed as GL terms; the generator chooses
// stage_in when possible and manual fetch otherwise.
struct VertexFetch {
    bool operator==(const VertexFetch&) const = default;
    bool enabled = false;      // false -> attribute comes from MGLSys current attrib value
    uint32_t glType = 0;       // GL_FLOAT, GL_UNSIGNED_BYTE, GL_INT_2_10_10_10_REV ...
    uint8_t size = 4;          // 1..4 or GL_BGRA (stored as 5)
    bool normalized = false;
    bool integer = false;      // glVertexAttribIPointer
    bool isDouble = false;     // glVertexAttribLPointer
    uint8_t binding = 0;       // vertex buffer binding index
    uint32_t relativeOffset = 0;
};

enum class PipelineKind : uint8_t {
    Classic,        // vertex [[stage_in]] + fragment
    MeshGeometry,   // VS+GS emulated with object+mesh, + fragment
    Tessellation,   // VS+TCS as compute kernel(s), TES(+GS) as object/mesh, + fragment
    Compute,
    XfbCapture,     // vertex-processing stages as compute kernel writing xfb buffers
    Mesh,           // EXT_mesh_shader: optional task (object) + mesh, + fragment
};

struct VariantOptions {
    bool operator==(const VariantOptions&) const = default;
    PipelineKind kind = PipelineKind::Classic;
    uint8_t primitive = 0;     // input GL primitive mode for GS/tess paths
    bool flatshadeLastVertex = true;
    bool rasterDiscard = false;
    // Classic path: locations whose int/uint input is fed integer data of the other
    // signedness (GL allows it, Metal attribute formats don't); declared flipped + cast.
    uint32_t attribSignFlip = 0;
    // Classic path: pull vertex attributes from MGLDrawInfo (buffer 22, formats in
    // `attribs`) instead of [[stage_in]]; used for layouts Metal's vertex fetch rejects.
    bool manualFetch = false;
    // Classic path: the vertex shader also writes transform feedback (MGLDrawInfo at buffer 22,
    // non-indexed draw over the decomposed primitive list); used when it has side effects.
    bool xfbInVertex = false;
    // Fragment: run at sample rate (GL_SAMPLE_SHADING with MIN_SAMPLE_SHADING_VALUE > 0).
    bool sampleShading = false;
    // Fragment: AND the coverage with MGLSys::sampleMask (GL_SAMPLE_MASK) and the
    // GL_SAMPLE_COVERAGE mask derived from MGLSys::sampleCoverage.
    bool sampleMask = false;
    // Argument slots (< 64) of image uniforms bound to sparse textures: their loads, stores and
    // atomics check residency, as accesses to uncommitted texels must read zero and change
    // nothing (ARB_sparse_texture2), but would otherwise hit lines left in the GPU caches.
    uint64_t sparseImageSlots = 0;
    // Texture slots (< 64) of multisample samplers bound to sparse multisample textures, which are
    // stored as 2D arrays with one slice per sample (layer * samples + sample, the layout of
    // multisample image shadows) so that images can write them; msArray4: those with 4 samples (else 2).
    uint64_t msArraySlots = 0, msArray4 = 0;
    // Fragment: KHR_blend_equation_advanced on color output 0: 1 + index into kAdvancedBlendEquations
    // (0 = none), plus kAdvancedBlendNoDstAlpha / kAdvancedBlendClamp. The shader reads the destination
    // with framebuffer fetch and blends; fixed-function blending is off for that attachment.
    uint8_t advancedBlend = 0;
    // Fragment: blending reads SRC1 factors but the shader has no index-1 output: the output at location 1
    // becomes the second source ([[color(0), index(1)]]), as Direct3D's dual-source blending and other GL
    // drivers do (Unigine binds its second output to location 1).
    bool source1FromLocation1 = false;
    // EXT_fragment_shading_rate (METALGLDRV_STRICT): coarse shading. The fragment shader computes the
    // effective rate from MGLFsr (bound at kBufFsr) and runs one invocation per coarse fragment (see
    // emitFS); the last pre-rasterization stage passes gl_PrimitiveShadingRateEXT (0 if it doesn't write
    // it) as the flat varying psr_0.
    bool fsr = false;
    // ARB_post_depth_coverage (super strict, Reflection::postDepthCoverage): the fragment shader ANDs gl_SampleMaskIn
    // with the samples a pre-pass marked in a coverage attachment (MGLPdc at kBufPdc) and adds MGLPdc::primBase to
    // gl_PrimitiveID; the variant also has the pre-pass fragment function mgl_fs_pdc (writes 1 to color 0), and the
    // vertex position is invariant so that both passes rasterize the same samples.
    bool pdc = false;
    bool softwareReduction = false;  // strict mode, a bound sampler requests MIN or MAX
    uint8_t depthBounds = 0;  // EXT_depth_bounds_test: 1 single sample, 2 multisampled
    // Tessellation: run pass 1 (VS + TCS) as the mgl_tcs compute kernel even when the patch fits the
    // object stage's payload (METALGLDRV_TESS_PASS1=compute; the counted paths always use the kernel).
    bool tessComputePass = false;
    // Tessellation fast path (Reflection::tessFused, the draw's levels make every patch exactly one
    // primitive at the domain corners): a classic vertex function runs, per output vertex, the VS for
    // the patch's `tessFused` input vertices, the TCS for all its invocations and the TES at the corner.
    uint8_t tessFused = 0;
    // Tessellation on Metal's tessellator (Reflection::tessMetal, classic drawPatches; draw.mm executeTessMetal): pass 1 is
    // the mgl_tcs kernel, which also writes Metal's half-precision factors (MGLDrawInfo::tessFactors), and the TES
    // runs as the post-tessellation vertex function mgl_tes_vs in front of a classic fragment function.
    bool tessMetal = false;
    // Tessellation: GL_PATCH_VERTICES of the draw (0 = unknown). The TCS's per-vertex input arrays (and the TES's
    // without a TCS) get that many elements instead of gl_MaxPatchVertices, the TES's the TCS output vertex count;
    // indices into them are clamped.
    uint8_t patchVertices = 0;

    bool usesVertexFetch() const {
        return manualFetch || xfbInVertex || (kind != PipelineKind::Classic && kind != PipelineKind::Compute);
    }
};

struct VariantKey : VariantOptions {
    VertexFetch attribs[32];  // indexed by location
    bool operator==(const VariantKey& other) const {
        if (!VariantOptions::operator==(other)) return false;
        // Ordinary draws use a Metal vertex descriptor. Avoid walking the
        // whole VAO on every shader cache hit.
        if (usesVertexFetch()) {
            for (int i = 0; i < 32; ++i)
                if (attribs[i] != other.attribs[i]) return false;
        }
        return true;
    }
};

struct EntryPoint {
    std::string name;  // MSL function name
    Stage glStage;     // stage it mostly represents
    enum Kind : uint8_t { Vertex, Fragment, Kernel, Object, Mesh } kind;
    int threadsPerThreadgroup[3] = {1, 1, 1};
    uint32_t payloadBytes = 0;   // object -> mesh
    uint32_t maxMeshVertices = 0, maxMeshPrimitives = 0;
    uint32_t spillRecordBytes = 0;  // Mesh: bytes per primitive of spilled varyings (0 = none)
    uint32_t scratchWordsPerItem = 0;  // mgl_gs_copy: size of each item's MGLDrawInfo::gsRecord area
    uint32_t patchesPerObjectGroup = 1;  // mgl_tes_obj: patches per object threadgroup (grid x = patches / this, rounded up)
    // Fragment: the entry point only writes color outputs; nothing it adds changes coverage or depth (GL_SAMPLE_MASK,
    // the compatibility alpha test, coarse shading's discards, gl_FragDepth). With Reflection::fsOutputOnly, a pipeline
    // without color writes may leave it out.
    bool colorOnly = false;
    bool usesDrawID = false;  // classic vertex function needs a different MGLSys per sub-draw
};

struct MSLOutput {
    std::string source;
    std::vector<EntryPoint> entryPoints;
    std::string error;  // nonempty on failure
};

MSLOutput generateMSL(const LinkedProgram& program, const VariantKey& key);
// Program pipelines: pre-rasterization and fragment stages from different separable programs
// (stages[s] = program providing stage s, or null). Each stage reads its own program's argument
// buffer; MGLArgs at buffer 0 is then a table of 6 GPU addresses indexed by Stage.
MSLOutput generateMSL(const LinkedProgram* const stages[(int)Stage::Count], const VariantKey& key);
MultiPassInfo multipassInfo(const LinkedProgram* const stages[(int)Stage::Count]);

// ---------------------------------------------------------------------------
// Runtime <-> shader ABI. Mirrored verbatim in the MSL prelude.
// ---------------------------------------------------------------------------
// Argument table buffer indices
enum : uint32_t {
    kBufArgs = 0,         // program argument buffer (slots)
    kBufSys = 1,          // MGLSys
    kBufVertex0 = 2,      // vertex buffer bindings 0..15 -> 2..17 (stage_in path)
    kMaxVertexBuffers = 16,
    kBufXfb0 = 18,        // transform feedback buffers 0..3
    kBufStageIO = 22,     // scratch buffers for multi-pass pipelines (GS/tess)
    kBufFsr = 23,         // MGLFsr (fragment stage of VariantKey::fsr pipelines)
    kBufDepthBounds = 25,  // stored depth snapshot + bounds
    kBufPdc = 24,         // MGLPdc (fragment stage of VariantKey::pdc pipelines)
};

// ARB_post_depth_coverage state of a VariantKey::pdc draw: the MTLResourceIDs of the pre-pass coverage attachment
// (R8Unorm, 1 where a sample passed the depth/stencil tests) as a 2D multisample array (sampled framebuffers) or a
// 2D array (single-sampled), the other one null; primBase is added to gl_PrimitiveID (draws split per primitive);
// layered: the pass is layered and the last pre-rasterization stage writes gl_Layer (else the coverage is layer 0).
struct alignas(16) MGLPdc {
    uint64_t coverageMS;
    uint64_t coverage;
    uint32_t primBase;
    uint32_t layered;
    uint32_t pad[2];
};

// EXT_fragment_shading_rate state of a draw (VariantKey::fsr). `state` packs the draw rate
// (bits 0-3, (log2 width << 2) | log2 height, as gl_ShadingRateEXT), combiner ops 0 and 1
// (bits 4-6 and 7-9: 0 KEEP, 1 REPLACE, 2 MIN, 3 MAX, 4 MUL), bit 10 an attachment is bound,
// and log2 of its texel width / height (bits 11-15 / 16-20). `attachment` is the MTLResourceID of
// an R8Uint 2D view of the shading-rate attachment.
struct alignas(16) MGLFsr {
    uint32_t state;
    uint32_t pad;
    uint64_t attachment;
};

// A dvec3/dvec4 vertex input at location L arrives in two Metal attributes: L and this one.
// `wideMask` has a bit set for every location holding a dvec3/dvec4. Metal has attributes 0..30,
// so the second half of location 15 takes the slot of a location without one.
inline int secondHalfAttribute(int loc, uint32_t wideMask) {
    if (loc < 15) return 16 + loc;
    for (int i = 0; i < 15; i++)
        if (!(wideMask >> i & 1)) return 16 + i;
    return 31;
}

struct alignas(16) MGLSys {
    float depthRangeNear, depthRangeFar;   // glDepthRange
    uint32_t depthMode;                    // 0: GL [-1,1] -> [0,1] remap, 1: GL_ZERO_TO_ONE
    uint32_t clipDistanceMask;             // glEnable(GL_CLIP_DISTANCEi)
    float viewport[4];                     // x, y, w, h of viewport 0
    float pointSize;                       // glPointSize (when program doesn't write gl_PointSize)
    uint32_t flags;                        // bit0: program point size, bit1: point sprite origin lower-left, bit2: upper-left clip origin, bit3: invert sample coverage,
                                           // bit4: non-indexed draw (gl_BaseVertex = 0)
    int32_t baseVertex, baseInstance;      // gl_BaseVertex / gl_BaseInstance / gl_DrawID support
    int32_t drawID, firstVertex;
    uint32_t sampleMask;
    float alphaRef;                        // compat alpha test
    uint32_t alphaFunc;                    // compat alpha test (GL_ALWAYS -> disabled)
    float minSampleShading;
    float renderTargetHeight;              // height of the bound framebuffer (layout(origin_upper_left) gl_FragCoord)
    float sampleCoverage;                  // GL_SAMPLE_COVERAGE value (1 when disabled); flags bit3: invert
    float tessDefaultOuter[4];             // GL_PATCH_DEFAULT_OUTER_LEVEL (used when there is no TCS)
    float tessDefaultInner[2];             // GL_PATCH_DEFAULT_INNER_LEVEL
    uint32_t pad2[2];
    float currentAttrib[32][4];            // glVertexAttrib* values for disabled arrays
    double currentAttribD[16][4];          // the same as doubles (glVertexAttribL*; dvec inputs)
};

// Per-draw description for pipelines without stage_in (PipelineKind::MeshGeometry,
// Tessellation, XfbCapture), bound at argument-table index kBufStageIO.
// Vertex attribute formats for manual fetch come from VariantKey::attribs.
struct alignas(16) MGLDrawInfo {
    uint64_t vertexBuffer[16];    // GPU address of vertex binding b (binding offset applied)
    uint32_t vertexStride[16];
    uint32_t vertexDivisor[16];   // 0 = per vertex
    uint64_t indexBuffer;         // 0 = non-indexed (vertex id = firstVertex + i)
    uint32_t indexType;           // 0 none, 2 = uint16, 4 = uint32 (u8 is widened by the runtime)
    uint32_t count;               // index/vertex count of the draw
    int32_t baseVertex;
    uint32_t baseInstance;
    uint32_t firstVertex;
    uint32_t instanceCount;
    uint32_t primitiveCount;      // input primitives per instance (after topology decomposition)
    uint32_t primitiveMode;       // GL mode of the draw (lists after runtime expansion of fans/loops)
    uint32_t verticesPerPrimitive;// 1,2,3,4 (lines adj),6 (tris adj), patch size for GL_PATCHES
    uint32_t patchVertices;
    // transform feedback
    uint64_t xfbBuffer[4];        // GPU address (binding offset applied)
    uint32_t xfbStride[4];        // bytes per captured vertex in each buffer
    uint32_t xfbCapacity[4];      // max vertices that fit in each buffer
    uint32_t xfbVertexBase;       // vertices already written by earlier draws in this xfb session
    uint32_t pad0;
    // tessellation scratch (allocated by the runtime, sized from Reflection)
    uint64_t tcsVertexOut;        // patchCount * tcsOutputVertices * tcsVertexOutBytes
    uint64_t tcsPatchOut;         // patchCount * tcsPatchOutBytes (includes tess levels first: outer[4], inner[2] floats)
    uint64_t counters;            // device atomic counters (primitives generated/written)
    // Counted multi-pass work (GS / tessellation output whose size only the GPU knows):
    // a count kernel fills itemCounts, the runtime reads them back, computes prefix sums
    // into itemOffsets and runs the write kernels (see docs/glsl-compiler.md).
    uint64_t itemCounts;          // uint4 per work item (written by mgl_tes_count / mgl_gs_count)
    uint64_t itemOffsets;         // uint4 per work item (first output primitive per stream / TES vertex+primitive)
    uint64_t tesVertexOut;        // TES output records (multipass.tesVertexOutBytes each)
    uint64_t tesPrimOut;          // TES primitive list: vertex indices into tesVertexOut, tesVerticesPerPrimitive each
    uint32_t itemCount;           // work items of the counted pass
    uint32_t tesPrimCount;        // primitives in tesPrimOut
    uint32_t xfbPrimLimit[4];     // per stream: output primitives that fit in the bound buffers (capture stops there)
    uint32_t xfbStreamBase[4];    // per stream: vertices already captured in this session
    uint32_t xfbBufferStream[4];  // stream feeding each buffer
    uint64_t gsRecord;            // optional: mgl_gs_count stores each item's captured primitives here
                                  // (EntryPoint::scratchWordsPerItem uint32 per item); mgl_gs_copy places them
    uint64_t stats;               // pipeline statistics: uint[3] {GS primitives, TES invocations, tess primitives}, or 0
    // Varying spill (mesh producers whose fragment inputs exceed Metal's 124 mesh output scalars):
    // spillBuffer holds EntryPoint::spillRecordBytes per emitted vertex, slots from *spillCounter.
    uint64_t spillBuffer;
    uint64_t spillCounter;        // device atomic_uint
    uint32_t spillCapacity;       // records that fit in spillBuffer
    uint32_t gridBase;            // added to the threadgroup x position of mesh grids drawn in chunks (kMeshGridChunk)
    // Tessellation: the sub-draws of the draw (all of a multi-draw's, or one), sorted by firstPatch.
    // Patch p of the grid (primitiveCount patches over all sub-draws) belongs to the last sub-draw
    // with firstPatch <= p; control point j of its patch q = p - firstPatch is list position
    // q * patchVertices + j of the sub-draw, read as subDrawIndexType says.
    uint64_t subDraws;            // MGLSubDraw[subDrawCount]
    uint32_t subDrawCount;
    uint32_t subDrawIndexType;    // 0: indexBuffer[first + i] (decomposed list), 1: first + i (non-indexed),
                                  // 2 / 4: uint16 / uint32 index i at `indices` (the GL index buffer); base vertex added
    uint32_t vertexBufferSize[16];// bytes from vertexBuffer[b] to the end of the buffer: fetches past it read the default value
    // VariantKey::tessMetal: Metal's tessellation factors per grid patch (MTLTriangleTessellationFactorsHalf, 4 halves, or
    // MTLQuadTessellationFactorsHalf, 6), written by mgl_tcs
    uint64_t tessFactors;
};

// One sub-draw of a tessellation draw (MGLDrawInfo::subDraws).
struct alignas(16) MGLSubDraw {
    uint32_t firstPatch;          // first patch of the sub-draw in the grid
    uint32_t drawID;              // gl_DrawID
    int32_t baseVertex;           // gl_BaseVertex (0 for non-indexed draws)
    uint32_t first;               // subDrawIndexType 0: offset into indexBuffer; 1: first vertex
    uint64_t indices;             // subDrawIndexType 2 / 4: GPU address of the sub-draw's first index
    uint32_t pad[2];
};


}  // namespace glsl
