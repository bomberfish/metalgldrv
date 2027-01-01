#include <cstdlib>
// GLSL AST -> Metal Shading Language.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <unordered_map>
#include <utility>

#include "glsl/builtins.h"
#include "glsl/fold.h"
#include "glsl/gl_enums.h"
#include "glsl/program.h"
#include "glsl/types.h"

namespace glsl {

std::string buildMSLPrelude(const std::string& body);

namespace {

struct EmitError {
    std::string msg;
};

struct Acc {
    std::string ptr, off;
    Type type;
    TL layout;
    bool device = false;
    uint32_t compStride = 0;  // vector whose components are strided (row-major matrix column)
    bool blockArray = false;  // Var of an array of blocks, needs indexing
    const BlockBinding* bb = nullptr;
    std::string blockIdx;     // blockArray: index so far (arrays of arrays of blocks)
    std::string sizeExpr;     // SSBO bound size expression
};

bool isSubgroupVar(BuiltinVar b) { return b >= BuiltinVar::SubgroupSize && b <= BuiltinVar::SubgroupID; }

bool isSimpleIdent(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s)
        if (!(std::isalnum((unsigned char)c) || c == '_' || c == '.' || c == '>' || c == '-')) return false;
    return !std::isdigit((unsigned char)s[0]);
}

const char* kSwz = "xyzw";
static const char* const kStageNs[] = {"vs", "tcs", "tes", "gs", "fs", "cs", "ts", "ms"};

class Emitter {
public:
    Emitter(const LinkedProgram& p, const VariantKey& k) : P(&p), P0(&p), K(k) {
        for (auto& x : SP) x = &p;
        stageMask_ = p.stageMask;
        usesFp64_ = p.refl.usesFp64;
    }
    // Program pipeline: each stage from its own (separable) program, each with its own
    // argument buffer (MGLArgs at buffer 0 then holds one pointer per stage).
    Emitter(const LinkedProgram* const stages[(int)Stage::Count], const VariantKey& k) : K(k) {
        multi_ = true;
        for (int i = 0; i < (int)Stage::Count; i++) {
            SP[i] = stages[i];
            if (stages[i] && (stages[i]->stageMask & (1u << i))) {
                stageMask_ |= 1u << i;
                if (!P0) P0 = stages[i];
                usesFp64_ |= stages[i]->refl.usesFp64;
            }
        }
        for (auto& x : SP) if (!x) x = P0;
        P = P0;
    }
    MSLOutput run();
    std::string recordSizes(MultiPassInfo& mp);

private:
    const LinkedProgram* P = nullptr;   // program of the current stage
    const LinkedProgram* P0 = nullptr;
    const LinkedProgram* SP[(int)Stage::Count] = {};
    bool multi_ = false;
    bool argsEmitted_[(int)Stage::Count] = {};
    uint32_t stageMask_ = 0;
    bool usesFp64_ = false;
    const StageCode& SC(Stage s) const { return SP[(int)s]->stages[(int)s]; }
    const Reflection& RF(Stage s) const { return SP[(int)s]->refl; }
    Stage lastPreRaster() const {
        for (Stage st : {Stage::Geometry, Stage::TessEval, Stage::Vertex})
            if (stageMask_ & (1u << (int)st)) return st;
        return Stage::Vertex;
    }
    // Expression giving a stage's argument buffer pointer inside entry points.
    std::string argsOf(Stage s) const { return multi_ ? std::string("A.") + kStageNs[(int)s] : "&A"; }
    int discardCount_ = 0;  // METALGLDRV_DEBUG_NODISCARD bisecting
    const VariantKey& K;
    MSLOutput out_;

    // per stage
    Stage stage_ = Stage::Vertex;
    const StageCode* sc_ = nullptr;
    std::string ns_;
    std::string helpers_;
    std::map<std::string, std::string> helperByKey_;
    int helperN_ = 0;
    std::vector<std::string> temps_;
    std::string retWriteback_;  // copy-out of out/inout parameters, emitted before every return
    const Function* curFn_ = nullptr;
    int tempN_ = 0;
    std::map<const Function*, std::string> fnNames_;
    std::set<std::string> fragInputsAvailable_;  // from the vertex stage
    static constexpr int kMeshOutputScalars = 124;  // Metal: unique scalars of a mesh vertex + primitive
    static constexpr int kMeshBytes = 32768 - 512;   // Metal: total mesh output size (with some slack)
    bool haveVsOutputs_ = false;
    bool hasShared_ = false;
    std::map<std::string, std::string> interpLeaf_;  // FS input leaf accessor (without "g.") -> In member, for interpolateAt*
    // EXT_fragment_shading_rate coarse shading (VariantKey::fsr) while the fragment stage is emitted; fsrInterp_: the
    // perspective flag of each interpolant (interpLeaf_ value) whose plane G keeps for interpolateAt*.
    bool fsr_ = false;
    std::map<std::string, bool> fsrInterp_;
    // Coarse shading: side effects (buffer/image stores, atomics) happen only in a lane that shades a fragment
    // with coverage (mgl_fl): the other lanes are helper invocations.
    std::string fsrStore(const std::string& s) { return fsr_ ? "(mgl_fl ? " + s + " : (void)0)" : s; }
    std::string fsrAtomic(const std::string& s, const std::string& type) { return fsr_ ? "(mgl_fl ? " + s + " : " + type + "(0))" : s; }
    // Leaves the function after a coarse-shading discard (also at each loop iteration, so that execution
    // past a discard always ends), returning the zero value.
    std::string fsrExit() {
        std::string r = "{ " + retWriteback_;
        if (!curFn_ || curFn_->ret.isVoid()) return r + "return; }";
        return r + "return " + mt(curFn_->ret) + "{}; }";
    }
    bool needEq_ = false;
    std::string payloadSpace_ = "object_data";  // address space of G::PL (task/mesh payload)

    [[noreturn]] void fail(const std::string& m) { throw EmitError{m}; }

    // ---- types -------------------------------------------------------------------
    static std::string scalarName(BT b) {
        switch (b) {
            case BT::Float: return "float";
            case BT::Double: return "ulong";
            case BT::Int: return "int";
            case BT::UInt: return "uint";
            case BT::Int64: return "long";
            case BT::UInt64: return "ulong";
            case BT::Bool: return "bool";
            default: return "void";
        }
    }
    static std::string vecName(BT b, int n) {
        if (n == 1) return scalarName(b);
        return scalarName(b) + std::to_string(n);
    }
    // in and out blocks of one stage may share a block name (separate interfaces)
    // MSL name of a struct. Different structs may have the same GLSL name in different scopes.
    std::map<const StructDef*, std::string> structNames_;
    std::map<std::string, std::vector<std::string>> structBodies_;  // name -> members of each struct called that
    std::string plainStructName(const StructDef* sd) {
        auto it = structNames_.find(sd);
        if (it != structNames_.end()) return it->second;
        std::string body;
        for (auto& m : sd->members) {
            const Type b = m.type.stripArrays();
            body += (b.base == BT::Struct && b.sdef && !b.sdef->isBlock ? plainStructName(b.sdef) : b.str()) + " " + m.name;
            for (int d : m.type.dims) body += "[" + std::to_string(d) + "]";
            body += ";";
        }
        auto& bodies = structBodies_[sd->name];
        size_t i = std::find(bodies.begin(), bodies.end(), body) - bodies.begin();
        if (i == bodies.size()) bodies.push_back(body);
        return structNames_[sd] = "S_" + sd->name + (i ? "_mgl" + std::to_string(i) : "");
    }
    std::string structName(const StructDef* sd) {
        if (!sd->isBlock) return plainStructName(sd);
        return std::string(sd->blockQ.storage == Storage::In ? "Bi_" : sd->blockQ.storage == Storage::Out ? "Bo_" : "B_") + sd->name;
    }
    std::string texType(const Type& t, uint8_t memory) {
        std::string T = scalarName(t.sampled == BT::Float ? BT::Float : t.sampled);
        bool image = t.base == BT::Image;
        std::string acc;
        if (image) acc = (memory & MemReadOnly) ? ", access::read" : (memory & MemWriteOnly) ? ", access::write" : ", access::read_write";
        if (t.base == BT::Sampler && t.shadow) {
            if (t.dim == Dim::Cube) return t.arrayed ? "depthcube_array<float>" : "depthcube<float>";
            return t.arrayed ? "depth2d_array<float>" : "depth2d<float>";
        }
        // Metal can't write multisample textures: multisample images are bound as per-sample
        // 2D-array shadows (draw.mm, msImageShadow), slice = layer * samples + sample.
        if (t.ms && image) return "texture2d_array<" + T + acc + ">";
        if (t.ms) return t.arrayed ? "texture2d_ms_array<" + T + ">" : "texture2d_ms<" + T + ">";
        switch (t.dim) {
            case Dim::D1:
            case Dim::D2:
            case Dim::Rect: return (t.arrayed ? "texture2d_array<" : "texture2d<") + T + acc + ">";
            case Dim::D3: return "texture3d<" + T + acc + ">";
            case Dim::Cube:
                if (image) return "texture2d_array<" + T + acc + ">";
                return (t.arrayed ? "texturecube_array<" : "texturecube<") + T + ">";
            case Dim::Buffer: return "texture_buffer<" + T + (image ? acc : ", access::read") + ">";
            default: fail("bad texture type");
        }
    }
    std::string mt(const Type& t) {
        if (!t.dims.empty()) {
            if (t.dims[0] <= 0) fail("unsized array type '" + t.str() + "' cannot be used here");
            return "mgl_array<" + mt(t.elem()) + ", " + std::to_string(t.dims[0]) + ">";
        }
        switch (t.base) {
            case BT::Struct: return structName(t.sdef);
            case BT::Sampler:
            case BT::Image: return P->handleTable >= 0 ? "ulong" : texType(t, 0);
            case BT::AtomicUint: return "device atomic_uint*";
            case BT::Void: return "void";
            default: break;
        }
        if (t.cols) {
            if (t.base == BT::Double) return "mgl_dmat<" + std::to_string(t.cols) + ", " + std::to_string(t.vec) + ">";
            return "float" + std::to_string(t.cols) + "x" + std::to_string(t.vec);
        }
        return vecName(t.base, t.vec);
    }

    // ---- literals ----------------------------------------------------------------
    std::string scalarLit(BT b, const Scalar& s) {
        char buf[64];
        switch (b) {
            case BT::Double: {
                uint64_t bits;
                std::memcpy(&bits, &s.f, 8);
                std::snprintf(buf, sizeof buf, "0x%016llXul", (unsigned long long)bits);
                return buf;
            }
            case BT::Float: {
                double v = s.f;
                if (std::isnan(v)) return "NAN";
                if (std::isinf(v)) return v > 0 ? "INFINITY" : "(-INFINITY)";
                std::snprintf(buf, sizeof buf, "%.9g", (double)(float)v);
                std::string r = buf;
                if (r.find_first_of(".e") == std::string::npos) r += ".0";
                r += "f";
                if (v < 0 || (v == 0 && std::signbit(v))) r = "(" + r + ")";
                return r;
            }
            case BT::Int: {
                int32_t v = (int32_t)s.i;
                if (v == INT32_MIN) return "(-2147483647 - 1)";
                return v < 0 ? "(" + std::to_string(v) + ")" : std::to_string(v);
            }
            case BT::UInt: return std::to_string((uint32_t)s.u) + "u";
            case BT::Int64: {
                if (s.i == INT64_MIN) return "(-9223372036854775807l - 1l)";
                return s.i < 0 ? "(" + std::to_string(s.i) + "l)" : std::to_string(s.i) + "l";
            }
            case BT::UInt64: return std::to_string(s.u) + "ul";
            case BT::Bool: return s.b ? "true" : "false";
            default: return "0";
        }
    }
    std::string lit(const Type& t, const ConstVal& cv, size_t& i) {
        if (!t.dims.empty()) {
            std::string r = mt(t) + "{{";
            for (int k = 0; k < t.dims[0]; k++) r += (k ? ", " : "") + lit(t.elem(), cv, i);
            return r + "}}";
        }
        if (t.base == BT::Struct) {
            std::string r = mt(t) + "{";
            for (size_t k = 0; k < t.sdef->members.size(); k++) r += (k ? ", " : "") + lit(t.sdef->members[k].type, cv, i);
            return r + "}";
        }
        if (t.cols) {
            bool d = t.base == BT::Double;
            std::string r = mt(t) + (d ? "{{" : "(");
            for (int c = 0; c < t.cols; c++) {
                r += (c ? ", " : "") + vecName(t.base, t.vec) + "(";
                for (int k = 0; k < t.vec; k++) r += (k ? ", " : "") + scalarLit(t.base, cv.c[i++]);
                r += ")";
            }
            return r + (d ? "}}" : ")");
        }
        if (t.vec > 1) {
            std::string r = mt(t) + "(";
            for (int k = 0; k < t.vec; k++) r += (k ? ", " : "") + scalarLit(t.base, cv.c[i++]);
            return r + ")";
        }
        return scalarLit(t.base, cv.c[i++]);
    }

    // Constant arrays live once in the program's constant memory: a literal at each use costs Metal compile time and is
    // copied to the stack to be indexed.
    // A single shader object has a complete write set (including out/inout
    // arguments). Keep immutable lookup tables in Metal constant storage
    // instead of copying a dynamically indexed array into every invocation.
    bool constantTable(const Variable* v) const {
        return v->global && v->q.storage == Storage::Temp && v->type.isArray() && !v->written &&
               v->init && v->init->cv && sc_->shaders.size() == 1;
    }
    std::map<const ConstVal*, std::string> constArrays_;
    std::map<std::string, std::string> constArrayByText_;
    std::string constArrayDecls_;
    std::string constArray(const Type& t, const ConstVal& cv) {
        auto it = constArrays_.find(&cv);
        if (it != constArrays_.end()) return it->second;
        size_t i = 0;
        std::string text = lit(t, cv, i);
        std::string& name = constArrayByText_[text];
        if (name.empty()) {
            name = "mgl_ca" + std::to_string(constArrayByText_.size());
            constArrayDecls_ += "constant " + mt(t) + " " + name + " = " + text + ";\n";
        }
        return constArrays_[&cv] = name;
    }

    // Base-type conversion of a same-shaped value (scalar, vector or matrix). Doubles go through the fp64 library.
    std::string conv(const std::string& s, const Type& from, const Type& to) {
        if (from.base == to.base) return s;
        if (to.base == BT::Double) {
            if (to.cols) return "mgl_dmat_from_float(" + (from.base == BT::Float ? s : mt(from.withBase(BT::Float)) + "(" + s + ")") + ")";
            switch (from.base) {
                case BT::Float: return "mgl_f64_from_float(" + s + ")";
                case BT::Int: return "mgl_f64_from_int(" + s + ")";
                case BT::UInt: return "mgl_f64_from_uint(" + s + ")";
                case BT::Int64: return "mgl_f64_from_i64(" + s + ")";
                case BT::UInt64: return "mgl_f64_from_u64(" + s + ")";
                case BT::Bool: return "mgl_f64_from_bool(" + s + ")";
                default: fail("bad conversion to double");
            }
        }
        if (from.base == BT::Double) {
            if (from.cols) return conv("mgl_dmat_to_float(" + s + ")", from.withBase(BT::Float), to);
            switch (to.base) {
                case BT::Float: return "mgl_f64_to_float(" + s + ")";
                case BT::Int: return "mgl_f64_to_int(" + s + ")";
                case BT::UInt: return "mgl_f64_to_uint(" + s + ")";
                case BT::Int64: return "mgl_f64_to_i64(" + s + ")";
                case BT::UInt64: return "mgl_f64_to_u64(" + s + ")";
                case BT::Bool: return "mgl_f64_to_bool(" + s + ")";
                default: fail("bad conversion from double");
            }
        }
        if ((from.base == BT::Int64 || from.base == BT::UInt64) && (to.base == BT::Int || to.base == BT::UInt))  // keep the low 32 bits
            return mt(to) + "(" + mt(to.withBase(BT::UInt)) + "(" + mt(from.withBase(BT::UInt64)) + "(" + s + ") & 0xFFFFFFFFul))";
        return mt(to) + "(" + s + ")";
    }
    std::string f64one(const Type& t) {
        std::string one = "0x3FF0000000000000ul";
        return t.isVector() ? vecName(BT::Double, t.vec) + "(" + one + ")" : one;
    }
    std::string binaryF64(Op op, std::string a, const Type& ta, std::string b, const Type& tb);
    std::string builtinF64(const Expr* e);

    // ---- temporaries -------------------------------------------------------------
    std::string newTemp(const Type& t) {
        std::string n = "_t" + std::to_string(tempN_++);
        temps_.push_back(mt(t) + " " + n + " = {};");  // zeroed: see SK::Decl
        return n;
    }
    std::string newTempS(const std::string& type) {
        std::string n = "_t" + std::to_string(tempN_++);
        temps_.push_back(type + " " + n + " = {};");
        return n;
    }
    std::string bind(const std::string& expr, const std::string& type, std::string& pre) {
        if (isSimpleIdent(expr)) return expr;
        std::string t = newTempS(type);
        pre += t + " = " + expr + ", ";
        return t;
    }

    // ---- variables -----------------------------------------------------------------
    // Variables living in threadgroup memory (shared, and the patch-wide interface
    // variables of tessellation stages) are reached through G::S.
    bool inThreadgroup(const Variable* v) const {
        if (!v->global) return false;
        if (v->q.storage == Storage::Shared) return true;
        bool perThread = v->builtin == BuiltinVar::InvocationID || v->builtin == BuiltinVar::PrimitiveID ||
                         v->builtin == BuiltinVar::PatchVerticesIn || v->builtin == BuiltinVar::TessCoord ||
                         v->builtin == BuiltinVar::CompatUniform || v->builtin == BuiltinVar::DepthRange ||
                         v->builtin == BuiltinVar::NumSamples || isSubgroupVar(v->builtin);
        if (perThread) return false;
        if (stage_ == Stage::TessControl) return v->q.storage == Storage::In || v->q.storage == Storage::Out;
        if (stage_ == Stage::TessEval) return v->q.storage == Storage::In;
        if (stage_ == Stage::Mesh) return v->q.storage == Storage::Out;  // outputs are shared by the workgroup
        return false;
    }
    // gl_MeshVerticesEXT / gl_MeshPrimitivesEXT: stored as one threadgroup array per used member
    static bool isMeshBlock(const Variable* v) {
        return v->builtin == BuiltinVar::MeshVertices || v->builtin == BuiltinVar::MeshPrimitives;
    }
    static std::string meshMemberArray(const Variable* v, int member) {
        return "S->bi_" + v->name + "_" + v->block->members[member].name;
    }
    bool rootInThreadgroup(const Expr* e) const {
        while (e->kind == EK::Index || e->kind == EK::Field || e->kind == EK::Swizzle) e = e->args[0];
        return e->kind == EK::Var && inThreadgroup(e->var);
    }
    std::string varName(const Variable* v) {
        if (v->builtin != BuiltinVar::None) return (inThreadgroup(v) ? "S->bi_" : "bi_") + v->name;
        if (v->global) {
            if (v->q.storage == Storage::TaskPayload) return "PL->g_" + v->name;
            if (inThreadgroup(v)) return "S->g_" + v->name;
            return "g_" + v->name;
        }
        if (v->name.empty()) return "_p" + std::to_string(v->id);
        return v->name + "_" + std::to_string(v->id);
    }
    bool isDefaultUniform(const Variable* v) {
        return v->global && v->q.storage == Storage::Uniform && !v->block &&
               (!v->type.containsOpaque() || v->type.stripArrays().base == BT::Struct) && v->type.base != BT::Subroutine &&
               v->builtin != BuiltinVar::DepthRange && v->builtin != BuiltinVar::NumSamples;
    }
    const BlockBinding* blockOf(const Variable* v) {
        if (!v->block || !(v->q.storage == Storage::Uniform || v->q.storage == Storage::Buffer)) return nullptr;
        auto it = P->blocks.find(std::string(v->q.storage == Storage::Buffer ? "B:" : "U:") + v->block->name);
        if (it == P->blocks.end()) fail("internal: block '" + v->block->name + "' has no binding");
        return &it->second;
    }

    // ---- buffer access paths -----------------------------------------------------------
    bool bufAccess(const Expr* e, Acc& a);
    std::string loadAcc(const Acc& a);
    std::string storeAcc(const Acc& a, const std::string& v);
    std::string loaderFor(const Type& t, const TL& L);
    std::string storerFor(const Type& t, const TL& L);
    std::string layoutSig(const TL& L);

    // ---- expressions ---------------------------------------------------------------------
    std::string ex(const Expr* e);
    std::string binary(Op op, const std::string& a, const Type& ta, const std::string& b, const Type& tb, const Type& rt);
    std::string assign(const Expr* e);
    std::string incdec(const Expr* e);
    std::string storeTo(const Expr* l, const std::string& v);
    std::string ctor(const Expr* e);
    std::string callUser(const Expr* e);
    std::string callBuiltin(const Expr* e);
    std::string subgroupFn(const Expr* e);
    bool sgLane_ = false;
    std::string textureFn(const Expr* e, const std::string& name);
    std::string imageFn(const Expr* e, const std::string& name);
    std::string sparseFn(const Expr* e, const std::string& name);
    // ARB_sparse_texture2: while sparseRes_ is set (a bool temp), texture reads use the sparse_*
    // variants and AND their residency into it.
    std::string sparseRes_;
    std::string texCall(const std::string& tex, const char* method, const std::string& args) {
        if (sparseRes_.empty()) return tex + "." + method + "(" + args + ")";
        return "mgl_sparse_val(" + tex + ".sparse_" + method + "(" + args + "), " + sparseRes_ + ")";
    }
    std::string atomicPtr(const Expr* e, std::string& pre);
    bool addressable(const Expr* e);
    bool isBufferRooted(const Expr* e);
    std::pair<std::string, std::string> texRef(const Expr* e, bool atomicFloat = false,
                                              std::string* handleArgs = nullptr, std::string* pre = nullptr);
    std::string opaqueIndex(const Expr* e, const Expr*& base);
    bool bufAccessOnce(const Expr* l, Acc& a, std::string& pre);
    bool sharedSwizzle(const Expr* l);
    static const Expr* unswizzle(const Expr* b, std::string& idx);
    std::unordered_map<const Expr*, std::string> hoisted_;  // index expressions held in a temporary, see hoistIndices()
    struct Hoisted {
        Emitter* em;
        std::vector<const Expr*> exprs;
        Hoisted(Emitter* e, std::vector<const Expr*> x) : em(e), exprs(std::move(x)) {}
        Hoisted(Hoisted&&) = default;
        ~Hoisted() { for (auto* e : exprs) em->hoisted_.erase(e); }
    };
    Hoisted hoistIndices(const Expr* l, std::string& pre, bool all = false);
    int texSlot_ = -1;     // argument slot of the opaque uniform resolved by the last texRef(), -1 if unknown
    // Samples of the emulated (2D array) multisample storage behind the last texRef(), 0 if none.
    int msArraySamples() const {
        if (texSlot_ < 0 || texSlot_ >= 64 || !((K.msArraySlots >> texSlot_) & 1)) return 0;
        return ((K.msArray4 >> texSlot_) & 1) ? 4 : 2;
    }
    std::string texBias_;  // LOD bias (float) of the sampler resolved by the last texRef(), "" for images
    std::string texBorder_;  // emulated integer border (GPU address) of the last texRef(), "" if none
    std::string texSamples_;  // uint2 sample count of the multisample image of the last texRef(), "" if none
    std::string withOuts(const std::string& callee, const Expr* e, const std::vector<uint8_t>& outs, const std::vector<Type>& ptypes,
                         const Type& ret, const std::function<std::string(size_t, const Expr*)>& argFn, const std::string& firstArg = "");
    std::string subroutineDispatchers();

    // ---- statements ------------------------------------------------------------------
    void stmt(const Stmt* s, std::string& o, int ind);
    void block(const Stmt* s, std::string& o, int ind);
    void loopBody(const Stmt* s, std::string& o, int ind);
    std::string fnSignature(const Function* f);
    std::string emitFunction(const Function* f);

    // ---- stage -------------------------------------------------------------------------
    struct StageInfo {
        std::set<const Variable*> builtins;
        std::map<BuiltinVar, const Variable*> bi;
        std::map<const Variable*, std::set<int>> usedMembers;  // members of gl_in/gl_out referenced by the stage
        std::string mainName;
        bool hasShared = false;
        bool hasPayload = false;  // task/mesh: taskPayloadSharedEXT variable (G::PL)
        bool prepared = false;
        bool sgLane = false;  // G::mgl_sgl (subgroup lane) is used
    };
    StageInfo si_[(int)Stage::Count];
    std::string entries_;  // entry point functions, appended after all namespaces
    struct Field {
        std::string name;            // varying leaf name (also the [[user()]] attribute)
        Type type;
        const Variable* var;         // null: suffix is the complete accessor
        std::string suffix;          // accessor suffix, "$J" = per-vertex array element
        std::string key;
    };
    void useStage(Stage s) {
        stage_ = s;
        P = SP[(int)s] ? SP[(int)s] : P0;
        sc_ = &P->stages[(int)s];
    }
    void prepareStage(Stage s);
    void emitBody(Stage s, std::string& o, const std::string& preG = "", const std::string& extraMembers = "",
                  const std::string& extraMethods = "");
    static std::string builtinKey(BuiltinVar b);
    void fieldsOfVar(const Variable* v, Stage st, bool arrayed, std::vector<Field>& out);
    std::vector<Field> producerFields(Stage st);
    std::vector<Field> arrayedFields(Stage st, Storage storage);
    std::vector<Field> patchFields(Stage st, Storage storage);
    std::string acc(const Field& f, const std::string& prefix, const std::string& j = "");
    // record slot of a varying leaf (int64 travels as its ulong bits)
    static std::string pk(const Field& f, const std::string& a) {
        return "mgl_pk(" + (f.type.base == BT::Int64 ? "as_type<ulong>(" + a + ")" : a) + ")";
    }
    std::string vsInputs(bool stageIn, std::string& inStruct, bool& anyIn, const std::string& g);
    std::string runVS(const std::string& gv, const std::string& vid, const std::string& inst);
    struct RasterOut {
        std::string vertexStruct, primStruct, vertexCopy, primCopy;
        std::set<std::string> names;
        bool hasPrim = false;
        std::vector<Field> spill;  // mesh: varyings past Metal's output budget, passed through MGLDrawInfo::spillBuffer
    };
    // Varying spill: a spilled vertex gets a record slot (written here; `slot` names the uint receiving it),
    // primitives carry the slots of their vertices in `mgl_spill`.
    std::string spillVertexCode(const RasterOut& ro, const std::string& g, const std::string& D, const std::string& slot);
    std::string spillPrimCode(const RasterOut& ro, int ipp, const std::function<std::string(int)>& slotOf);
    std::map<std::string, size_t> spillIdx_;  // fragment input leaf name -> spilled leaf index
    void noteSpill(const RasterOut& ro, int ipp) {
        spillIdx_.clear();
        for (size_t i = 0; i < ro.spill.size(); i++) spillIdx_[ro.spill[i].name] = i;
        spillIpp_ = ipp;
    }
    int spillIpp_ = 0;
    // meshV/meshP/ipp: mesh output dimensions (mesh producers), used for Metal's mesh size budget.
    RasterOut rasterOutput(Stage producer, const std::string& g, bool mesh, bool points, int meshV = 0, int meshP = 0, int ipp = 3);
    void emitClassicVS(std::string& o);
    void emitFS(std::string& o, bool meshInput);
    // Mesh render pipelines need a fragment function; programs without a fragment shader
    // (GL leaves color undefined, depth/stencil still update) get an empty one.
    void emitNullFS() {
        entries_ += "fragment void mgl_fs() {}\n\n";
        out_.entryPoints.push_back({"mgl_fs", Stage::Fragment, EntryPoint::Fragment});
    }
    void emitCS(std::string& o);
    void emitGeometry(std::string& o, bool fromTes);
    std::string gsUnpack(const std::vector<Field>& src, const std::string& rec, const std::string& gp);
    struct TessState {
        bool hasTCS = false;
        int OUTV = 0;
        size_t VB = 16, PB = 32;
        std::map<std::string, size_t> vslot, pslot;
        std::string cps, setup;
        // VS + TCS run in the TES pipeline's object stage and pass the patch through the payload
        // (no compute pass): payload records rec[cpsMax * VB/16 + PB/16], patch record after the control points.
        bool inObject = false;
        int cpsMax = 0, threads = 0;
        std::string objBody;  // object function body (VS + TCS for patch mgl_patch of sub-draw mgl_sd)
        // Patches per object threadgroup (Reflection::tessBatchable, inObject with a TCS): thread t runs invocation
        // t % OUTV of the group's patch mgl_lp = t / OUTV; each patch has its own records (NREC uint4 at
        // rec + mgl_lp * NREC) and TCS shared state. 1 = one patch per threadgroup.
        int NB = 1;
        size_t NREC = 0;
        // Units split into pieces of <= kTessPiece primitives (mgl_tess_piece_*), packed into mesh threadgroups of
        // kTessPiece + 2 vertices: with VS + TCS in the object stage (emitTessEvalMeshBatched).
        bool pieces = false;
        // Several patches per threadgroup of VS + TCS (NB > 1 or pieces): threads take patch mgl_lp = mgl_tid0 / OUTV.
        bool batched = false;
    } ts_;
    // mgl_TPayload: units per patch (mgl_tess_setup: at most 4 x 32 ring strips + the centre) and the bytes
    // before the control point records (gp..cps, mgl_tess, groups, gstart[], rounded up)
    static constexpr int kTessMaxUnits = 130;
    static constexpr size_t kTessPayloadHeader = 384;
    // Pieces (MGL_TESS_PIECE primitives) per patch at most: quads at level 64 (32 rings x 4 strips of 2 .. 4 pieces).
    // kTessMaxBatch: patches per object threadgroup at most; 3 measured fastest with displacebench (larger batches have
    // larger payloads and fewer object threadgroups in flight).
    static constexpr int kTessPiece = 32, kTessMaxPieces = 330, kTessMaxBatch = 3;
    // Batched payload (ts_.NB patches): inst, groups, patch[], mgl_tess T[], gdesc[], rounded up to 16.
    static size_t tessBatchHeader(int nb) { return (8 + nb * 4 + nb * 80 + (nb * kTessMaxPieces + 1) * 2 + 15) / 16 * 16 + 16; }
    // Address space of G::S (shared per-patch state of the TCS / TES): thread in fused variants.
    std::string sharedSpace_ = "threadgroup";
    // Per-vertex input arrays of the TCS / TES declared with the patch's vertex count instead of
    // gl_MaxPatchVertices (VariantKey::patchVertices): elements per variable; indices into them are clamped.
    std::map<const Variable*, int> resizedIn_;
    int arrayedInputSize(Stage s) const {
        int pv = K.patchVertices ? K.patchVertices : K.tessFused;
        if (pv <= 0) return 0;
        if (s == Stage::TessControl) return pv;
        if (s == Stage::TessEval) return SC(Stage::TessControl).main ? RF(Stage::TessControl).tcsOutputVertices : pv;
        return 0;
    }
    // rasterOutput of a classic vertex function passes only the varyings the fragment shader reads (as for mesh outputs)
    bool filterOutputs_ = false;
    // gl_BaseVertex / gl_DrawID of the vertex shader run by runVS (tessellation: from the sub-draw)
    std::string vsBaseVertex_ = "D.baseVertex", vsDrawID_ = "sys.drawID";
    // VS + TCS for one patch (tessellation pass 1), recordsTo: "device" (MGLDrawInfo::tcsVertexOut /
    // tcsPatchOut) or "object_data" (the object stage's payload).
    std::string tessControlBody(const std::vector<Field>& vf, const std::vector<Field>& recV, const std::vector<Field>& recP,
                                const std::string& recordsTo);
    std::string tessMetalFactors();
    void emitTessFused(std::string& o);
    std::vector<Field> tesRec_;  // TES output record layout (tessellation feeding GS / xfb)
    int tesRB_ = 16, tesIpp_ = 3;
    void emitTessControlPass(std::string& o);
    std::string tesDeviceRecord(const std::string& gp, const std::string& cps);
    std::string tesControlPointLoads(const std::string& j);
    void emitTessEvalMeshBatched(std::string& o, RasterOut& ro, const std::string& perVertexDecl, const std::string& perVertexSave, int MAXV,
                                 int MAXP, int NT);
    std::string tesLoadControlPoints(const std::string& rec, const std::string& cps, int NT);
    std::string tesLoadPatch(const std::string& space = "device");
    std::string tesRun(const std::string& coord, const std::string& patch, const std::string& cps);
    void emitTessEvalMesh(std::string& o);
    void emitTessEvalMetal(std::string& o);
    void emitVertexMesh(std::string& o);
    void emitMesh(std::string& o);
    std::string workgroupBuiltins(Stage st, const int* localSize, std::string& params);
    std::set<std::string> fragmentInputNames();
    bool fsReadsPrimitiveId() const {
        const StageCode& f = SC(Stage::Fragment);
        return f.main && f.usedNames.count("gl_PrimitiveID");
    }
    void emitTessEvalRecords(std::string& o);
    void emitTesXfb(std::string& o);
    void emitXfb(std::string& o);
    void emitGeometryXfb(std::string& o, bool fromTes);
    std::string xfbVertexStores();
    void captureWords(Stage st, const std::string& g, std::vector<std::tuple<int, uint32_t, std::string>>& out);

    void collectStructs(std::vector<const StructDef*>& order);
    void emitArgs(std::string& o);
    void flatten(const Type& t, const std::string& acc, std::vector<std::pair<Type, std::string>>& leaves);
    // double (and 64-bit integer) vectors travel as one flat uint2 varying per component
    static void splitDoubleLeaves(std::vector<std::pair<Type, std::string>>& leaves) {
        std::vector<std::pair<Type, std::string>> out;
        for (auto& [t, acc] : leaves) {
            if (t.is64() && t.isVector())
                for (int c = 0; c < t.vec; c++) out.push_back({Type::scalar(t.base), acc + "." + kSwz[c]});
            else
                out.push_back({t, acc});
        }
        leaves.swap(out);
    }
    std::string interpAttr(const Qualifiers& q, const Type& leaf);
};

// ===========================================================================
// Buffer access
// ===========================================================================
bool Emitter::bufAccess(const Expr* e, Acc& a) {
    switch (e->kind) {
        case EK::Var: {
            const Variable* v = e->var;
            if (isDefaultUniform(v)) {
                auto it = P->defaultOffsets.find(v->name);
                if (it == P->defaultOffsets.end()) fail("internal: uniform '" + v->name + "' has no offset");
                a.ptr = "A->s" + std::to_string(P->defaultSlot);
                a.off = std::to_string(it->second) + "u";
                a.type = v->type;
                a.layout = computeLayout(v->type, Packing::Std430, v->q.layout.matrix == 2);
                a.device = false;
                return true;
            }
            const BlockBinding* bb = blockOf(v);
            if (!bb) return false;
            a.bb = bb;
            a.device = bb->storage;
            if (v->type.isArray()) {
                a.blockArray = true;
                a.type = v->type;
                return true;
            }
            a.ptr = "A->s" + std::to_string(bb->slot);
            a.off = "0u";
            a.type = v->type;
            a.layout = bb->layout;
            if (bb->storage) a.sizeExpr = "A->s" + std::to_string(bb->sizeSlot);
            return true;
        }
        case EK::Field: {
            if (!bufAccess(e->args[0], a)) return false;
            if (a.blockArray) fail("internal: field of unindexed block array");
            int f = e->field;
            a.off = "(" + a.off + " + " + std::to_string(a.layout->offsets[f]) + "u)";
            a.layout = a.layout->members[f];
            a.type = e->type;
            return true;
        }
        case EK::Index: {
            std::string idx;
            const Expr* ie = e->args[1];
            if (ie->cv) idx = std::to_string((uint32_t)ie->cv->c[0].u) + "u";
            else idx = "uint(" + ex(ie) + ")";
            if (!bufAccess(unswizzle(e->args[0], idx), a)) return false;
            if (a.blockArray) {
                a.blockIdx = a.blockIdx.empty() ? idx : "(" + a.blockIdx + " * " + std::to_string(a.type.dims[0]) + "u + " + idx + ")";
                a.type = e->type;
                if (e->type.isArray()) return true;
                a.blockArray = false;
                std::string sub = "[" + a.blockIdx + "]";
                a.ptr = "A->s" + std::to_string(a.bb->slot) + sub;
                a.off = "0u";
                a.layout = a.bb->layout;
                if (a.bb->storage) a.sizeExpr = "A->s" + std::to_string(a.bb->sizeSlot) + sub;
                return true;
            }
            const Type& bt = a.type;
            if (bt.isArray()) {
                a.off = "(" + a.off + " + " + idx + " * " + std::to_string(a.layout->arrayStride) + "u)";
                a.layout = a.layout->elem;
            } else if (bt.isMatrix()) {
                uint32_t N = scalarSize(bt.base);
                if (!a.layout->rowMajor) {
                    a.off = "(" + a.off + " + " + idx + " * " + std::to_string(a.layout->matrixStride) + "u)";
                    auto vl = std::make_shared<TypeLayout>();
                    vl->size = N * bt.vec;
                    a.layout = vl;
                } else {
                    a.off = "(" + a.off + " + " + idx + " * " + std::to_string(N) + "u)";
                    a.compStride = a.layout->matrixStride;
                    auto vl = std::make_shared<TypeLayout>();
                    a.layout = vl;
                }
            } else if (bt.isVector()) {
                uint32_t step = a.compStride ? a.compStride : scalarSize(bt.base);
                a.off = "(" + a.off + " + " + idx + " * " + std::to_string(step) + "u)";
                a.compStride = 0;
                a.layout = std::make_shared<TypeLayout>();
            } else {
                return false;
            }
            a.type = e->type;
            return true;
        }
        default:
            return false;
    }
}

// The vector behind the swizzles of v.zyx[i], with `idx` turned into an index of that vector.
const Expr* Emitter::unswizzle(const Expr* b, std::string& idx) {
    while (b->kind == EK::Swizzle && b->nswz > 1 && b->args[0]->type.isVector()) {
        std::string m = "uint" + std::to_string(b->nswz) + "(";
        for (int i = 0; i < b->nswz; i++) m += (i ? ", " : "") + std::to_string(b->swz[i]) + "u";
        idx = m + ")[" + idx + "]";
        b = b->args[0];
    }
    return b;
}

std::string Emitter::layoutSig(const TL& L) {
    std::string s = std::to_string(L->size) + "/" + std::to_string(L->arrayStride) + "/" + std::to_string(L->matrixStride) +
                    (L->rowMajor ? "r" : "c");
    if (L->elem) s += "[" + layoutSig(L->elem) + "]";
    if (!L->members.empty()) {
        s += "{";
        for (size_t i = 0; i < L->members.size(); i++) s += std::to_string(L->offsets[i]) + ":" + layoutSig(L->members[i]) + ",";
        s += "}";
    }
    return s;
}

std::string Emitter::loaderFor(const Type& t, const TL& L) {
    if (t.dims.empty() && (t.isNumeric() || t.isHandle()) && !t.cols) return "mgl_ld_" + mt(t);
    std::string key = "ld:" + t.str() + ":" + (t.sdef ? std::to_string(t.sdef->id) : "") + ":" + layoutSig(L);
    auto it = helperByKey_.find(key);
    if (it != helperByKey_.end()) return it->second;
    std::string name = "mgl_ld" + std::to_string(helperN_++);
    std::string T = mt(t);
    std::string body;
    if (!t.dims.empty()) {
        std::string el = loaderFor(t.elem(), L->elem);
        body = "    " + T + " r;\n    for (int i = 0; i < " + std::to_string(t.dims[0]) + "; i++) r[i] = " + el + "(p, o + uint(i) * " +
               std::to_string(L->arrayStride) + "u);\n    return r;\n";
    } else if (t.base == BT::Struct) {
        body = "    " + T + " r;\n";
        for (size_t i = 0; i < t.sdef->members.size(); i++) {
            const Member& m = t.sdef->members[i];
            if (m.type.isArray() && m.type.dims[0] == 0) continue;
            if (m.type.containsOpaque() && P->handleTable < 0) fail("structures containing opaque types cannot be used as values");
            body += "    r.m_" + m.name + " = " + loaderFor(m.type, L->members[i]) + "(p, o + " + std::to_string(L->offsets[i]) + "u);\n";
        }
        body += "    return r;\n";
    } else if (t.cols) {
        uint32_t N = scalarSize(t.base);
        std::string col = vecName(t.base, t.vec);
        body = "    " + T + " r;\n";
        for (int c = 0; c < t.cols; c++) {
            body += "    r[" + std::to_string(c) + "] = ";
            if (!L->rowMajor) body += "mgl_ld_" + col + "(p, o + " + std::to_string(c * L->matrixStride) + "u)";
            else {
                body += col + "(";
                for (int r = 0; r < t.vec; r++)
                    body += (r ? ", " : "") + std::string("mgl_ld_") + scalarName(t.base) + "(p, o + " + std::to_string(r * L->matrixStride + c * N) + "u)";
                body += ")";
            }
            body += ";\n";
        }
        body += "    return r;\n";
    } else {
        fail("cannot load type '" + t.str() + "' from a buffer");
    }
    helpers_ += "template <typename P> inline " + T + " " + name + "(P p, uint o) {\n" + body + "}\n";
    helperByKey_[key] = name;
    return name;
}

std::string Emitter::storerFor(const Type& t, const TL& L) {
    if (t.dims.empty() && (t.isNumeric() || t.isHandle()) && !t.cols) return "mgl_st_" + mt(t);
    std::string key = "st:" + t.str() + ":" + (t.sdef ? std::to_string(t.sdef->id) : "") + ":" + layoutSig(L);
    auto it = helperByKey_.find(key);
    if (it != helperByKey_.end()) return it->second;
    std::string name = "mgl_st" + std::to_string(helperN_++);
    std::string T = mt(t);
    std::string body;
    if (!t.dims.empty()) {
        std::string el = storerFor(t.elem(), L->elem);
        body = "    for (int i = 0; i < " + std::to_string(t.dims[0]) + "; i++) " + el + "(p, o + uint(i) * " +
               std::to_string(L->arrayStride) + "u, v[i]);\n";
    } else if (t.base == BT::Struct) {
        for (size_t i = 0; i < t.sdef->members.size(); i++) {
            const Member& m = t.sdef->members[i];
            if (m.type.isArray() && m.type.dims[0] == 0) continue;
            body += "    " + storerFor(m.type, L->members[i]) + "(p, o + " + std::to_string(L->offsets[i]) + "u, v.m_" + m.name + ");\n";
        }
    } else if (t.cols) {
        uint32_t N = scalarSize(t.base);
        std::string col = vecName(t.base, t.vec);
        for (int c = 0; c < t.cols; c++) {
            if (!L->rowMajor) body += "    mgl_st_" + col + "(p, o + " + std::to_string(c * L->matrixStride) + "u, v[" + std::to_string(c) + "]);\n";
            else
                for (int r = 0; r < t.vec; r++)
                    body += "    mgl_st_" + scalarName(t.base) + "(p, o + " + std::to_string(r * L->matrixStride + c * N) + "u, v[" +
                            std::to_string(c) + "][" + std::to_string(r) + "]);\n";
        }
    } else {
        fail("cannot store type '" + t.str() + "' to a buffer");
    }
    helpers_ += "inline void " + name + "(device uchar* p, uint o, " + T + " v) {\n" + body + "}\n";
    helperByKey_[key] = name;
    return name;
}

std::string Emitter::loadAcc(const Acc& a) {
    if (a.blockArray) fail("cannot use an array of blocks as a value");
    if (a.compStride) {
        return "mgl_ldcs_" + mt(a.type) + "(" + a.ptr + ", " + a.off + ", " + std::to_string(a.compStride) + "u)";
    }
    return loaderFor(a.type, a.layout) + "(" + a.ptr + ", " + a.off + ")";
}

std::string Emitter::storeAcc(const Acc& a, const std::string& v) {
    if (!a.device) fail("cannot write to a uniform");
    if (a.compStride) {
        return fsrStore("mgl_stcs_" + mt(a.type) + "(" + a.ptr + ", " + a.off + ", " + std::to_string(a.compStride) + "u, " + v + ")");
    }
    return fsrStore(storerFor(a.type, a.layout) + "(" + a.ptr + ", " + a.off + ", " + v + ")");
}

bool Emitter::isBufferRooted(const Expr* e) {
    while (e->kind == EK::Index || e->kind == EK::Field || e->kind == EK::Swizzle) e = e->args[0];
    if (e->kind != EK::Var) return false;
    return isDefaultUniform(e->var) || blockOf(e->var) != nullptr;
}

bool Emitter::addressable(const Expr* e) {
    switch (e->kind) {
        case EK::Var: {
            const Variable* v = e->var;
            if (inThreadgroup(v) || v->q.storage == Storage::Uniform || v->q.storage == Storage::Buffer) return false;
            return true;
        }
        case EK::Index:
            if (e->args[0]->type.isVector()) return false;
            return addressable(e->args[0]);
        case EK::Field:
            return addressable(e->args[0]);
        default:
            return false;
    }
}

// ===========================================================================
// Expressions
// ===========================================================================
std::string Emitter::binaryF64(Op op, std::string a, const Type& ta, std::string b, const Type& tb) {
    bool ma = ta.isMatrix(), mb = tb.isMatrix();
    if ((op == Op::Eq || op == Op::Ne) && (ta.isArray() || tb.isArray())) {  // arrays of doubles compare element-wise
        needEq_ = true;
        return op == Op::Eq ? "mgl_eq(" + a + ", " + b + ")" : "(!mgl_eq(" + a + ", " + b + "))";
    }
    if (ma || mb) {
        switch (op) {
            case Op::Add: return (ma && mb ? "mgl_dmat_add(" : "mgl_dmat_adds(") + a + ", " + b + ")";
            case Op::Sub: return (ma && mb ? "mgl_dmat_sub(" : "mgl_dmat_subs(") + a + ", " + b + ")";
            case Op::Div: return (ma && mb ? "mgl_dmat_div(" : "mgl_dmat_divs(") + a + ", " + b + ")";
            case Op::Mul:
                if (ma && mb) return "mgl_dmat_mm(" + a + ", " + b + ")";
                if (ma && tb.isVector()) return "mgl_dmat_mv(" + a + ", " + b + ")";
                if (mb && ta.isVector()) return "mgl_dmat_vm(" + a + ", " + b + ")";
                return "mgl_dmat_muls(" + a + ", " + b + ")";
            case Op::Eq: needEq_ = true; return "mgl_eq(" + a + ", " + b + ")";
            case Op::Ne: needEq_ = true; return "(!mgl_eq(" + a + ", " + b + "))";
            default: fail("invalid double matrix operation");
        }
    }
    if (ta.isScalar() && tb.isVector()) a = vecName(BT::Double, tb.vec) + "(" + a + ")";
    if (tb.isScalar() && ta.isVector()) b = vecName(BT::Double, ta.vec) + "(" + b + ")";
    bool vec = ta.isVector() || tb.isVector();
    switch (op) {
        case Op::Add: return "mgl_f64_add(" + a + ", " + b + ")";
        case Op::Sub: return "mgl_f64_sub(" + a + ", " + b + ")";
        case Op::Mul: return "mgl_f64_mul(" + a + ", " + b + ")";
        case Op::Div: return "mgl_f64_div(" + a + ", " + b + ")";
        case Op::Lt: return "mgl_f64_lt(" + a + ", " + b + ")";
        case Op::Gt: return "mgl_f64_gt(" + a + ", " + b + ")";
        case Op::Le: return "mgl_f64_le(" + a + ", " + b + ")";
        case Op::Ge: return "mgl_f64_ge(" + a + ", " + b + ")";
        case Op::Eq: return vec ? "all(mgl_f64_eq(" + a + ", " + b + "))" : "mgl_f64_eq(" + a + ", " + b + ")";
        case Op::Ne: return vec ? "(!all(mgl_f64_eq(" + a + ", " + b + ")))" : "mgl_f64_ne(" + a + ", " + b + ")";
        default: fail("invalid operation on doubles");
    }
}

std::string Emitter::binary(Op op, const std::string& a, const Type& ta, const std::string& b, const Type& tb, const Type& rt) {
    bool ma = ta.isMatrix(), mb = tb.isMatrix();
    if ((ta.base == BT::Double || tb.base == BT::Double) && op != Op::LogAnd && op != Op::LogOr && op != Op::LogXor)
        return binaryF64(op, a, ta, b, tb);
    switch (op) {
        case Op::Add:
            if (ma != mb) return "mgl_madd(" + a + ", " + b + ")";
            return "(" + a + " + " + b + ")";
        case Op::Sub:
            if (ma != mb) return "mgl_msub(" + a + ", " + b + ")";
            return "(" + a + " - " + b + ")";
        case Op::Mul: return "(" + a + " * " + b + ")";
        case Op::Div:
            if (ma || mb) return "mgl_mdiv(" + a + ", " + b + ")";
            return "(" + a + " / " + b + ")";
        case Op::Mod: return "(" + a + " % " + b + ")";
        case Op::Shl: return "(" + a + " << " + b + ")";
        case Op::Shr: return "(" + a + " >> " + b + ")";
        case Op::BitAnd: return "(" + a + " & " + b + ")";
        case Op::BitOr: return "(" + a + " | " + b + ")";
        case Op::BitXor: return "(" + a + " ^ " + b + ")";
        case Op::LogAnd: return "(" + a + " && " + b + ")";
        case Op::LogOr: return "(" + a + " || " + b + ")";
        case Op::LogXor: return "(" + a + " != " + b + ")";
        case Op::Lt: return "(" + a + " < " + b + ")";
        case Op::Gt: return "(" + a + " > " + b + ")";
        case Op::Le: return "(" + a + " <= " + b + ")";
        case Op::Ge: return "(" + a + " >= " + b + ")";
        case Op::Eq:
            if (ta.isScalar()) return "(" + a + " == " + b + ")";
            needEq_ = true;
            return "mgl_eq(" + a + ", " + b + ")";
        case Op::Ne:
            if (ta.isScalar()) return "(" + a + " != " + b + ")";
            needEq_ = true;
            return "(!mgl_eq(" + a + ", " + b + "))";
        default: fail("internal: bad binary op");
    }
}

static Op compoundBase(Op op) {
    switch (op) {
        case Op::AddAssign: return Op::Add;
        case Op::SubAssign: return Op::Sub;
        case Op::MulAssign: return Op::Mul;
        case Op::DivAssign: return Op::Div;
        case Op::ModAssign: return Op::Mod;
        case Op::ShlAssign: return Op::Shl;
        case Op::ShrAssign: return Op::Shr;
        case Op::AndAssign: return Op::BitAnd;
        case Op::OrAssign: return Op::BitOr;
        case Op::XorAssign: return Op::BitXor;
        default: return Op::None;
    }
}

// bufAccess() for a read-modify-write: the address is evaluated once into temporaries (`pre`), so
// side effects in indices (buf[i++] += x) happen once.
bool Emitter::bufAccessOnce(const Expr* l, Acc& a, std::string& pre) {
    if (!bufAccess(l, a) || a.blockArray) return false;
    a.ptr = bind(a.ptr, a.device ? "device uchar*" : "constant uchar*", pre);
    a.off = bind(a.off, "uint", pre);
    return true;
}

std::string Emitter::storeTo(const Expr* l, const std::string& v) {
    Acc a;
    if (bufAccess(l, a)) return storeAcc(a, v);
    if (l->kind == EK::Swizzle && sharedSwizzle(l)) {
        // One store per component: storing the whole vector back would undo what other invocations write to the rest of it.
        std::vector<uint8_t> comps(l->swz, l->swz + l->nswz);
        const Expr* base = l->args[0];
        for (; base->kind == EK::Swizzle && base->args[0]->type.isVector(); base = base->args[0])
            for (auto& c : comps) c = base->swz[c];
        if (base->type.isScalar()) return storeTo(base, v);  // scalar.x = v
        std::string pre, t = v;
        if (comps.size() > 1) {
            t = newTemp(l->type);
            pre = t + " = " + v + ", ";
        }
        auto part = [&](size_t i) { return comps.size() > 1 ? t + "." + kSwz[i] : t; };
        std::string out;
        if (isBufferRooted(base)) {
            Acc a;
            if (!bufAccessOnce(base, a, pre)) fail("internal: buffer vector without an address");
            Acc c = a;
            c.type = base->type.scalarType();
            c.layout = std::make_shared<TypeLayout>();
            c.compStride = 0;
            uint32_t step = a.compStride ? a.compStride : scalarSize(base->type.base);
            for (size_t i = 0; i < comps.size(); i++) {
                c.off = "(" + a.off + " + " + std::to_string(comps[i] * step) + "u)";
                out += (i ? ", " : "") + storeAcc(c, part(i));
            }
        } else {
            std::string p = "((" + sharedSpace_ + " " + scalarName(base->type.base) + "*)&(" + ex(base) + "))[";
            for (size_t i = 0; i < comps.size(); i++) out += (i ? ", " : "") + p + std::to_string(comps[i]) + "] = " + part(i);
        }
        return "(" + pre + out + ")";
    }
    if (l->kind == EK::Index && l->args[0]->type.isVector() && isBufferRooted(l->args[0])) {
        // vector element of a buffer vector reached through a swizzle chain is handled by bufAccess; this is a fallback
        fail("unsupported buffer element store");
    }
    return "(" + ex(l) + " = " + v + ")";
}

// Whether l is a swizzle of a vector in memory that other invocations may write too (storage buffers, shared variables,
// tessellation control and mesh outputs).
bool Emitter::sharedSwizzle(const Expr* l) {
    return l->kind == EK::Swizzle && (isBufferRooted(l) || rootInThreadgroup(l));
}

// Whether evaluating e twice differs from evaluating it once.
static bool hasSideEffects(const Expr* e) {
    if (!e || e->cv) return false;
    switch (e->kind) {
        case EK::Assign: case EK::Call: case EK::SubroutineCall: return true;
        case EK::Unary:
            if (e->op == Op::PreInc || e->op == Op::PreDec || e->op == Op::PostInc || e->op == Op::PostDec) return true;
            break;
        case EK::Builtin: {
            const std::string& n = e->fn->name;
            if (n.compare(0, 6, "atomic") == 0 || n.compare(0, 11, "imageAtomic") == 0) return true;
            for (size_t i = 0; i < e->args.size(); i++)
                if (argOut(e, i)) return true;
            break;
        }
        default: break;
    }
    for (auto* a : e->args)
        if (hasSideEffects(a)) return true;
    return hasSideEffects(e->aux);
}

// Evaluates the indices in lvalue l that have side effects (v[i++]) once, ahead of an expression that uses l more than
// once; with `all`, every index that isn't constant (the expression changes what they are made of). `pre` gets the
// assignments, and ex() gives the temporaries for the indices until the result is destroyed.
Emitter::Hoisted Emitter::hoistIndices(const Expr* l, std::string& pre, bool all) {
    Hoisted done{this, {}};
    std::vector<const Expr*> indices;
    for (; l->kind == EK::Index || l->kind == EK::Field || l->kind == EK::Swizzle; l = l->args[0])
        if (l->kind == EK::Index && (hasSideEffects(l->args[1]) || (all && !l->args[1]->cv))) indices.push_back(l->args[1]);
    for (size_t i = indices.size(); i-- > 0;) {  // left to right
        std::string t = newTemp(indices[i]->type);
        pre += t + " = " + ex(indices[i]) + ", ";
        hoisted_[indices[i]] = t;
        done.exprs.push_back(indices[i]);
    }
    return done;
}

std::string Emitter::assign(const Expr* e) {
    const Expr* l = e->args[0];
    const Expr* r = e->args[1];
    bool buf = isBufferRooted(l) || sharedSwizzle(l);
    if (e->op == Op::Assign) {
        if (!buf) return "(" + ex(l) + " = " + ex(r) + ")";
        std::string t = newTemp(l->type), pre;
        Hoisted h = hoistIndices(l, pre);
        return "(" + pre + t + " = " + ex(r) + ", " + storeTo(l, t) + ", " + t + ")";
    }
    Op bop = compoundBase(e->op);
    if (!buf) {
        bool expand = l->type.isMatrix() || r->type.isMatrix() || l->type.base == BT::Double ||
                      (bop == Op::Mul && l->type.isVector() && r->type.isMatrix());
        if (!expand) {
            static const std::map<Op, const char*> s = {{Op::Add, "+="}, {Op::Sub, "-="}, {Op::Mul, "*="}, {Op::Div, "/="},
                                                        {Op::Mod, "%="}, {Op::Shl, "<<="}, {Op::Shr, ">>="}, {Op::BitAnd, "&="},
                                                        {Op::BitOr, "|="}, {Op::BitXor, "^="}};
            return "(" + ex(l) + " " + s.at(bop) + " " + ex(r) + ")";
        }
        std::string pre;
        Hoisted h = hoistIndices(l, pre);
        std::string L = ex(l);
        return "(" + pre + L + " = " + binary(bop, L, l->type, ex(r), r->type, l->type) + ")";
    }
    std::string t = newTemp(l->type);
    Acc a;
    std::string pre;
    Hoisted h = hoistIndices(l, pre);
    if (bufAccessOnce(l, a, pre))
        return "(" + pre + t + " = " + binary(bop, loadAcc(a), l->type, ex(r), r->type, l->type) + ", " + storeAcc(a, t) + ", " + t + ")";
    return "(" + pre + t + " = " + binary(bop, ex(l), l->type, ex(r), r->type, l->type) + ", " + storeTo(l, t) + ", " + t + ")";
}

std::string Emitter::incdec(const Expr* e) {
    const Expr* a = e->args[0];
    bool inc = e->op == Op::PreInc || e->op == Op::PostInc;
    bool pre = e->op == Op::PreInc || e->op == Op::PreDec;
    if (a->type.isMatrix() || a->type.base == BT::Double || sharedSwizzle(a)) {
        std::string t = newTemp(a->type), hoist;
        Hoisted h = hoistIndices(a, hoist);
        const Type one = a->type.isMatrix() || a->type.base == BT::Double ? a->type.scalarType() : a->type;
        std::string oneS = a->type.base == BT::Double ? f64one(one) : mt(one) + "(1)";
        auto step = [&](const std::string& v) { return binary(inc ? Op::Add : Op::Sub, v, a->type, oneS, one, a->type); };
        if (pre) return "(" + hoist + t + " = " + step(ex(a)) + ", " + storeTo(a, t) + ", " + t + ")";
        return "(" + hoist + t + " = " + ex(a) + ", " + storeTo(a, step(t)) + ", " + t + ")";
    }
    if (!isBufferRooted(a)) return pre ? "(" + std::string(inc ? "++" : "--") + ex(a) + ")" : "(" + ex(a) + (inc ? "++" : "--") + ")";
    std::string t = newTemp(a->type);
    std::string one = mt(a->type) + "(1)";
    std::string opS = inc ? " + " : " - ";
    Acc acc;
    std::string hoist;
    if (!bufAccessOnce(a, acc, hoist)) fail("internal: buffer variable without an address");
    if (pre) return "(" + hoist + t + " = " + loadAcc(acc) + opS + one + ", " + storeAcc(acc, t) + ", " + t + ")";
    return "(" + hoist + t + " = " + loadAcc(acc) + ", " + storeAcc(acc, t + opS + one) + ", " + t + ")";
}

std::string Emitter::ex(const Expr* e) {
    if (!hoisted_.empty())
        if (auto it = hoisted_.find(e); it != hoisted_.end()) return it->second;
    if (e->cv && e->type.isArray() && e->kind != EK::Assign && e->kind != EK::Call) return constArray(e->type, *e->cv);
    if (e->cv && (e->type.isNumeric()) && e->kind != EK::Assign && e->kind != EK::Call) {
        size_t i = 0;
        return lit(e->type, *e->cv, i);
    }
    switch (e->kind) {
        case EK::Const: {
            size_t i = 0;
            return lit(e->type, *e->cv, i);
        }
        case EK::Var:
        case EK::Index:
        case EK::Field: {
            Acc a;
            if (P->handleTable >= 0 && e->type.isHandle() && !e->type.isArray()) {
                auto* root = e;
                while (root->kind == EK::Index) root = root->args[0];
                if (root->kind == EK::Var && !root->var->block && root->var->q.storage == Storage::Uniform) {
                    auto it = P->opaque.find(root->var->name);
                    if (it != P->opaque.end() && it->second.handleSlot >= 0) {
                        std::string name = "A->s" + std::to_string(it->second.handleSlot);
                        return e == root ? name : name + "[" + opaqueIndex(e, root) + "]";
                    }
                }
            }
            if (bufAccess(e, a)) return loadAcc(a);
            if (e->kind == EK::Var) {
                const Variable* v = e->var;
                if (v->builtin == BuiltinVar::DepthRange)
                    return "S_gl_DepthRangeParameters{sys->depthRangeNear, sys->depthRangeFar, sys->depthRangeFar - sys->depthRangeNear}";
                if (v->builtin == BuiltinVar::NumSamples) return "int(get_num_samples())";
                if (v->builtin == BuiltinVar::WorkGroupSize) {
                    const auto& r = P->refl;
                    const int* ls = stage_ == Stage::Task ? r.taskLocalSize : stage_ == Stage::Mesh ? r.meshLocalSize : r.localSize;
                    return "uint3(" + std::to_string(ls[0]) + "u, " + std::to_string(ls[1]) + "u, " + std::to_string(ls[2]) + "u)";
                }
                if (v->type.isOpaque() && !(P->handleTable >= 0 && v->type.isHandle())) fail("opaque variable '" + v->name + "' used as a value");
                if (constantTable(v)) return constArray(v->type, *v->init->cv);
                if (v->constVal && v->q.storage == Storage::Const && !v->param) {
                    if (v->type.isArray()) return constArray(v->type, *v->constVal);
                    size_t i = 0;
                    return lit(v->type, *v->constVal, i);
                }
                return varName(v);
            }
            if (e->kind == EK::Field) {
                // mesh built-in output blocks live in threadgroup memory as one array per used member
                const Expr* b = e->args[0];
                if (b->kind == EK::Index && b->args[0]->kind == EK::Var && isMeshBlock(b->args[0]->var))
                    return meshMemberArray(b->args[0]->var, e->field) + "[" + ex(b->args[1]) + "]";
                return ex(e->args[0]) + ".m_" + e->args[0]->type.sdef->members[e->field].name;
            }
            std::string idx = ex(e->args[1]);
            const Expr* b = unswizzle(e->args[0], idx);
            if (b->type.isOpaque() && P->handleTable < 0) fail("opaque array used as a value");
            if (b->kind == EK::Var)
                if (auto it = resizedIn_.find(b->var); it != resizedIn_.end())
                    idx = "min(uint(" + idx + "), " + std::to_string(it->second - 1) + "u)";
            if (b->type.isVector() && !b->type.isArray() && rootInThreadgroup(b)) {
                // Address the component as a scalar so concurrent invocations writing different
                // components of one shared vector don't race through a whole-vector store.
                return "((" + sharedSpace_ + " " + scalarName(b->type.base) + "*)&(" + ex(b) + "))[" + idx + "]";
            }
            return ex(b) + "[" + idx + "]";
        }
        case EK::Swizzle: {
            const Expr* b = e->args[0];
            std::string s = ex(b);
            if (b->type.isScalar()) {
                if (e->nswz == 1) return s;
                return mt(e->type) + "(" + s + ")";
            }
            std::string sw;
            for (int i = 0; i < e->nswz; i++) sw += kSwz[e->swz[i]];
            return s + "." + sw;
        }
        case EK::Binary: {
            // Chains of one operator are written without the inner parentheses: clang nests at most 256 brackets.
            std::vector<const Expr*> chain = {e};
            auto plain = [](const Expr* x) {
                const Type &a = x->args[0]->type, &b = x->args[1]->type;
                return x->type.base != BT::Double && !a.isMatrix() && !b.isMatrix() &&
                       (x->op == Op::Add || x->op == Op::Mul || x->op == Op::BitAnd || x->op == Op::BitOr || x->op == Op::BitXor ||
                        x->op == Op::LogAnd || x->op == Op::LogOr);
            };
            while (plain(chain.back()) && chain.back()->args[0]->kind == EK::Binary && chain.back()->args[0]->op == e->op && plain(chain.back()->args[0]))
                chain.push_back(chain.back()->args[0]);
            std::string r = ex(chain.back()->args[0]);
            for (size_t i = chain.size(); i--;) {
                const Expr* x = chain[i];
                r = binary(x->op, r, x->args[0]->type, ex(x->args[1]), x->args[1]->type, x->type);
                if (i) r = r.substr(1, r.size() - 2);
            }
            return r;
        }
        case EK::Unary: {
            const Expr* a = e->args[0];
            switch (e->op) {
                case Op::Neg:
                    if (a->type.base == BT::Double) return (a->type.isMatrix() ? "mgl_dmat_neg(" : "mgl_f64_neg(") + ex(a) + ")";
                    if (a->type.isMatrix()) return "mgl_mneg(" + ex(a) + ")";
                    return "(-" + ex(a) + ")";
                case Op::Plus: return ex(a);
                case Op::Not: return "(!" + ex(a) + ")";
                case Op::BitNot: return "(~" + ex(a) + ")";
                default: return incdec(e);
            }
        }
        case EK::Assign: return assign(e);
        case EK::Ternary:
            return "(" + ex(e->args[0]) + " ? " + ex(e->args[1]) + " : " + ex(e->args[2]) + ")";
        case EK::Comma: return "(" + ex(e->args[0]) + ", " + ex(e->args[1]) + ")";
        case EK::Ctor: return ctor(e);
        case EK::Call: return callUser(e);
        case EK::Builtin: return callBuiltin(e);
        case EK::SubroutineCall: {
            const auto& ss = P->refl.subroutines[(int)stage_];
            auto it = P->subroutineLocation.find({(int)stage_, e->var->name});
            if (ss.slot < 0 || it == P->subroutineLocation.end()) fail("internal: subroutine uniform without location");
            std::string sel = "A->s" + std::to_string(ss.slot) + "[" + std::to_string(it->second) + "u" +
                              (e->aux ? " + uint(" + ex(e->aux) + ")" : "") + "]";
            std::vector<uint8_t> outs;
            std::vector<Type> ptypes;
            for (auto* p : e->fn->params) {
                outs.push_back(p->q.storage == Storage::Out ? 1 : p->q.storage == Storage::InOut ? 2 : 0);
                ptypes.push_back(p->type);
            }
            return withOuts("mgl_sub_" + e->var->name, e, outs, ptypes, e->type, [&](size_t, const Expr* a) { return ex(a); }, sel);
        }
        case EK::Length: {
            const Expr* a = e->args[0];
            Acc acc;
            if (bufAccess(a, acc) && acc.type.isArray() && acc.type.dims[0] == 0) {
                if (acc.sizeExpr.empty()) fail("length() of runtime array outside a storage block");
                return "int((uint(" + acc.sizeExpr + ") - " + acc.off + ") / " + std::to_string(acc.layout->arrayStride) + "u)";
            }
            const Type& t = a->type;
            int n = t.isArray() ? t.dims[0] : t.isMatrix() ? t.cols : t.vec;
            return std::to_string(n);
        }
    }
    fail("internal: unhandled expression");
}

std::string Emitter::ctor(const Expr* e) {
    const Type& T = e->type;
    const auto& args = e->args;
    if (P->handleTable >= 0 && !T.isArray() && args.size() == 1 && (T.isHandle() || (args[0]->type.isHandle() && T.isNumeric())))
        return "as_type<" + mt(T) + ">(" + ex(args[0]) + ")";
    if (T.isArray()) {
        std::string r = mt(T) + "{{";
        for (size_t i = 0; i < args.size(); i++) r += (i ? ", " : "") + ex(args[i]);
        return r + "}}";
    }
    if (T.base == BT::Struct) {
        std::string r = mt(T) + "{";
        for (size_t i = 0; i < args.size(); i++) r += (i ? ", " : "") + ex(args[i]);
        return r + "}";
    }
    std::string sname = scalarName(T.base);
    if (T.isScalar()) {
        const Expr* a = args[0];
        std::string s = ex(a);
        if (a->type.isVector()) s += ".x";
        else if (a->type.isMatrix()) s += "[0][0]";
        if (a->type.base == T.base && a->type.isScalar()) return s;
        return conv(s, a->type.scalarType(), T);
    }
    int n = T.components();
    if (args.size() == 1) {
        const Expr* a = args[0];
        const Type& at = a->type;
        std::string CR = std::to_string(T.cols) + ", " + std::to_string(T.vec);
        if (at.isScalar()) {
            std::string sc = conv(ex(a), at, T.scalarType());
            if (T.isMatrix()) {
                if (T.base == BT::Double) return "mgl_dmat_diag<" + CR + ">(" + sc + ")";
                return "mgl_mdiag<" + sname + ", " + CR + ">(" + sc + ")";
            }
            return mt(T) + "(" + sc + ")";
        }
        if (T.isVector() && at.isVector()) {
            if (at.vec == T.vec) return at.base == T.base ? ex(a) : conv(ex(a), at, T);
            if (at.vec > T.vec) return conv(ex(a) + "." + std::string(kSwz, T.vec), Type::vector(at.base, T.vec), T);
        }
        if (T.isMatrix() && at.isMatrix()) {
            std::string src = conv(ex(a), at, at.withBase(T.base));
            if (at.cols == T.cols && at.vec == T.vec) return src;
            if (T.base == BT::Double) return "mgl_dmat_resize<" + CR + ">(" + src + ")";
            return "mgl_mresize<" + sname + ", " + CR + ">(" + src + ")";
        }
    }
    bool anyMat = false;
    int total = 0;
    for (auto* a : args) {
        anyMat |= a->type.isMatrix();
        total += a->type.components();
    }
    if (!anyMat && T.isVector()) {
        std::string r = mt(T) + "(";
        int used = 0;
        for (size_t i = 0; i < args.size() && used < n; i++) {
            const Type& at = args[i]->type;
            int take = std::min(at.components(), n - used);
            std::string s = ex(args[i]);
            if (at.isVector() && take < at.vec) s += "." + std::string(kSwz, take);
            Type part = take == 1 ? at.scalarType() : Type::vector(at.base, take);
            Type tpart = take == 1 ? T.scalarType() : Type::vector(T.base, take);
            r += (i ? ", " : "") + (at.base == T.base ? s : conv(s, part, tpart));
            used += take;
        }
        return r + ")";
    }
    if (T.isMatrix() && !anyMat && (int)args.size() == T.cols) {
        bool cols = true;
        for (auto* a : args) if (!(a->type.isVector() && a->type.vec == T.vec)) cols = false;
        if (cols) {
            bool d = T.base == BT::Double;
            std::string r = mt(T) + (d ? "{{" : "(");
            for (size_t i = 0; i < args.size(); i++) r += (i ? ", " : "") + conv(ex(args[i]), args[i]->type, T.column());
            return r + (d ? "}}" : ")");
        }
    }
    // general: flatten components
    std::string pre;
    std::vector<std::string> comps;
    for (auto* a : args) {
        std::string s = bind(ex(a), mt(a->type), pre);
        const Type& at = a->type;
        if (at.isScalar()) comps.push_back(s);
        else if (at.isVector()) for (int k = 0; k < at.vec; k++) comps.push_back(s + "." + kSwz[k]);
        else for (int c = 0; c < at.cols; c++) for (int r = 0; r < at.vec; r++) comps.push_back(s + "[" + std::to_string(c) + "][" + std::to_string(r) + "]");
    }
    if ((int)comps.size() < n) fail("not enough constructor components");
    std::string r;
    std::vector<BT> compBase;
    for (auto* a : args)
        for (int k = 0; k < a->type.components(); k++) compBase.push_back(a->type.base);
    auto cc = [&](int k) { return conv(comps[k], Type::scalar(compBase[k]), T.scalarType()); };
    if (T.isVector()) {
        r = mt(T) + "(";
        for (int k = 0; k < n; k++) r += (k ? ", " : "") + cc(k);
        r += ")";
    } else {
        bool d = T.base == BT::Double;
        r = mt(T) + (d ? "{{" : "(");
        for (int c = 0; c < T.cols; c++) {
            r += (c ? ", " : "") + vecName(T.base, T.vec) + "(";
            for (int k = 0; k < T.vec; k++) r += (k ? ", " : "") + cc(c * T.vec + k);
            r += ")";
        }
        r += d ? "}}" : ")";
    }
    (void)total;
    return pre.empty() ? r : "(" + pre + r + ")";
}

std::string Emitter::withOuts(const std::string& callee, const Expr* e, const std::vector<uint8_t>& outs,
                              const std::vector<Type>& ptypes, const Type& ret,
                              const std::function<std::string(size_t, const Expr*)>& argFn, const std::string& firstArg) {
    std::string pre, post, args = firstArg;
    std::vector<Hoisted> held;
    for (size_t i = 0; i < e->args.size(); i++) {
        const Expr* a = e->args[i];
        std::string s;
        if (i < outs.size() && outs[i]) {
            if (addressable(a)) s = ex(a);
            else {
                held.push_back(hoistIndices(a, pre, true));  // the call may change i in f(i, v[i])
                std::string t = newTemp(ptypes[i]);
                if (outs[i] == 2) pre += t + " = " + ex(a) + ", ";
                post += storeTo(a, t) + ", ";
                s = t;
            }
        } else {
            s = argFn(i, a);
        }
        if (!s.empty()) args += (args.empty() ? "" : ", ") + s;  // firstArg (if any) already in args
    }
    std::string call = callee + "(" + args + ")";
    if (post.empty()) return pre.empty() ? call : "(" + pre + call + ")";
    post.resize(post.size() - 2);
    if (ret.isVoid()) return "(" + pre + call + ", " + post + ")";
    std::string r = newTemp(ret);
    return "(" + pre + r + " = " + call + ", " + post + ", " + r + ")";
}

std::pair<std::string, std::string> Emitter::texRef(const Expr* e, bool atomicFloat, std::string* handleArgs, std::string* pre) {
    if (P->handleTable >= 0 && e->type.isHandle() && !e->type.isArray()) {
        auto* root = e;
        while (root->kind == EK::Index || root->kind == EK::Field) root = root->args[0];
        const Variable* v = root->kind == EK::Var ? root->var : nullptr;
        if (!v || v->block || (v->param && v->type.base == BT::Struct) || (!v->param && v->q.storage != Storage::Uniform) ||
            (e->type.base == BT::Sampler ? v->q.layout.samplerBinding : v->q.layout.imageBinding) > 0) {
            std::string h = ex(e);
            std::string table = "A->s" + std::to_string(P->handleTable);
            if (handleArgs) {
                h = bind(h, "ulong", *pre);
                *handleArgs = table + ", " + h;
            }
            if (atomicFloat) {
                Type bits = e->type;
                bits.sampled = BT::UInt;
                texSlot_ = -1;
                texSamples_ = "mgl_handle<" + texType(e->type, 0) + ">(" + table + ", " + h + ").samples";
                return {"mgl_atomic_image<" + texType(bits, 0) + ">(" + table + ", " + h + ")", ""};
            }
            std::string ref = "mgl_handle<" + texType(e->type, e->imageMemory()) + ">(" + table + ", " + h + ")";
            texSlot_ = -1;
            texBias_ = ref + ".bias";
            texBorder_.clear();
            texSamples_ = ref + ".samples";
            return {ref + ".tex", ref + ".smp"};
        }
    }
    if (atomicFloat) fail("float image atomic exchange requires a bindless image");
    // opaque members of uniform structs: resolve the constant access path to its binding
    if (e->kind == EK::Field || (e->kind == EK::Index && e->args[0]->kind == EK::Field)) {
        const Expr* leaf = e->kind == EK::Field ? e : e->args[0];
        std::function<bool(const Expr*, std::string&)> path = [&](const Expr* y, std::string& out) -> bool {
            if (y->kind == EK::Var) { out = y->var->name; return !y->var->param; }
            if (y->kind == EK::Field) {
                if (!path(y->args[0], out)) return false;
                out += "." + y->args[0]->type.sdef->members[y->field].name;
                return true;
            }
            if (y->kind == EK::Index) {
                if (!y->args[1]->cv) fail("dynamic indexing of uniform structures containing opaque types is not supported");
                if (!path(y->args[0], out)) return false;
                out += "[" + std::to_string(y->args[1]->cv->c[0].i) + "]";
                return true;
            }
            return false;
        };
        std::string p;
        if (!path(leaf, p)) fail("unsupported opaque member expression");
        auto it = P->opaque.find(p);
        if (it == P->opaque.end()) fail("internal: opaque uniform '" + p + "' has no binding");
        const OpaqueBinding& ob = it->second;
        texSlot_ = ob.slot;
        std::string t = "A->s" + std::to_string(ob.slot), sm = ob.samplerSlot >= 0 ? "A->s" + std::to_string(ob.samplerSlot) : "";
        texBias_ = ob.biasSlot >= 0 ? "A->s" + std::to_string(ob.biasSlot) : "";
        texBorder_ = ob.borderSlot >= 0 ? "A->s" + std::to_string(ob.borderSlot) : "";
        texSamples_ = ob.samplesSlot >= 0 ? "A->s" + std::to_string(ob.samplesSlot) : "";
        if (e->kind == EK::Index) {
            std::string idx = ex(e->args[1]);
            if (!texBias_.empty()) texBias_ += "[" + idx + "]";
            if (!texBorder_.empty()) texBorder_ += "[" + idx + "]";
            if (!texSamples_.empty()) texSamples_ += "[" + idx + "]";
            return {t + "[" + idx + "]", sm.empty() ? "" : sm + "[" + idx + "]"};
        }
        return {t, sm};
    }
    if (e->kind == EK::Var) {
        const Variable* v = e->var;
        if (v->param) {
            texSlot_ = -1;
            std::string n = varName(v);
            texBias_ = v->type.base == BT::Sampler ? n + "_b" : "";
            texBorder_ = "";  // not emulated through function parameters
            texSamples_ = v->type.base == BT::Image && v->type.ms ? n + "_n" : "";
            return {n + "_t", n + "_s"};
        }
        auto it = P->opaque.find(v->name);
        if (it == P->opaque.end()) fail("internal: opaque uniform '" + v->name + "' has no binding");
        const OpaqueBinding& ob = it->second;
        texSlot_ = ob.slot;
        texBias_ = ob.biasSlot >= 0 ? "A->s" + std::to_string(ob.biasSlot) : "";
        texBorder_ = ob.borderSlot >= 0 ? "A->s" + std::to_string(ob.borderSlot) : "";
        texSamples_ = ob.samplesSlot >= 0 ? "A->s" + std::to_string(ob.samplesSlot) : "";
        return {"A->s" + std::to_string(ob.slot), ob.samplerSlot >= 0 ? "A->s" + std::to_string(ob.samplerSlot) : ""};
    }
    if (e->kind == EK::Index) {
        const Expr* base = nullptr;
        std::string idx = opaqueIndex(e, base);
        auto r = texRef(base);
        texBias_ = texBias_.empty() ? "" : texBias_ + "[" + idx + "]";
        texBorder_ = texBorder_.empty() ? "" : texBorder_ + "[" + idx + "]";
        texSamples_ = texSamples_.empty() ? "" : texSamples_ + "[" + idx + "]";
        return {r.first + "[" + idx + "]", r.second.empty() ? "" : r.second + "[" + idx + "]"};
    }
    fail("unsupported sampler/image expression");
}

// Flattened (row-major) element index of an indexed opaque array variable, incl. arrays of arrays,
// whose bindings occupy one run of slots. `base` receives the indexed variable reference.
std::string Emitter::opaqueIndex(const Expr* e, const Expr*& base) {
    std::vector<const Expr*> idx;
    const Expr* b = e;
    while (b->kind == EK::Index) {
        idx.insert(idx.begin(), b->args[1]);
        b = b->args[0];
    }
    if (b->kind != EK::Var) fail("unsupported sampler/image expression");
    const std::vector<int>& dims = b->var->type.dims;
    if (idx.size() != dims.size()) fail("arrays of opaque types must be indexed down to a single element");
    base = b;
    std::string r;
    for (size_t i = 0; i < idx.size(); i++) {
        int stride = 1;
        for (size_t k = i + 1; k < dims.size(); k++) stride *= std::max(1, dims[k]);
        std::string term = idx.size() == 1 ? ex(idx[i]) : "int(" + ex(idx[i]) + ")";
        if (stride != 1) term += " * " + std::to_string(stride);
        r += (r.empty() ? "" : " + ") + term;
    }
    return r;
}

std::string Emitter::callUser(const Expr* e) {
    auto it = sc_->defs.find(e->fn->mangled);
    if (it == sc_->defs.end()) fail("internal: undefined function " + e->fn->name);
    const Function* f = it->second;
    std::vector<uint8_t> outs;
    std::vector<Type> ptypes;
    for (auto* p : f->params) {
        outs.push_back(p->q.storage == Storage::Out ? 1 : p->q.storage == Storage::InOut ? 2 : 0);
        ptypes.push_back(p->type);
    }
    return withOuts(fnNames_.at(f), e, outs, ptypes, f->ret, [&](size_t i, const Expr* a) -> std::string {
        if (a->type.base == BT::Sampler) {
            auto r = texRef(a);
            return r.first + ", " + r.second + ", " + texBias_;
        }
        if (a->type.base == BT::Image) {
            std::string t = texRef(a).first;
            return a->type.ms ? t + ", " + texSamples_ : t;
        }
        if (a->type.base == BT::AtomicUint) {
            std::string pre;
            return atomicPtr(a, pre);
        }
        return ex(a);
    });
}

std::string Emitter::atomicPtr(const Expr* a, std::string& pre) {
    if (a->type.base == BT::AtomicUint) {
        const Expr* base = a;
        std::string idx;
        if (a->kind == EK::Index) idx = "uint(" + opaqueIndex(a, base) + ")";
        if (base->kind != EK::Var) fail("unsupported atomic counter expression");
        const Variable* v = base->var;
        if (v->param) return varName(v);
        const OpaqueBinding& ob = P->opaque.at(v->name);
        std::string off = std::to_string(ob.acOffset) + "u";
        if (!idx.empty()) off = "(" + off + " + " + idx + " * 4u)";
        return "((device atomic_uint*)(A->s" + std::to_string(ob.slot) + " + " + off + "))";
    }
    std::string T = a->type.base == BT::Int ? "atomic_int" : "atomic_uint";
    if (a->kind == EK::Swizzle && a->nswz == 1) {
        // one component of a shared-memory vector (MSL cannot take the address of a swizzle)
        const Expr* r = a->args[0];
        while (r->kind == EK::Index || r->kind == EK::Field) r = r->args[0];
        if (r->kind == EK::Var && inThreadgroup(r->var))
            return "((" + sharedSpace_ + " " + T + "*)&(" + ex(a->args[0]) + ") + " + std::to_string(a->swz[0]) + ")";
    }
    Acc acc;
    if (a->kind == EK::Swizzle && a->nswz == 1 && bufAccess(a->args[0], acc) && acc.type.isVector()) {
        // single component of a buffer vector, e.g. atomicAdd(buf.v.y, 1)
        uint32_t step = acc.compStride ? acc.compStride : scalarSize(acc.type.base);
        if (!acc.device) fail("atomic operation on a uniform");
        return "((device " + T + "*)(" + acc.ptr + " + (" + acc.off + " + " + std::to_string(a->swz[0] * step) + "u)))";
    }
    acc = Acc();
    if (bufAccess(a, acc)) {
        if (!acc.device) fail("atomic operation on a uniform");
        return "((device " + T + "*)(" + acc.ptr + " + " + acc.off + "))";
    }
    const Expr* r = a;
    while (r->kind == EK::Index || r->kind == EK::Field || r->kind == EK::Swizzle) r = r->args[0];
    if (r->kind == EK::Var && inThreadgroup(r->var)) return "((" + sharedSpace_ + " " + T + "*)&(" + ex(a) + "))";
    fail("atomic operation requires a buffer or shared variable");
}

// ---------------------------------------------------------------------------
// Builtin functions
// ---------------------------------------------------------------------------
std::string Emitter::callBuiltin(const Expr* e) {
    // A builtin call inside the arguments of a sparse lookup is a plain call.
    struct Restore {
        std::string& s;
        std::string v;
        ~Restore() { s = std::move(v); }
    } restoreSparse{sparseRes_, std::exchange(sparseRes_, std::string())};
    const std::string& n = e->fn->name;
    const Builtin* bi = e->fn->builtin;
    const auto& A = e->args;
    const Type& rt = e->type;
    auto a = [&](size_t i) { return ex(A[i]); };
    auto bc = [&](size_t i) {  // broadcast scalar arg to the result vector shape
        std::string s = ex(A[i]);
        if (rt.isVector() && A[i]->type.isScalar()) return vecName(A[i]->type.base, rt.vec) + "(" + s + ")";
        return s;
    };
    auto simple = [&](const char* f) {
        std::string r = std::string(f) + "(";
        for (size_t i = 0; i < A.size(); i++) r += (i ? ", " : "") + a(i);
        return r + ")";
    };
    if (n.compare(0, 7, "texture") == 0 || n.compare(0, 6, "shadow") == 0 || n.compare(0, 10, "texelFetch") == 0)
        return textureFn(e, n);
    if (n.compare(0, 6, "sparse") == 0) return sparseFn(e, n);
    if (n.compare(0, 8, "subgroup") == 0) return subgroupFn(e);
    // ARB_shader_ballot
    if (n == "ballotARB") return "ulong(simd_ballot(" + ex(A[0]) + "))";
    if (n == "readInvocationARB") return "mgl_sg_shfl(" + ex(A[0]) + ", " + ex(A[1]) + ")";
    if (n == "readFirstInvocationARB") return "mgl_sg_first(" + ex(A[0]) + ")";
    if (n == "doubleBitsToInt64" || n == "doubleBitsToUint64" || n == "int64BitsToDouble" || n == "uint64BitsToDouble" ||
        n == "packInt2x32" || n == "packUint2x32" || n == "unpackInt2x32" || n == "unpackUint2x32")
        return "as_type<" + mt(rt) + ">(" + ex(A[0]) + ")";  // ARB_gpu_shader_int64 (doubles are ulong bit patterns)
    bool anyDouble = rt.stripArrays().base == BT::Double;
    for (auto* x : A) anyDouble |= x->type.stripArrays().base == BT::Double;
    if (anyDouble) return builtinF64(e);
    if (n.compare(0, 5, "image") == 0) return imageFn(e, n);
    static const std::unordered_map<std::string, const char*> direct = {
        {"sin", "sin"}, {"cos", "cos"}, {"tan", "tan"}, {"asin", "asin"}, {"acos", "acos"}, {"sinh", "sinh"}, {"cosh", "cosh"},
        {"tanh", "tanh"}, {"asinh", "asinh"}, {"acosh", "acosh"}, {"atanh", "atanh"}, {"pow", "pow"}, {"exp", "exp"},
        {"log", "log"}, {"exp2", "exp2"}, {"log2", "log2"}, {"sqrt", "sqrt"}, {"inversesqrt", "rsqrt"}, {"abs", "abs"},
        {"floor", "floor"}, {"trunc", "trunc"}, {"round", "round"}, {"roundEven", "rint"}, {"ceil", "ceil"},
        {"fract", "fract"}, {"isnan", "isnan"}, {"isinf", "isinf"}, {"fma", "fma"}, {"cross", "cross"}, {"transpose", "transpose"},
        {"determinant", "determinant"}, {"any", "any"}, {"all", "all"}, {"bitfieldReverse", "reverse_bits"},
        {"dFdx", "dfdx"}, {"dFdy", "dfdy"}, {"dFdxFine", "dfdx"}, {"dFdyFine", "dfdy"}, {"dFdxCoarse", "dfdx"},
        {"dFdyCoarse", "dfdy"}, {"fwidth", "fwidth"}, {"fwidthFine", "fwidth"}, {"fwidthCoarse", "fwidth"},
        {"packUnorm2x16", "pack_float_to_unorm2x16"}, {"packSnorm2x16", "pack_float_to_snorm2x16"},
        {"packUnorm4x8", "pack_float_to_unorm4x8"}, {"packSnorm4x8", "pack_float_to_snorm4x8"},
        {"unpackUnorm2x16", "unpack_unorm2x16_to_float"}, {"unpackSnorm2x16", "unpack_snorm2x16_to_float"},
        {"unpackUnorm4x8", "unpack_unorm4x8_to_float"}, {"unpackSnorm4x8", "unpack_snorm4x8_to_float"},
        {"matrixCompMult", "mgl_mcm"}, {"outerProduct", "mgl_outer"}, {"inverse", "mgl_inverse"},
        {"findLSB", "mgl_findLSB"}, {"findMSB", "mgl_findMSB"}, {"packDouble2x32", "mgl_pack_f64"},
        {"unpackDouble2x32", "mgl_unpack_f64"}, {"anyInvocation", "simd_any"}, {"allInvocations", "simd_all"},
        {"anyInvocationARB", "simd_any"}, {"allInvocationsARB", "simd_all"},
    };
    if (fsr_ && (n.compare(0, 4, "dFdx") == 0 || n.compare(0, 4, "dFdy") == 0 || n.compare(0, 6, "fwidth") == 0)) {
        // coarse shading: differences to the neighbouring coarse fragments, per pixel (G::mgl_ddx / mgl_ddy)
        if (n[0] == 'd') return std::string(n[3] == 'x' ? "mgl_ddx(" : "mgl_ddy(") + a(0) + ")";
        std::string pre;
        std::string v = bind(a(0), mt(A[0]->type), pre);
        return "(" + pre + "abs(mgl_ddx(" + v + ")) + abs(mgl_ddy(" + v + ")))";
    }
    if (auto it = direct.find(n); it != direct.end()) return simple(it->second);
    if (n == "sign") return (A[0]->type.base == BT::Int || A[0]->type.base == BT::Int64 ? "mgl_isign(" : "sign(") + a(0) + ")";
    if (n == "radians") return "(" + a(0) + " * 0.0174532925199432958f)";
    if (n == "degrees") return "(" + a(0) + " * 57.2957795130823209f)";
    if (n == "atan") return A.size() == 2 ? "atan2(" + a(0) + ", " + a(1) + ")" : "atan(" + a(0) + ")";
    if (n == "mod") return "mgl_mod(" + bc(0) + ", " + bc(1) + ")";
    if (n == "min" || n == "max" || n == "clamp" || n == "step" || n == "smoothstep") {
        std::string r = n + "(";
        for (size_t i = 0; i < A.size(); i++) r += (i ? ", " : "") + bc(i);
        return r + ")";
    }
    if (n == "mix") {
        if (A[2]->type.base == BT::Bool) return "select(" + a(0) + ", " + a(1) + ", " + a(2) + ")";
        return "mix(" + bc(0) + ", " + bc(1) + ", " + bc(2) + ")";
    }
    if (n == "floatBitsToInt") return "as_type<" + mt(rt) + ">(" + a(0) + ")";
    if (n == "floatBitsToUint") return "as_type<" + mt(rt) + ">(" + a(0) + ")";
    if (n == "intBitsToFloat" || n == "uintBitsToFloat") return "as_type<" + mt(rt) + ">(" + a(0) + ")";
    if (n == "packHalf2x16") return "as_type<uint>(half2(" + a(0) + "))";
    if (n == "unpackHalf2x16") return "float2(as_type<half2>(" + a(0) + "))";
    if (n == "length") return A[0]->type.isScalar() ? "abs(" + a(0) + ")" : simple("length");
    if (n == "distance") return A[0]->type.isScalar() ? "abs(" + a(0) + " - " + a(1) + ")" : simple("distance");
    if (n == "dot") return A[0]->type.isScalar() ? "(" + a(0) + " * " + a(1) + ")" : simple("dot");
    if (n == "normalize") return A[0]->type.isScalar() ? "sign(" + a(0) + ")" : simple("normalize");
    if (n == "faceforward") {
        return simple(A[0]->type.isScalar() ? "mgl_faceforward1" : "faceforward");
    }
    if (n == "reflect") {
        return simple(A[0]->type.isScalar() ? "mgl_reflect1" : "reflect");
    }
    if (n == "refract") {
        return simple(A[0]->type.isScalar() ? "mgl_refract1" : "refract");
    }
    if (n == "lessThan") return "(" + a(0) + " < " + a(1) + ")";
    if (n == "lessThanEqual") return "(" + a(0) + " <= " + a(1) + ")";
    if (n == "greaterThan") return "(" + a(0) + " > " + a(1) + ")";
    if (n == "greaterThanEqual") return "(" + a(0) + " >= " + a(1) + ")";
    if (n == "equal") return "(" + a(0) + " == " + a(1) + ")";
    if (n == "notEqual") return "(" + a(0) + " != " + a(1) + ")";
    if (n == "not") return "(!" + a(0) + ")";
    if (n == "bitfieldExtract") return "extract_bits(" + a(0) + ", uint(" + a(1) + "), uint(" + a(2) + "))";
    if (n == "bitfieldInsert") return "insert_bits(" + a(0) + ", " + a(1) + ", uint(" + a(2) + "), uint(" + a(3) + "))";
    if (n == "bitCount") return mt(rt) + "(popcount(" + a(0) + "))";
    if (n == "interpolateAtCentroid" || n == "interpolateAtSample" || n == "interpolateAtOffset") {
        const Expr* x = A[0];
        std::string post;
        if (x->kind == EK::Swizzle) {
            post = ".";
            for (int i = 0; i < x->nswz; i++) post += kSwz[x->swz[i]];
            if (x->args[0]->type.isScalar()) post.clear();
            x = x->args[0];
        } else if (x->kind == EK::Index && x->args[0]->type.isVector() && x->args[1]->cv) {
            post = "[" + std::to_string(x->args[1]->cv->c[0].i) + "]";
            x = x->args[0];
        }
        std::function<bool(const Expr*, std::string&)> path = [&](const Expr* y, std::string& out) -> bool {
            if (y->kind == EK::Var) { out = varName(y->var); return true; }
            if (y->kind == EK::Field) {
                if (!path(y->args[0], out)) return false;
                out += ".m_" + y->args[0]->type.sdef->members[y->field].name;
                return true;
            }
            if (y->kind == EK::Index && y->args[1]->cv && !y->args[0]->type.isVector()) {
                if (!path(y->args[0], out)) return false;
                out += "[" + std::to_string(y->args[1]->cv->c[0].i) + "]";
                return true;
            }
            return false;
        };
        std::string pth;
        auto it = path(x, pth) ? interpLeaf_.find(pth) : interpLeaf_.end();
        if (it == interpLeaf_.end()) return a(0);  // not resolvable to one interpolant: value at the default location
        if (fsr_) {
            // coarse shading: the input's plane around the fragment centre (offsets in pixels)
            const std::string& nm = it->second;
            std::string off;
            if (n == "interpolateAtCentroid") off = "(mgl_fcen - mgl_fe)";
            else if (n == "interpolateAtSample") off = "(mgl_fcen - mgl_fe + get_sample_position(uint(" + a(1) + ")) - 0.5f)";
            else off = "float2(" + a(1) + ")";
            return "mgl_fsr_at(mgl_pa_" + nm + ", mgl_px_" + nm + ", mgl_py_" + nm + ", " + off + ", " +
                   (fsrInterp_[nm] ? "true" : "false") + ")" + post;
        }
        std::string call = "mgl_in->" + it->second;
        if (n == "interpolateAtCentroid") call += ".interpolate_at_centroid()";
        else if (n == "interpolateAtSample") call += ".interpolate_at_sample(uint(" + a(1) + "))";
        else call += ".interpolate_at_offset(" + a(1) + " + 0.5f)";  // Metal offsets are relative to the pixel's top-left corner
        return call + post;
    }
    if (n == "noise1") return "0.0f";
    if (n == "noise2" || n == "noise3" || n == "noise4") return mt(rt) + "(0.0f)";
    if (n == "allInvocationsEqual" || n == "allInvocationsEqualARB") {
        std::string pre;
        std::string v = bind(a(0), "bool", pre);
        // simd_broadcast_first has no bool overload
        return "(" + pre + "simd_all(int(" + v + ") == simd_broadcast_first(int(" + v + "))))";
    }
    if (n == "modf" || n == "frexp" || n == "uaddCarry" || n == "usubBorrow" || n == "umulExtended" || n == "imulExtended") {
        std::string callee = n == "modf" ? "modf" : n == "frexp" ? "frexp" : n == "uaddCarry" ? "mgl_uaddCarry"
                           : n == "usubBorrow" ? "mgl_usubBorrow" : "mgl_mulExtended";
        return withOuts(callee, e, bi->paramOut, bi->params, rt, [&](size_t i, const Expr* x) { return ex(x); });
    }
    if (n == "ldexp") return "ldexp(" + a(0) + ", " + a(1) + ")";
    if (n == "EmitMeshTasksEXT") return "mgl_EmitMeshTasks(uint3(" + a(0) + ", " + a(1) + ", " + a(2) + "))";
    if (n == "SetMeshOutputsEXT") return "mgl_SetMeshOutputs(" + a(0) + ", " + a(1) + ")";
    if (n == "barrier") {
        if (stage_ == Stage::TessControl) return "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)";
        if (stage_ == Stage::Compute) return "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device | mem_flags::mem_texture)";
        if (stage_ == Stage::Task) return "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device | mem_flags::mem_texture | mem_flags::mem_object_data)";
        if (stage_ == Stage::Mesh) return "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device | mem_flags::mem_texture)";
        return "((void)0)";
    }
    if (n == "memoryBarrier" || n == "memoryBarrierBuffer" || n == "memoryBarrierImage" || n == "memoryBarrierAtomicCounter" ||
        n == "memoryBarrierShared" || n == "groupMemoryBarrier") {
        std::string flags = n == "memoryBarrierShared" ? "mem_flags::mem_threadgroup"
                          : n == "memoryBarrierImage" ? "mem_flags::mem_texture"
                          : n == "memoryBarrier" || n == "groupMemoryBarrier" ? "mem_flags::mem_device | mem_flags::mem_threadgroup | mem_flags::mem_texture"
                          : "mem_flags::mem_device";
        bool workgroup = stage_ == Stage::Compute || stage_ == Stage::Task || stage_ == Stage::Mesh;
        if (!workgroup && n == "memoryBarrierShared") return "((void)0)";
        if (!workgroup) flags = "mem_flags::mem_device | mem_flags::mem_texture";
        return "atomic_thread_fence(" + flags + ", memory_order_seq_cst)";
    }
    if (n.compare(0, 13, "atomicCounter") == 0) {
        const std::string n = e->fn->name.ends_with("ARB") ? e->fn->name.substr(0, e->fn->name.size() - 3) : e->fn->name;
        std::string pre;
        std::string p = atomicPtr(A[0], pre);
        if (n == "atomicCounterIncrement") return fsrAtomic("atomic_fetch_add_explicit(" + p + ", 1u, memory_order_relaxed)", "uint");
        if (n == "atomicCounterDecrement") return fsrAtomic("(atomic_fetch_sub_explicit(" + p + ", 1u, memory_order_relaxed) - 1u)", "uint");
        if (n == "atomicCounter") return "atomic_load_explicit(" + p + ", memory_order_relaxed)";
        static const std::map<std::string, std::string> ops = {
            {"atomicCounterAdd", "atomic_fetch_add_explicit"}, {"atomicCounterSubtract", "atomic_fetch_sub_explicit"},
            {"atomicCounterMin", "atomic_fetch_min_explicit"}, {"atomicCounterMax", "atomic_fetch_max_explicit"},
            {"atomicCounterAnd", "atomic_fetch_and_explicit"}, {"atomicCounterOr", "atomic_fetch_or_explicit"},
            {"atomicCounterXor", "atomic_fetch_xor_explicit"}, {"atomicCounterExchange", "atomic_exchange_explicit"}};
        if (n == "atomicCounterCompSwap") return fsrAtomic("mgl_atomic_cas(" + p + ", " + a(1) + ", " + a(2) + ")", "uint");
        return fsrAtomic(ops.at(n) + "(" + p + ", " + a(1) + ", memory_order_relaxed)", "uint");
    }
    if (n.compare(0, 6, "atomic") == 0) {
        std::string pre;
        std::string p = atomicPtr(A[0], pre);
        static const std::map<std::string, std::string> ops = {
            {"atomicAdd", "atomic_fetch_add_explicit"}, {"atomicMin", "atomic_fetch_min_explicit"},
            {"atomicMax", "atomic_fetch_max_explicit"}, {"atomicAnd", "atomic_fetch_and_explicit"},
            {"atomicOr", "atomic_fetch_or_explicit"},   {"atomicXor", "atomic_fetch_xor_explicit"},
            {"atomicExchange", "atomic_exchange_explicit"}};
        if (n == "atomicCompSwap") return fsrAtomic("mgl_atomic_cas(" + p + ", " + a(1) + ", " + a(2) + ")", mt(rt));
        return fsrAtomic(ops.at(n) + "(" + p + ", " + a(1) + ", memory_order_relaxed)", mt(rt));
    }
    if (n == "ftransform") {
        auto it = P->defaultOffsets.find("gl_ModelViewProjectionMatrix");
        if (it == P->defaultOffsets.end()) fail("internal: ftransform without gl_ModelViewProjectionMatrix");
        Type m4 = Type::matrix(BT::Float, 4, 4);
        return "(" + loaderFor(m4, computeLayout(m4, Packing::Std430, false)) + "(A->s" + std::to_string(P->defaultSlot) + ", " +
               std::to_string(it->second) + "u) * bi_gl_Vertex)";
    }
    if (n == "EmitVertex") return "mgl_EmitVertex(0)";
    if (n == "EndPrimitive") return "mgl_EndPrimitive(0)";
    if (n == "EmitStreamVertex") return "mgl_EmitVertex(int(" + a(0) + "))";
    if (n == "EndStreamPrimitive") return "mgl_EndPrimitive(int(" + a(0) + "))";
    fail("builtin function '" + n + "' is not supported yet");
}

// KHR_shader_subgroup: SIMD-group functions (prelude mgl_sg_*; doubles are ulong bit patterns, mgl_sgd_*).
std::string Emitter::subgroupFn(const Expr* e) {
    const std::string n = e->fn->name.substr(8);
    const auto& A = e->args;
    auto a = [&](size_t i) { return ex(A[i]); };
    auto lane = [&]() {
        sgLane_ = true;
        return std::string("mgl_sgl");
    };
    if (n == "Barrier") {
        bool tg = stage_ != Stage::Vertex && stage_ != Stage::Fragment;  // the other stages run in kernels / mesh functions
        return std::string("simdgroup_barrier(mem_flags::mem_device") + (tg ? " | mem_flags::mem_threadgroup" : "") + " | mem_flags::mem_texture)";
    }
    if (n.compare(0, 13, "MemoryBarrier") == 0) {
        std::string k = n.substr(13);
        std::string flags = k == "Shared" ? "mem_flags::mem_threadgroup"
                          : k == "Image" ? "mem_flags::mem_texture"
                          : k == "Buffer" ? "mem_flags::mem_device"
                          : "mem_flags::mem_device | mem_flags::mem_threadgroup | mem_flags::mem_texture";
        if (stage_ != Stage::Compute && k == "") flags = "mem_flags::mem_device | mem_flags::mem_texture";
        return "atomic_thread_fence(" + flags + ", memory_order_seq_cst, thread_scope_simdgroup)";
    }
    if (n == "Elect") return "(" + lane() + " == ctz(mgl_sg_mask()))";
    if (n == "All") return "simd_all(mgl_sg_k(" + a(0) + "))";
    if (n == "Any") return "simd_any(mgl_sg_k(" + a(0) + "))";
    if (n == "Ballot") return "mgl_sg_ballot(" + a(0) + ")";
    if (n == "InverseBallot") return "mgl_sg_bit(" + a(0) + ", " + lane() + ")";
    if (n == "BallotBitExtract") return "mgl_sg_bit(" + a(0) + ", " + a(1) + ")";
    if (n == "BallotBitCount") return "popcount(" + a(0) + ".x)";
    if (n == "BallotInclusiveBitCount") return "popcount(" + a(0) + ".x & (0xffffffffu >> (31u - " + lane() + ")))";
    if (n == "BallotExclusiveBitCount") return "popcount(" + a(0) + ".x & ((1u << " + lane() + ") - 1u))";
    if (n == "BallotFindLSB") return "ctz(" + a(0) + ".x)";
    if (n == "BallotFindMSB") return "(31u - clz(" + a(0) + ".x))";
    const Type& t = A[0]->type;
    bool dbl = t.base == BT::Double;
    if (n == "AllEqual") return std::string(dbl ? "mgl_sgd_alleq(" : "mgl_sg_alleq(") + a(0) + ")";
    // permutations: read the value of another lane
    auto from = [&](const std::string& src) { return "mgl_sg_shfl(" + a(0) + ", " + src + ")"; };
    if (n == "Broadcast" || n == "Shuffle") return from(a(1));
    if (n == "BroadcastFirst") return "mgl_sg_first(" + a(0) + ")";
    if (n == "ShuffleXor") return from("(" + lane() + " ^ " + a(1) + ")");
    if (n == "ShuffleUp") return from("(" + lane() + " - " + a(1) + ")");
    if (n == "ShuffleDown") return from("(" + lane() + " + " + a(1) + ")");
    if (fsr_ && n.compare(0, 4, "Quad") == 0) {
        // coarse shading: the quad is the block of coarse fragments (mgl_fsr_setup)
        if (n == "QuadBroadcast") return from("mgl_fsr_lane(uint(" + a(1) + "), " + lane() + ")");
        std::string x = n == "QuadSwapHorizontal" ? "1u" : n == "QuadSwapVertical" ? "2u" : "3u";
        return from("mgl_fsr_lane(mgl_bp ^ " + x + ", " + lane() + ")");
    }
    if (n == "QuadBroadcast") return from("((" + lane() + " & ~3u) | (" + a(1) + " & 3u))");
    if (n == "QuadSwapHorizontal") return from("(" + lane() + " ^ 1u)");
    if (n == "QuadSwapVertical") return from("(" + lane() + " ^ 2u)");
    if (n == "QuadSwapDiagonal") return from("(" + lane() + " ^ 3u)");
    if (n == "PartitionNV") return std::string(dbl ? "mgl_sgd_part(" : "mgl_sg_part(") + a(0) + ")";
    // arithmetic
    int kind = 0;  // 0 reduce, 1 inclusive, 2 exclusive, 3 clustered
    std::string op = n;
    bool part = op.compare(0, 11, "Partitioned") == 0;  // NV_shader_subgroup_partitioned: within the lanes of a ballot
    if (part) op = op.substr(11, op.size() - 13);
    if (op.compare(0, 9, "Inclusive") == 0) kind = 1, op = op.substr(9);
    else if (op.compare(0, 9, "Exclusive") == 0) kind = 2, op = op.substr(9);
    else if (op.compare(0, 9, "Clustered") == 0) kind = 3, op = op.substr(9);
    static const std::map<std::string, std::string> ops = {{"Add", "add"}, {"Mul", "mul"}, {"Min", "min"}, {"Max", "max"},
                                                           {"And", "and"}, {"Or", "or"}, {"Xor", "xor"}};
    auto it = ops.find(op);
    if (it == ops.end()) fail("builtin function 'subgroup" + n + "' is not supported yet");
    const std::string& o = it->second;
    bool boolean = t.base == BT::Bool;
    std::string v = a(0);
    if (boolean) v = vecName(BT::UInt, t.vec) + "(" + v + ")";
    std::string r;
    if (part) r = "mgl_sg_pred<" + std::string(dbl ? "mgl_sgd_" : "mgl_sg_") + o + ">(" + v + ", " + lane() + ", " + a(1) + ", " +
                  std::to_string(kind) + ")";
    // native reductions and scans (operand through mgl_sg_k, see the prelude)
    else if (!dbl && kind == 0 && o != "add" && o != "mul") r = "simd_" + o + "(mgl_sg_k(" + v + "))";
    else if (!dbl && kind == 0) r = std::string(o == "add" ? "simd_sum(" : "simd_product(") + "mgl_sg_k(" + v + "))";
    else if (!dbl && kind != 3 && (o == "add" || o == "mul"))
        r = std::string("simd_prefix_") + (kind == 1 ? "inclusive_" : "exclusive_") + (o == "add" ? "sum(" : "product(") + "mgl_sg_k(" + v + "))";
    else {
        std::string O = (dbl ? "mgl_sgd_" : "mgl_sg_") + o;
        if (kind == 1 || kind == 2) r = "mgl_sg_scan<" + O + ">(" + v + ", " + lane() + ", " + (kind == 1 ? "true" : "false") + ")";
        else r = "mgl_sg_red<" + O + ">(" + v + ", " + lane() + ", " + (kind == 3 ? "uint(" + a(1) + ")" : "32u") + ")";
    }
    return boolean ? "(" + r + " != 0u)" : r;
}

std::string Emitter::builtinF64(const Expr* e) {
    const std::string& n = e->fn->name;
    const auto& A = e->args;
    const Type& rt = e->type;
    auto a = [&](size_t i) { return ex(A[i]); };
    auto bc = [&](size_t i) {
        std::string s = ex(A[i]);
        if (rt.isVector() && A[i]->type.isScalar()) return vecName(A[i]->type.base, rt.vec) + "(" + s + ")";
        return s;
    };
    auto call = [&](const std::string& f, bool broadcast) {
        std::string r = f + "(";
        for (size_t i = 0; i < A.size(); i++) r += (i ? ", " : "") + (broadcast ? bc(i) : a(i));
        return r + ")";
    };
    static const std::set<std::string> direct = {"abs", "sign", "floor", "ceil", "trunc", "round", "roundEven", "fract", "sqrt",
                                                 "inversesqrt", "isnan", "isinf", "dot", "length", "distance", "normalize",
                                                 "cross", "faceforward", "reflect", "refract", "fma"};
    if (direct.count(n)) return call("mgl_f64_" + n, false);
    if (n == "mod" || n == "min" || n == "max" || n == "clamp" || n == "step" || n == "smoothstep") return call("mgl_f64_" + n, true);
    if (n == "mix") {
        if (A[2]->type.base == BT::Bool) return "select(" + a(0) + ", " + a(1) + ", " + a(2) + ")";
        return call("mgl_f64_mix", true);
    }
    if (n == "frexp" || n == "modf" || n == "ldexp") {
        const Builtin* bi = e->fn->builtin;
        return withOuts("mgl_f64_" + n, e, bi->paramOut, bi->params, rt, [&](size_t, const Expr* x) { return ex(x); });
    }
    static const std::map<std::string, std::string> rel = {{"lessThan", "lt"}, {"lessThanEqual", "le"}, {"greaterThan", "gt"},
                                                           {"greaterThanEqual", "ge"}, {"equal", "eq"}, {"notEqual", "ne"}};
    if (auto it = rel.find(n); it != rel.end()) return "mgl_f64_" + it->second + "(" + a(0) + ", " + a(1) + ")";
    if (n == "packDouble2x32") return "mgl_f64_pack2x32(" + a(0) + ")";
    if (n == "unpackDouble2x32") return "mgl_f64_unpack2x32(" + a(0) + ")";
    if (n == "transpose") return "mgl_dmat_transpose(" + a(0) + ")";
    if (n == "determinant") return "mgl_dmat_det(" + a(0) + ")";
    if (n == "inverse") return "mgl_dmat_inverse(" + a(0) + ")";
    if (n == "outerProduct") return "mgl_dmat_outer(" + a(0) + ", " + a(1) + ")";
    if (n == "matrixCompMult") return "mgl_dmat_mcm(" + a(0) + ", " + a(1) + ")";
    if (n == "uaddCarry" || n == "any" || n == "all") return call(n, false);
    fail("builtin '" + n + "' is not supported for double arguments");
}

// Legacy texture function names -> (modern name, legacy vec4 shadow result)
static std::pair<std::string, bool> canonicalTexName(const std::string& n) {
    auto starts = [&](size_t at, const char* p) { return n.compare(at, strlen(p), p) == 0; };
    const bool shadow = starts(0, "shadow");
    std::string base = shadow ? "shadow" : starts(0, "texelFetch") ? "texelFetch" : starts(0, "textureSize") ? "textureSize" : "texture";
    for (const char* dim : {"1DArray", "2DArray", "2DRect", "1D", "2D", "3D", "Cube", "Buffer"}) {  // longest first
        if (!starts(base.size(), dim)) continue;
        std::string rest = n.substr(base.size() + strlen(dim));
        if (rest.size() > 3 && (rest.ends_with("ARB") || rest.ends_with("EXT")) && !rest.ends_with("ClampARB")) rest.resize(rest.size() - 3);
        return {(shadow ? "texture" : base) + rest, shadow};
    }
    return {n, false};
}

std::string Emitter::textureFn(const Expr* e, const std::string& rawName) {
    auto [name, legacyShadow] = canonicalTexName(rawName);
    // ARB_sparse_texture_clamp: texture*ClampARB is the base lookup with a minimum LOD argument
    // after the regular ones.
    const bool lodClamp = name.size() > 8 && name.compare(name.size() - 8, 8, "ClampARB") == 0;
    if (lodClamp) name.resize(name.size() - 8);
    const auto& A = e->args;
    const Type T = A[0]->type.stripArrays();
    std::string pre, handle;
    auto [tex, smp] = texRef(A[0], false, T.ms ? &handle : nullptr, &pre);
    // GL_TEXTURE_LOD_BIAS of the bound sampler: Metal sampler states carry no bias (combining a
    // sampler lodBias with bias() loses LOD precision on Apple GPUs), so lookups add it here.
    const std::string biasPair = texBias_;
    const std::string texBias = texBias_.empty() ? std::string("0.0f") : texBias_ + ".x";
    const bool sh = T.shadow, arr = T.arrayed, rect = T.dim == Dim::Rect;
    const Dim dim = T.dim;
    auto finish = [&](std::string r) {
        if (legacyShadow) {
            std::string v = bind(r, "float", pre);
            r = "float4(" + v + ", " + v + ", " + v + ", 1.0f)";
        }
        return pre.empty() ? r : "(" + pre + r + ")";
    };
    auto lodArg = [&](size_t i) { return "uint(" + ex(A[i]) + ")"; };

    if (T.ms) {
        const int msN = msArraySamples();  // emulated multisample storage: slice = layer * msN + sample
        const bool dynamicMS = !handle.empty();
        Type dataType = T;
        dataType.ms = false;
        dataType.arrayed = true;
        const std::string arrayTex = dynamicMS ? "mgl_handle<" + texType(dataType, 0) + ">(" + handle + ").tex" : tex;
        const std::string count = dynamicMS ? texSamples_ + ".x" : std::to_string(msN) + "u";
        auto selectMS = [&](const std::string& slices, const std::string& native) {
            return finish(dynamicMS ? "(" + count + " != 0u ? " + slices + " : " + native + ")" : msN ? slices : native);
        };
        if (name == "textureSize") {
            auto size = [&](const std::string& t, bool emulated) {
                std::string wh = t + ".get_width(), " + t + ".get_height()";
                if (!arr) return "int2(" + wh + ")";
                std::string layers = t + ".get_array_size()";
                if (emulated) layers += " / max(" + count + ", 1u)";
                return "int3(" + wh + ", " + layers + ")";
            };
            return selectMS(size(arrayTex, true), size(tex, false));
        }
        if (name == "textureSamples") return selectMS("int(" + count + ")", "int(" + tex + ".get_num_samples())");
        if (name != "texelFetch" || A.size() != 3) fail("unsupported multisample lookup " + name);
        std::string P = ex(A[1]);
        std::string sample = bind("uint(" + ex(A[2]) + ")", "uint", pre);
        P = bind(P, arr ? "int3" : "int2", pre);
        std::string xy = "uint2(" + P + (arr ? ".xy), " : "), ");
        std::string layer = "uint(" + P + ".z)";
        std::string slice = arr ? layer + " * " + count + " + " + sample : sample;
        // Native multisample textures are always fully resident.
        std::string native = tex + ".read(" + xy + (arr ? layer + ", " : "") + sample + ")";
        return selectMS(texCall(arrayTex, "read", xy + slice), native);
    }
    if (name == "textureSize") {
        std::string lod = (A.size() > 1) ? bind(lodArg(1), "uint", pre) : "";
        std::string w = tex + ".get_width(" + lod + ")", h = tex + ".get_height(" + lod + ")";
        std::string r;
        if (dim == Dim::Buffer) r = "int(" + tex + ".get_width())";
        else if (dim == Dim::D1) r = arr ? "int2(" + w + ", " + tex + ".get_array_size())" : "int(" + w + ")";
        else if (dim == Dim::D3) r = "int3(" + w + ", " + h + ", " + tex + ".get_depth(" + lod + "))";
        else r = arr ? "int3(" + w + ", " + h + ", " + tex + ".get_array_size())" : "int2(" + w + ", " + h + ")";
        return finish(r);
    }
    if (name == "textureQueryLevels") return finish("int(" + tex + ".get_num_mip_levels())");
    if (name == "texelFetch" || name == "texelFetchOffset") {
        std::string P = ex(A[1]);
        bool off = name == "texelFetchOffset";
        if (off) {
            // Arrayed textures: the offset applies to the coordinates, not the layer.
            const Type& Pt = A[1]->type;
            int pn = Pt.isScalar() ? 1 : Pt.vec;
            const Type& Ot = A.back()->type;
            int on = Ot.isScalar() ? 1 : Ot.vec;
            std::string o = ex(A.back());
            if (on < pn) {
                o = vecName(BT::Int, pn) + "(" + o;
                for (int i = on; i < pn; i++) o += ", 0";
                o += ")";
            }
            P = "(" + P + " + " + o + ")";
        }
        std::string r;
        // Out-of-range texel coordinates or levels read as zero (as robust GL implementations
        // do; Metal's read() is undefined there). Casting to uint folds the < 0 test in. GL leaves
        // these reads undefined without robust access, so only robust contexts and
        // METALGLDRV_STRICT pay for the size queries.
        const bool robust = this->P->robustTexelFetch;
        if (dim == Dim::Buffer) {
            P = bind(P, "int", pre);
            r = tex + ".read(uint(" + P + "))";
            if (!robust) return finish(r);
            return finish("(uint(" + P + ") < " + tex + ".get_width() ? " + r + " : decltype(" + r + ")(0))");
        }
        bool hasLod = !(dim == Dim::Rect || A.size() < 3 || (off && A.size() < 4));
        std::string L = hasLod ? bind("uint(" + ex(A[2]) + ")", "uint", pre) : "0u";
        std::string lod = hasLod ? ", " + L : "";
        std::string inb;
        if (dim == Dim::D1) {
            if (arr) {
                P = bind(P, "int2", pre);
                r = texCall(tex, "read", "uint2(uint(" + P + ".x), 0u), uint(" + P + ".y)" + lod);
                inb = "uint(" + P + ".x) < " + tex + ".get_width(" + L + ") && uint(" + P + ".y) < " + tex + ".get_array_size()";
            } else {
                P = bind(P, "int", pre);
                r = texCall(tex, "read", "uint2(uint(" + P + "), 0u)" + lod);
                inb = "uint(" + P + ") < " + tex + ".get_width(" + L + ")";
            }
        } else if (dim == Dim::D3) {
            P = bind(P, "int3", pre);
            r = texCall(tex, "read", "uint3(" + P + ")" + lod);
            inb = "all(uint3(" + P + ") < uint3(" + tex + ".get_width(" + L + "), " + tex + ".get_height(" + L + "), " + tex + ".get_depth(" + L + ")))";
        } else if (arr) {
            P = bind(P, "int3", pre);
            r = texCall(tex, "read", "uint2(" + P + ".xy), uint(" + P + ".z)" + lod);
            inb = "all(uint3(" + P + ") < uint3(" + tex + ".get_width(" + L + "), " + tex + ".get_height(" + L + "), " + tex + ".get_array_size()))";
        } else {
            P = bind(P, "int2", pre);
            r = texCall(tex, "read", "uint2(" + P + ")" + lod);
            inb = "all(uint2(" + P + ") < uint2(" + tex + ".get_width(" + L + "), " + tex + ".get_height(" + L + ")))";
        }
        if (!robust) return finish(r);
        if (hasLod) inb = L + " < " + tex + ".get_num_mip_levels() && " + inb;
        return finish("(" + inb + " ? " + r + " : decltype(" + r + ")(0))");
    }
    // --- sampling functions ---
    bool proj = name.find("Proj") != std::string::npos;
    bool isLod = name.find("Lod") != std::string::npos;
    bool isGrad = name.find("Grad") != std::string::npos;
    bool isOffset = name.find("Offset") != std::string::npos;
    bool isGather = name.find("Gather") != std::string::npos;
    bool isQueryLod = name == "textureQueryLod" || name == "textureQueryLOD";
    const Type& Pt = A[1]->type;
    int pn = Pt.isScalar() ? 1 : Pt.vec;
    std::string P = bind(ex(A[1]), mt(Pt), pre);
    auto comp = [&](int i) { return pn == 1 ? P : P + "." + kSwz[i]; };
    std::string q = proj ? comp(pn - 1) : "";
    auto div = [&](const std::string& s) { return proj ? "(" + s + " / " + q + ")" : s; };
    std::string coord, layer, ref;
    switch (dim) {
        case Dim::D1:
            coord = "float2(" + div(comp(0)) + ", 0.5f)";
            if (arr) layer = comp(1);
            if (sh) ref = arr ? comp(2) : div(comp(2));
            break;
        case Dim::D2:
        case Dim::Rect:
            coord = div(pn == 2 && !proj ? P : P + ".xy");
            if (arr) layer = comp(2);
            if (sh) ref = arr ? comp(3) : div(comp(2));
            break;
        case Dim::D3:
            coord = div(P + ".xyz");
            break;
        case Dim::Cube:
            coord = P + ".xyz";
            if (arr) layer = comp(3);
            if (sh && !arr) ref = comp(3);
            break;
        default: fail("unsupported sampler for " + rawName);
    }
    if (isQueryLod) {
        coord = dim == Dim::D1 ? "float2(" + comp(0) + ", 0.5f)" : (dim == Dim::D2 || dim == Dim::Rect) ? (pn == 2 ? P : P + ".xy") : P + ".xyz";
        std::string c = bind(coord, (dim == Dim::D3 || dim == Dim::Cube) ? "float3" : "float2", pre);
        if (fsr_) return finish("mgl_qlod(" + tex + ", " + smp + ", " + c + ")");  // coarse shading: LOD from the coarse neighbours
        return finish("float2(" + tex + ".calculate_clamped_lod(" + smp + ", " + c + "), " + tex + ".calculate_unclamped_lod(" + smp + ", " + c + "))");
    }
    if (rect) coord = "(" + coord + " / float2(" + tex + ".get_width(), " + tex + ".get_height()))";
    if (!layer.empty()) layer = "uint(max(rint(" + layer + "), 0.0f))";
    size_t ai = 2;
    if (sh && dim == Dim::Cube && arr && !isGather) ref = ex(A[ai++]);
    if (isGather) {
        // textureGather(s, P [, refZ | comp]) / textureGatherOffset(s, P, [refZ,] offset [, comp])
        // Integer textures with an emulated border color check each gathered texel.
        const std::string border = !sh && (T.sampled == BT::Int || T.sampled == BT::UInt) && dim != Dim::Cube ? texBorder_ : "";
        if (!border.empty()) coord = bind(coord, "float2", pre);
        auto withBorder = [&](const std::string& g, const std::string& c, const std::string& off, int comp) {
            if (border.empty()) return g;
            return "mgl_int_border_gather(" + g + ", " + c + ", int2(" + tex + ".get_width(), " + tex + ".get_height()), " + off + ", " +
                   std::to_string(comp) + ", " + border + ")";
        };
        std::string refZ;
        if (sh) refZ = ex(A[ai++]);
        std::string offset;
        // Metal's gather offsets are limited to [-8, 7] (GL allows MIN/MAX_PROGRAM_TEXTURE_GATHER_OFFSET
        // = [-32, 31]): other offsets shift the coordinate by whole texels instead.
        auto inMetalRange = [](int64_t v) { return v >= -8 && v <= 7; };
        auto shifted = [&](const std::string& off) {
            return "(" + coord + " + float2(" + off + ") / float2(" + tex + ".get_width(), " + tex + ".get_height()))";
        };
        if (isOffset) {
            if (name == "textureGatherOffsets") {
                // each result texel k is texel i0j0 (.w) of the footprint selected by offsets[k]
                const Expr* offs = A[ai++];
                if (!offs->cv) fail("textureGatherOffsets offsets must be a constant expression");
                int compIdx2 = 0;
                if (!sh && ai < A.size()) {
                    if (!A[ai]->cv) fail("textureGather component must be a constant expression");
                    compIdx2 = (int)A[ai]->cv->c[0].i;
                }
                std::string r = "float4(";
                if (T.sampled == BT::Int) r = "int4(";
                if (T.sampled == BT::UInt) r = "uint4(";
                for (int k = 0; k < 4; k++) {
                    int64_t offX = offs->cv->c[2 * k].i, offY = offs->cv->c[2 * k + 1].i;
                    std::string o2 = "int2(" + std::to_string((int)offX) + ", " + std::to_string((int)offY) + ")";
                    bool direct = inMetalRange(offX) && inMetalRange(offY);
                    std::string args = smp + ", " + (direct ? coord : shifted(o2));
                    if (!layer.empty()) args += ", " + layer;
                    if (sh) args += ", " + ex(A[2]);
                    args += ", " + (direct ? o2 : std::string("int2(0)"));
                    if (!sh) args += std::string(", component::") + kSwz[compIdx2];
                    std::string g = texCall(tex, sh ? "gather_compare" : "gather", args);
                    r += (k ? ", " : "") + withBorder(g, direct ? coord : shifted(o2), direct ? o2 : std::string("int2(0)"), compIdx2) + ".w";
                }
                return finish(r + ")");
            }
            const Expr* oe = A[ai++];
            offset = ex(oe);
            bool direct = oe->cv && oe->cv->c.size() >= 2 && inMetalRange(oe->cv->c[0].i) && inMetalRange(oe->cv->c[1].i);
            if (!direct && dim != Dim::Cube) {
                coord = shifted(bind(offset, "int2", pre));
                offset.clear();
            }
        }
        int compIdx = 0;
        if (!sh && ai < A.size()) {
            if (!A[ai]->cv) fail("textureGather component must be a constant expression");
            compIdx = (int)A[ai]->cv->c[0].i;
        }
        std::string args = smp + ", " + coord;
        if (!layer.empty()) args += ", " + layer;
        if (sh) args += ", " + refZ;
        if (dim != Dim::Cube) args += ", " + (offset.empty() ? std::string("int2(0)") : offset);
        if (!sh) args += std::string(", component::") + kSwz[compIdx];
        return finish(withBorder(texCall(tex, sh ? "gather_compare" : "gather", args), coord,
                                 offset.empty() ? std::string("int2(0)") : offset, compIdx));
    }
    // Capture each expression once. The ordinary lookup and the reduction
    // are two branches of a uniform conditional in the reduction variant.
    bool reduce = K.softwareReduction && !sh && T.sampled == BT::Float && !biasPair.empty() && sparseRes_.empty();
    std::string reductionLod;
    auto vec3 = [&](std::string x, bool pos) {
        if (dim == Dim::D3 || dim == Dim::Cube) return "float3(" + x + ")";
        return "float3(float2(" + x + "), " + (pos ? "0.5f)" : "0.f)");
    };
    const std::string cube = dim == Dim::Cube ? "true" : "false";
    std::string options, offset, shadowBias;
    bool fragment = stage_ == Stage::Fragment;
    std::string ct = (dim == Dim::D3 || dim == Dim::Cube) ? "float3" : "float2";
    std::string gradFn = dim == Dim::D3 ? "gradient3d" : dim == Dim::Cube ? "gradientcube" : "gradient2d";
    std::string cubeLevel = "0.0f";  // level whose size bounds non-seamless cube lookups
    if (isLod) {
        std::string l = "(" + ex(A[ai++]) + ") + " + texBias;
        if (dim == Dim::Cube && !texBias_.empty()) l = cubeLevel = bind(l, "float", pre);
        if (reduce) reductionLod = l;
        options = "level(" + l + ")";
    }
    else if (isGrad) {
        // scaling the gradients by 2^bias raises the LOD by exactly bias
        std::string sc = bind("exp2(" + texBias + ")", "float", pre);
        std::string dx = "(" + ex(A[ai++]) + ") * " + sc, dy = "(" + ex(A[ai++]) + ") * " + sc;
        if (reduce) {
            std::string gc = dim == Dim::D1 ? "float" : ct;
            dx = bind(dx, gc, pre);
            dy = bind(dy, gc, pre);
            if (dim == Dim::D1) { dx = "float2(" + dx + ",0.f)"; dy = "float2(" + dy + ",0.f)"; }
            reductionLod = "mgl_reduce_grad(" + tex + ", " + vec3(coord, true) + ", " + vec3(dx, false) + ", " + vec3(dy, false) + ", " + cube + ")";
        }
        if (dim == Dim::D1 && !reduce) options = "gradient2d(float2(" + dx + ", 0.0f), float2(" + dy + ", 0.0f))";
        else if (dim == Dim::D3) options = "gradient3d(" + dx + ", " + dy + ")";
        else if (dim == Dim::Cube) options = "gradientcube(" + dx + ", " + dy + ")";
        else options = "gradient2d(" + dx + ", " + dy + ")";
    }
    if (isOffset) {
        std::string o = ex(A[ai++]);
        offset = dim == Dim::D1 ? "int2(" + o + ", 0)" : o;
    }
    std::string minLod;
    if (lodClamp) minLod = bind("float(" + ex(A[ai++]) + ")", "float", pre);
    if (!isLod && !isGrad) {
        std::string b = texBias;
        if (ai < A.size()) b = "(" + ex(A[ai++]) + ") + " + texBias;
        if (reduce) {
            b = bind(b, "float", pre);
            reductionLod = fragment ? tex + ".calculate_unclamped_lod(" + smp + ", " + coord + ") + " + b : b;
        }
        if (!fragment) {
            options = "level(" + (minLod.empty() ? b : "max(" + b + ", " + minLod + ")") + ")";  // implicit LOD is 0 outside fragment shaders
            minLod.clear();
        } else if (fsr_) {
            // Coarse shading: the implicit derivatives are the differences to the neighbouring coarse
            // fragments (EXT_fragment_shading_rate scales the LOD by the fragment size); 2^bias scales them.
            coord = bind(coord, ct, pre);
            std::string sc = bind("exp2(" + b + ")", "float", pre);
            options = gradFn + "(mgl_gdx(" + coord + ") * " + sc + ", mgl_gdy(" + coord + ") * " + sc + ")";
        } else if (!sh) {
            options = "bias(" + b + ")";
        } else {
            // sample_compare has no bias(): with a nonzero bias, scale the implicit derivatives.
            // The bias is uniform for the draw, so the branch is coherent and bias 0 (nearly every
            // app) pays nothing.
            coord = bind(coord, ct, pre);
            shadowBias = bind(b, "float", pre);
            options = gradFn + "(dfdx(" + coord + ") * exp2(" + shadowBias + "), dfdy(" + coord + ") * exp2(" + shadowBias + "))";
        }
    }
    std::string reduction;
    if (reduce) {
        if (!minLod.empty()) reductionLod = "max(" + reductionLod + ", " + minLod + ")";
        std::string flags = "as_type<uint>(" + biasPair + ".y)";
        reduction = "((" + flags + " & (1u << 30)) ? mgl_reduce(" + tex + ", " + smp + ", " + vec3(coord, true) +
                    ", " + (layer.empty() ? "0u" : layer) + ", " + reductionLod + ", " +
                    (offset.empty() ? "float3(0)" : vec3(offset, false)) + ", " + flags + ", " + cube + ") : ";
    }
    if (dim == Dim::Cube && !biasPair.empty())
        coord = "mgl_cube_noseam(" + coord + ", float(" + tex + ".get_width(uint(max(" + cubeLevel + ", 0.0f)))), " + biasPair + ".y)";
    std::string args = smp + ", " + coord;
    if (!layer.empty()) args += ", " + layer;
    if (sh) args += ", " + ref;
    const std::string clampOpt = minLod.empty() ? "" : ", min_lod_clamp(" + minLod + ")";
    std::string plainArgs = args + clampOpt + (offset.empty() ? "" : ", " + offset);
    if (!options.empty()) args += ", " + options;
    args += clampOpt;
    if (!offset.empty()) args += ", " + offset;
    if (shadowBias.empty() && !sh && (T.sampled == BT::Int || T.sampled == BT::UInt) && dim != Dim::Cube) {
        std::string br = texBorder_;
        if (!br.empty()) {
            // Integer textures with GL_CLAMP_TO_BORDER: Metal can only return black/white.
            std::string c = bind(coord, dim == Dim::D3 ? "float3" : "float2", pre);
            args = smp + ", " + c + args.substr(smp.size() + 2 + coord.size());
            return finish("mgl_int_border(" + texCall(tex, "sample", args) + ", " + c + ", " + br + ")");
        }
    }
    if (!shadowBias.empty())
        return finish("(" + shadowBias + " == 0.0f ? " + texCall(tex, "sample_compare", plainArgs) + " : " + texCall(tex, "sample_compare", args) + ")");
    std::string sampled = texCall(tex, sh ? "sample_compare" : "sample", args);
    return finish(reduce ? reduction + sampled + ")" : sampled);
}

// ARB_sparse_texture2 lookups: the base lookup without the out texel argument, made with the
// sparse_* texture functions; returns the residency code (0 = resident, see sparseTexelsResidentARB).
std::string Emitter::sparseFn(const Expr* e, const std::string& n) {
    const auto& A = e->args;
    if (n == "sparseTexelsResidentARB") return "(" + ex(A[0]) + " == 0)";
    const Builtin* bi = e->fn->builtin;
    size_t outIdx = 0;
    while (outIdx < bi->paramOut.size() && !bi->paramOut[outIdx]) outIdx++;
    if (outIdx >= A.size()) fail("internal: sparse lookup '" + n + "' without a texel argument");
    // sparseTextureLodARB -> textureLod, sparseTextureClampARB -> textureClampARB
    std::string base = n.substr(6);
    base[0] = (char)tolower(base[0]);
    if (base.compare(base.size() - 8, 8, "ClampARB") != 0) base.resize(base.size() - 3);
    Expr call = *e;
    call.args.erase(call.args.begin() + outIdx);
    std::string res = newTempS("bool");
    sparseRes_ = res;
    std::string v = base == "imageLoad" ? imageFn(&call, base) : textureFn(&call, base);
    sparseRes_.clear();
    const Expr* out = A[outIdx];
    const Type& tt = bi->params[outIdx];
    std::string t = newTemp(tt);
    std::string stored = out->type == tt ? t : mt(out->type) + "(" + t + ")";
    return "(" + res + " = true, " + t + " = " + v + ", " + storeTo(out, stored) + ", int(!" + res + "))";
}

std::string Emitter::imageFn(const Expr* e, const std::string& n) {
    const auto& A = e->args;
    const Type T = A[0]->type.stripArrays();
    bool atomicFloat = T.sampled == BT::Float && n == "imageAtomicExchange";
    std::string pre, handle;
    std::string tex = texRef(A[0], atomicFloat, &handle, &pre).first;
    const bool checkPages = !handle.empty() && T.dim != Dim::Buffer && T.dim != Dim::D1;
    const std::string descriptorSamples = texSamples_;
    // image bound to a sparse texture (VariantKey::sparseImageSlots): uncommitted texels read
    // zero and ignore stores/atomics
    const bool sparseImg = texSlot_ >= 0 && texSlot_ < 64 && ((K.sparseImageSlots >> texSlot_) & 1);
    auto finish = [&](const std::string& r) { return pre.empty() ? r : "(" + pre + r + ")"; };
    const std::string samples = T.ms ? "(" + texSamples_ + ").x" : "";
    if (n == "imageSize") {
        std::string w = tex + ".get_width()", h = tex + ".get_height()";
        std::string r;
        if (T.ms) r = T.arrayed ? "int3(" + w + ", " + h + ", int(" + tex + ".get_array_size() / max(" + samples + ", 1u)))" : "int2(" + w + ", " + h + ")";
        else if (T.dim == Dim::Buffer) r = "int(" + w + ")";
        else if (T.dim == Dim::D1) r = T.arrayed ? "int2(" + w + ", " + tex + ".get_array_size())" : "int(" + w + ")";
        else if (T.dim == Dim::D3) r = "int3(" + w + ", " + h + ", " + tex + ".get_depth())";
        else if (T.dim == Dim::Cube) r = T.arrayed ? "int3(" + w + ", " + h + ", int(" + tex + ".get_array_size()) / 6)" : "int2(" + w + ", " + h + ")";
        else r = T.arrayed ? "int3(" + w + ", " + h + ", " + tex + ".get_array_size())" : "int2(" + w + ", " + h + ")";
        return finish(r);
    }
    if (n == "imageSamples") return finish("int(" + samples + ")");
    std::string P = bind(ex(A[1]), mt(A[1]->type), pre);
    std::string coord, layer;
    bool layered = T.arrayed || T.dim == Dim::Cube;
    size_t ai = 2;
    if (T.ms) {
        // per-sample shadow: slice = layer * samples + sample
        std::string s = "uint(" + ex(A[ai++]) + ")";
        if (T.arrayed) {
            coord = "uint2(" + P + ".xy)";
            layer = "(uint(" + P + ".z) * " + samples + " + " + s + ")";
        } else {
            coord = "uint2(" + P + ")";
            layer = s;
        }
    } else switch (T.dim) {
        case Dim::D1:
            coord = T.arrayed ? "uint2(uint(" + P + ".x), 0u)" : "uint2(uint(" + P + "), 0u)";
            if (T.arrayed) layer = "uint(" + P + ".y)";
            break;
        case Dim::D2:
        case Dim::Rect:
        case Dim::Cube:
            coord = layered ? "uint2(" + P + ".xy)" : "uint2(" + P + ")";
            if (layered) layer = "uint(" + P + ".z)";
            break;
        case Dim::D3: coord = "uint3(" + P + ")"; break;
        case Dim::Buffer: coord = "uint(" + P + ")"; break;
        default: fail("bad image");
    }
    std::string loc = coord + (layer.empty() ? "" : ", " + layer);
    std::string resident;  // residency test of the texel for sparse images
    if (checkPages || (sparseImg && n != "imageLoad" && n != "imageStore")) {
        // the coordinate/layer expressions are evaluated twice: bind them
        coord = bind(coord, T.dim == Dim::D3 ? "uint3" : (T.dim == Dim::Buffer ? "uint" : "uint2"), pre);
        if (!layer.empty()) layer = bind(layer, "uint", pre);
        loc = coord + (layer.empty() ? "" : ", " + layer);
        if (checkPages) {
            // A single shader can index dense and sparse images. Only probe
            // sparse descriptors, using the view with correct tile residency.
            std::string pages = "mgl_image_pages<" + texType(T, MemReadOnly) + ">(" + handle + ")";
            resident = "(" + descriptorSamples + ".y == 0u || " + pages + ".sparse_read(" + loc + ").resident())";
        } else resident = tex + ".sparse_read(" + loc + ").resident()";
    }
    if (n == "imageLoad") {
        if (!sparseImg && !checkPages) return finish(texCall(tex, "read", loc));
        // uncommitted texels read (0, 0, 0, 1) for formats without alpha, else zero
        const Expr* root = A[0];
        while (root->kind == EK::Index) root = root->args[0];
        const std::string fmt = root->kind == EK::Var ? root->var->q.layout.format : "";
        const char* alpha1 = fmt.compare(0, 4, "rgba") == 0 || fmt.compare(0, 8, "rgb10_a2") == 0 ? "0" : "1";
        if (checkPages) {
            std::string zero = vecName(T.sampled, 4) + "(0, 0, 0, " + alpha1 + ")";
            if (!sparseRes_.empty()) resident = "(" + sparseRes_ + " = " + resident + ")";
            return finish("(" + resident + " ? " + tex + ".read(" + loc + ") : " + zero + ")");
        }
        std::string r = tex + ".sparse_read(" + loc + "), " + alpha1;
        if (sparseRes_.empty()) return finish("mgl_sparse_or0(" + r + ")");
        return finish("mgl_sparse_val0(" + r + ", " + sparseRes_ + ")");
    }
    // read_write textures need fence() so the invocation sees its own writes (GLSL guarantees this)
    const Expr* imgRoot = A[0];
    while (imgRoot->kind == EK::Index) imgRoot = imgRoot->args[0];
    uint8_t imgMem = A[0]->imageMemory();
    bool rw = !(imgMem & (MemReadOnly | MemWriteOnly));
    // a writeonly parameter may stand for a read_write image: mgl_fence() is nothing for textures that can't be read
    // A handle table is const device memory. Pass its texture by value to fence a thread-local reference.
    std::string fence = texSlot_ < 0 ? "mgl_fence(" + tex + ", 0)" : tex + ".fence()";
    if (imgRoot->kind == EK::Var && imgRoot->var->param) rw = true;
    if (n == "imageStore") {
        std::string value = ex(A[ai]);
        if (checkPages) value = bind(value, mt(A[ai]->type), pre);
        std::string w = tex + ".write(" + value + ", " + loc + ")";
        if (rw) w = "(" + w + ", " + fence + ")";
        if (checkPages) w = "(" + resident + " ? " + w + " : (void)0)";
        return finish(fsrStore(w));
    }
    std::string S = scalarName(T.sampled);
    std::string V = vecName(T.sampled, 4);
    if (T.sampled == BT::Float && !atomicFloat) fail("unsupported float image atomic");
    auto fenced = [&](std::string v) {
        v = fsrAtomic(v, S);
        if (!resident.empty()) v = "(" + resident + " ? " + v + " : " + S + "(0))";
        if (!rw) return finish(v);
        std::string t = newTempS(S);
        return finish("(" + t + " = " + v + ", " + fence + ", " + t + ")");
    };
    // Operand side effects must run even for an uncommitted destination.
    auto operand = [&](size_t i) {
        std::string v = ex(A[i]);
        return resident.empty() ? v : bind(v, mt(A[i]->type), pre);
    };
    if (atomicFloat)
        return fenced("as_type<float>(" + tex + ".atomic_exchange(" + loc + ", uint4(as_type<uint>(" + operand(ai) + "))).x)");
    if (n == "imageAtomicCompSwap") {
        if (layer.empty()) return fenced("mgl_img_cas(" + tex + ", " + coord + ", " + S + "(" + operand(ai) + "), " + S + "(" + operand(ai + 1) + "))");
        return fenced("mgl_img_cas_a(" + tex + ", " + coord + ", " + layer + ", " + S + "(" + operand(ai) + "), " + S + "(" + operand(ai + 1) + "))");
    }
    static const std::map<std::string, std::string> ops = {
        {"imageAtomicAdd", "atomic_fetch_add"}, {"imageAtomicMin", "atomic_fetch_min"}, {"imageAtomicMax", "atomic_fetch_max"},
        {"imageAtomicAnd", "atomic_fetch_and"}, {"imageAtomicOr", "atomic_fetch_or"},   {"imageAtomicXor", "atomic_fetch_xor"},
        {"imageAtomicExchange", "atomic_exchange"}};
    auto it = ops.find(n);
    if (it == ops.end()) fail("image function '" + n + "' is not supported");
    return fenced(tex + "." + it->second + "(" + loc + ", " + V + "(" + operand(ai) + ")).x");
}

// ===========================================================================
// Statements & functions
// ===========================================================================
static std::string ind(int n) { return std::string(n * 4, ' '); }

// Loop body; under coarse shading each iteration first leaves a discarded invocation (fsrExit).
void Emitter::loopBody(const Stmt* s, std::string& o, int in) {
    if (!fsr_) return block(s, o, in);
    o += "{\n" + ind(in + 1) + "if (mgl_disc) " + fsrExit() + "\n";
    if (s->kind == SK::Block)
        for (auto* b : s->body) stmt(b, o, in + 1);
    else
        stmt(s, o, in + 1);
    o += ind(in) + "}";
}

void Emitter::block(const Stmt* s, std::string& o, int in) {
    if (s->kind == SK::Block) {
        o += "{\n";
        for (auto* b : s->body) stmt(b, o, in + 1);
        o += ind(in) + "}";
    } else {
        o += "{\n";
        stmt(s, o, in + 1);
        o += ind(in) + "}";
    }
}

void Emitter::stmt(const Stmt* s, std::string& o, int in) {
    switch (s->kind) {
        case SK::Empty: return;
        case SK::Block:
            o += ind(in);
            block(s, o, in);
            o += "\n";
            return;
        case SK::Expr:
            o += ind(in) + ex(s->expr) + ";\n";
            // EmitMeshTasksEXT() terminates the task shader invocation
            if (s->expr->kind == EK::Builtin && s->expr->fn->name == "EmitMeshTasksEXT" && curFn_ && curFn_->name == "main")
                o += ind(in) + "return;\n";
            return;
        case SK::Decl:
            for (auto* v : s->vars) {
                if (v->type.isOpaque() && !(P->handleTable >= 0 && v->type.isHandle())) fail("local variables of opaque type are not supported");
                o += ind(in) + mt(v->type) + " " + varName(v);
                // GLSL leaves uninitialized locals undefined; in MSL reading one is UB that the
                // optimizer may exploit (e.g. treating a path as unreachable), so zero them.
                o += v->init ? " = " + ex(v->init) : " = {}";
                o += ";\n";
            }
            return;
        case SK::If:
            o += ind(in) + "if (" + ex(s->expr) + ") ";
            block(s->then, o, in);
            for (const Stmt* els = s->els; els;) {
                while (els->kind == SK::Block && els->body.size() == 1) els = els->body[0];
                if (els->kind != SK::If) {
                    o += " else ";
                    block(els, o, in);
                    break;
                }
                // not a block with an if in it: clang nests at most 256 brackets
                o += " else if (" + ex(els->expr) + ") ";
                block(els->then, o, in);
                els = els->els;
            }
            o += "\n";
            return;
        case SK::For: {
            o += ind(in) + "{\n";
            if (s->init) stmt(s->init, o, in + 1);
            o += ind(in + 1) + "for (; " + (s->cond ? ex(s->cond) : "") + "; " + (s->incr ? ex(s->incr) : "") + ") ";
            loopBody(s->then, o, in + 1);
            o += "\n" + ind(in) + "}\n";
            return;
        }
        case SK::While:
            o += ind(in) + "while (" + ex(s->expr) + ") ";
            loopBody(s->then, o, in);
            o += "\n";
            return;
        case SK::DoWhile:
            o += ind(in) + "do ";
            loopBody(s->then, o, in);
            o += " while (" + ex(s->expr) + ");\n";
            return;
        case SK::Switch: {
            // Declarations inside a switch are hoisted so case labels never jump past initializations.
            o += ind(in) + "{\n";
            for (auto* b : s->body)
                if (b->kind == SK::Decl)
                    for (auto* v : b->vars) o += ind(in + 1) + mt(v->type) + " " + varName(v) + " = {};\n";
            o += ind(in + 1) + "switch (" + ex(s->expr) + ") {\n";
            for (auto* b : s->body) {
                if (b->kind == SK::Decl) {
                    for (auto* v : b->vars)
                        if (v->init) o += ind(in + 2) + varName(v) + " = " + ex(v->init) + ";\n";
                    continue;
                }
                stmt(b, o, in + 2);
            }
            o += ind(in + 1) + "}\n" + ind(in) + "}\n";
            return;
        }
        case SK::Case: {
            size_t i = 0;
            o += ind(in - 1) + "case " + lit(s->expr->type, *s->expr->cv, i) + ":;\n";  // (a label can't end a block)
            return;
        }
        case SK::Default: o += ind(in - 1) + "default:;\n"; return;
        case SK::Break: o += ind(in) + "break;\n"; return;
        case SK::Continue: o += ind(in) + "continue;\n"; return;
        case SK::Return:
            if (!retWriteback_.empty()) {
                // out/inout parameters are copied back on return (GLSL value-return semantics)
                if (s->expr) {
                    o += ind(in) + "{ " + mt(curFn_->ret) + " mgl_ret = " + ex(s->expr) + "; " + retWriteback_ + "return mgl_ret; }\n";
                } else {
                    o += ind(in) + "{ " + retWriteback_ + "return; }\n";
                }
                return;
            }
            o += ind(in) + "return" + (s->expr ? " " + ex(s->expr) : "") + ";\n";
            return;
        case SK::Discard: {
            // Field-debugging bisect switch (METALGLDRV_DEBUG_NODISCARD=1): drop shader discards.
            // 1 = all; N >= 2 = only the (N-1)th discard statement of each shader.
            static const int noDiscard = getenv("METALGLDRV_DEBUG_NODISCARD") ? atoi(getenv("METALGLDRV_DEBUG_NODISCARD")) : 0;
            int k = ++discardCount_;
            if (noDiscard == 1 || (noDiscard >= 2 && k == noDiscard - 1)) return;
            // Coarse shading: the entry point discards the group when its logical invocation discarded;
            // the lane leaves main, with no further side effects.
            if (fsr_) o += ind(in) + "{ mgl_disc = true; mgl_fl = false; " + fsrExit() + " }\n";
            else o += ind(in) + "discard_fragment();\n";
            return;
        }
    }
}

std::string Emitter::subroutineDispatchers() {
    std::string out;
    std::set<std::string> done;
    for (auto* v : sc_->used) {
        if (v->type.base != BT::Subroutine || !done.insert(v->name).second) continue;
        const Function* proto = v->type.subr;
        std::string params = "uint mgl_sel", args;
        for (size_t i = 0; i < proto->params.size(); i++) {
            const Variable* p = proto->params[i];
            std::string n = "a" + std::to_string(i);
            if (p->type.isOpaque()) fail("opaque subroutine parameters are not supported");
            bool ref = p->q.storage == Storage::Out || p->q.storage == Storage::InOut;
            params += ", " + (ref ? "thread " + mt(p->type) + "& " : mt(p->type) + " ") + n;
            args += (i ? ", " : "") + n;
        }
        out += "    " + mt(proto->ret) + " mgl_sub_" + v->name + "(" + params + ") {\n        switch (mgl_sel) {\n";
        for (auto& [mangled, f] : sc_->defs) {
            if (std::find(f->subroutineTypes.begin(), f->subroutineTypes.end(), proto->name) == f->subroutineTypes.end()) continue;
            auto it = P->subroutineIndex.find({(int)stage_, f->name});
            if (it == P->subroutineIndex.end() || !fnNames_.count(f)) continue;
            std::string call = fnNames_.at(f) + "(" + args + ")";
            out += "            case " + std::to_string(it->second) + "u: " + (proto->ret.isVoid() ? call + "; return;" : "return " + call + ";") + "\n";
        }
        out += "            default: break;\n        }\n";
        if (!proto->ret.isVoid()) out += "        return " + mt(proto->ret) + "{};\n";
        out += "    }\n";
    }
    return out;
}

std::string Emitter::fnSignature(const Function* f) {
    // Image parameters take images of any access: a readonly parameter may get an image without qualifiers.
    std::string templ;
    auto image = [&](const Type& t) {
        std::string x = texType(t, 0), n = "mgl_a" + std::to_string(std::count(templ.begin(), templ.end(), ','));
        templ += "access " + n + ", ";
        return x.replace(x.find("access::read_write"), 18, n);
    };
    std::string r = mt(f->ret) + " " + fnNames_.at(f) + "(";
    bool first = true;
    for (auto* p : f->params) {
        if (!first) r += ", ";
        first = false;
        const Type& t = p->type;
        std::string n = varName(p);
        if (t.base == BT::Sampler) {
            if (t.dims.size() > 1) fail("arrays of arrays of samplers as function parameters are not supported");
            if (t.isArray()) {
                std::string N = std::to_string(t.dims[0]);
                r += "constant array<" + texType(t.stripArrays(), 0) + ", " + N + ">& " + n + "_t, constant array<sampler, " + N + ">& " + n +
                     "_s, constant array<float2, " + N + ">& " + n + "_b";
            } else {
                r += texType(t, 0) + " " + n + "_t, sampler " + n + "_s, float2 " + n + "_b";
            }
            continue;
        }
        if (t.base == BT::Image) {
            if (t.dims.size() > 1) fail("arrays of arrays of images as function parameters are not supported");
            if (t.isArray())
                r += "constant array<" + image(t.stripArrays()) + ", " + std::to_string(t.dims[0]) + ">& " + n + "_t" +
                     (t.ms ? ", constant array<uint2, " + std::to_string(t.dims[0]) + ">& " + n + "_n" : "");
            else
                r += image(t) + " " + n + "_t" + (t.ms ? ", uint2 " + n + "_n" : "");
            continue;
        }
        if (t.base == BT::AtomicUint) {
            r += "device atomic_uint* " + n;
            continue;
        }
        if (t.isArray() && t.dims[0] == 0) fail("unsized array parameter");
        if (p->q.storage == Storage::Out || p->q.storage == Storage::InOut) r += "thread " + mt(t) + "& " + n + "_ref";
        else r += mt(t) + " " + n;
    }
    if (!templ.empty()) r = "template <" + templ.substr(0, templ.size() - 2) + "> " + r;
    return r + ")";
}

// GLSL `precise`: functions computing a precise value are compiled without FP contraction
// (no fused multiply-add), so the result is invariant to operand order (GLSL 4.60 §4.7).
static bool usesPrecise(const Function* f) {
    for (auto* p : f->params)
        if (p->q.precise) return true;
    bool found = false;
    std::function<void(const Expr*)> ex = [&](const Expr* e) {
        if (!e || found) return;
        if (e->kind == EK::Var && e->var && e->var->q.precise) found = true;
        for (auto* a : e->args) ex(a);
        ex(e->aux);
    };
    std::function<void(const Stmt*)> st = [&](const Stmt* s) {
        if (!s || found) return;
        for (auto* v : s->vars)
            if (v->q.precise) found = true;
        for (auto* b : s->body) st(b);
        ex(s->expr);
        st(s->init);
        ex(s->cond);
        ex(s->incr);
        st(s->then);
        st(s->els);
        for (auto* v : s->vars) ex(v->init);
    };
    st(f->body);
    return found;
}

std::string Emitter::emitFunction(const Function* f) {
    temps_.clear();
    // out/inout parameters are local copies (copy-in for inout) written back on return, so that a
    // global passed as an argument is not aliased by the parameter inside the function.
    std::string prologue;
    retWriteback_.clear();
    for (auto* p : f->params) {
        if (p->type.isOpaque() || !(p->q.storage == Storage::Out || p->q.storage == Storage::InOut)) continue;
        std::string n = varName(p);
        prologue += "        " + mt(p->type) + " " + n + (p->q.storage == Storage::InOut ? " = " + n + "_ref;\n" : "{};\n");
        retWriteback_ += n + "_ref = " + n + "; ";
    }
    curFn_ = f;
    std::string bodyText;
    for (auto* s : f->body->body) stmt(s, bodyText, 2);
    std::string r = "    " + fnSignature(f) + " {\n";
    if (usesPrecise(f)) r += "#pragma METAL fp contract(off)\n";
    r += prologue;
    for (auto& t : temps_) r += "        " + t + "\n";
    r += bodyText;
    if (!retWriteback_.empty() && f->ret.isVoid()) r += "        " + retWriteback_ + "\n";
    r += "    }\n";
    retWriteback_.clear();
    curFn_ = nullptr;
    return r;
}

// ===========================================================================
// Stage emission
// ===========================================================================
void Emitter::flatten(const Type& t, const std::string& acc, std::vector<std::pair<Type, std::string>>& leaves) {
    if (!t.dims.empty()) {
        for (int i = 0; i < t.dims[0]; i++) flatten(t.elem(), acc + "[" + std::to_string(i) + "]", leaves);
        return;
    }
    if (t.base == BT::Struct) {
        for (auto& m : t.sdef->members) flatten(m.type, acc + ".m_" + m.name, leaves);
        return;
    }
    if (t.cols) {
        for (int c = 0; c < t.cols; c++) leaves.push_back({t.column(), acc + "[" + std::to_string(c) + "]"});
        return;
    }
    leaves.push_back({t, acc});
}

std::string Emitter::interpAttr(const Qualifiers& q, const Type& leaf) {
    if (leaf.isIntLike() || leaf.base == BT::Bool || q.interp == Interp::Flat || q.perprimitive) return ", flat";
    if (q.interp == Interp::NoPerspective)
        return q.centroid ? ", centroid_no_perspective" : q.sample ? ", sample_no_perspective" : ", center_no_perspective";
    if (q.centroid) return ", centroid_perspective";
    if (q.sample) return ", sample_perspective";
    return "";
}

void Emitter::collectStructs(std::vector<const StructDef*>& order) {
    std::set<std::string> seen;
    std::function<void(const StructDef*)> visit = [&](const StructDef* sd) {
        std::string n = structName(sd);
        if (seen.count(n)) return;
        for (auto& m : sd->members)
            if (m.type.containsOpaque() && P->handleTable < 0) return;
        seen.insert(n);
        for (auto& m : sd->members) {
            Type b = m.type.stripArrays();
            if (b.base == BT::Struct) visit(b.sdef);
        }
        order.push_back(sd);
    };
    auto visitType = [&](const Type& t) {
        Type b = t.stripArrays();
        if (b.base != BT::Struct || !b.sdef) return;
        if (b.sdef->isBlock) {
            // only in/out blocks become MSL structs; buffer blocks are accessed by offset
            for (auto& m : b.sdef->members) {
                Type mb = m.type.stripArrays();
                if (mb.base == BT::Struct && !mb.sdef->isBlock) visit(mb.sdef);
            }
            return;
        }
        visit(b.sdef);
    };
    for (auto* v : sc_->globals) {
        if (v->block && (v->q.storage == Storage::In || v->q.storage == Storage::Out)) visit(v->block);
        else visitType(v->type);
    }
    for (auto* v : sc_->used) {
        if (v->block && (v->q.storage == Storage::In || v->q.storage == Storage::Out)) visit(v->block);
        else visitType(v->type);
    }
    std::function<void(const Expr*)> ve = [&](const Expr* e) {
        if (!e) return;
        visitType(e->type);
        for (auto* a : e->args) ve(a);
        ve(e->aux);
    };
    std::function<void(const Stmt*)> vs = [&](const Stmt* s) {
        if (!s) return;
        for (auto* b : s->body) vs(b);
        ve(s->expr);
        vs(s->init);
        ve(s->cond);
        ve(s->incr);
        vs(s->then);
        vs(s->els);
        for (auto* v : s->vars) { visitType(v->type); ve(v->init); }
    };
    for (auto* f : sc_->reachable) {
        visitType(f->ret);
        for (auto* p : f->params) visitType(p->type);
        vs(f->body);
    }
    for (auto* v : sc_->globals) ve(v->init);
}

void Emitter::emitArgs(std::string& o) {
    const auto& slots = P->refl.slots;
    std::vector<std::string> decl(slots.size());
    std::vector<bool> skip(slots.size(), false);
    if (P->defaultSlot >= 0) decl[P->defaultSlot] = "constant uchar* s" + std::to_string(P->defaultSlot) + ";";
    for (auto& [key, bb] : P->blocks) {
        std::string arr = bb.isArray ? "[" + std::to_string(bb.count) + "]" : "";
        decl[bb.slot] = std::string(bb.storage ? "device uchar* s" : "constant uchar* s") + std::to_string(bb.slot) + arr + ";";
        for (int i = 1; i < bb.count; i++) skip[bb.slot + i] = true;
        if (bb.storage) {
            decl[bb.sizeSlot] = "ulong s" + std::to_string(bb.sizeSlot) + arr + ";";
            for (int i = 1; i < bb.count; i++) skip[bb.sizeSlot + i] = true;
        }
    }
    for (auto& [name, ob] : P->opaque) {
        auto group = [&](int slot, const std::string& type) {
            if (ob.count > 1 || ob.isArray) decl[slot] = "array<" + type + ", " + std::to_string(ob.count) + "> s" + std::to_string(slot) + ";";
            else decl[slot] = type + " s" + std::to_string(slot) + ";";
            for (int i = 1; i < ob.count; i++) skip[slot + i] = true;
        };
        if (ob.handleSlot >= 0) group(ob.handleSlot, "ulong");
        // multisample uniforms bound to emulated (2D array) multisample storage, see VariantKey::msArraySlots
        auto msArray = [&](int slot) { return ob.type.ms && slot >= 0 && slot < 64 && ((K.msArraySlots >> slot) & 1); };
        auto arrayType = [&]() {
            Type t = ob.type;
            t.ms = false;
            t.arrayed = true;
            return texType(t, 0);
        };
        if (ob.kind == SlotKind::Texture) {
            group(ob.slot, msArray(ob.slot) ? arrayType() : texType(ob.type, 0));
            group(ob.samplerSlot, "sampler");
            if (ob.biasSlot >= 0) group(ob.biasSlot, "float2");
            if (ob.borderSlot >= 0) group(ob.borderSlot, "ulong");
        } else if (ob.kind == SlotKind::Image) {
            group(ob.slot, texType(ob.type, ob.memory));
            if (ob.samplesSlot >= 0) group(ob.samplesSlot, "uint2");
        }
    }
    for (auto& acb : P->refl.atomicCounterBuffers) decl[acb.slot] = "device uchar* s" + std::to_string(acb.slot) + ";";
    for (auto& ss : P->refl.subroutines)
        if (ss.slot >= 0) decl[ss.slot] = "device const uint* s" + std::to_string(ss.slot) + ";";
    if (P->handleTable >= 0) {
        decl[P->handleTable] = "device const ulong* s" + std::to_string(P->handleTable) + ";";
        o += R"(
template<typename T> inline T mgl_image_pages(device const ulong* table, ulong h) {
    uint index = uint(h) < uint(table[3]) ? uint(h) : 0u;
    return *(device const T*)(table + 4ul * index + 2);
}
template<typename T> inline T mgl_atomic_image(device const ulong* table, ulong h) {
    uint index = uint(h) < uint(table[3]) ? uint(h) : 0u;
    return *(device const T*)(table + 4ul * index + 1);
}
template<typename T> struct MGLHandle { T tex; sampler smp; float2 bias; uint2 samples; };
template<typename T> inline device const MGLHandle<T>& mgl_handle(device const ulong* table, ulong h) {
    return ((device const MGLHandle<T>*)table)[uint(h) < uint(table[3]) ? uint(h) : 0u];
}
)";
    }
    o += "struct MGLArgs {\n";
    bool any = false;
    for (size_t i = 0; i < slots.size(); i++) {
        if (skip[i]) continue;
        if (decl[i].empty()) decl[i] = "ulong s" + std::to_string(i) + ";";
        o += "    " + decl[i] + "\n";
        any = true;
    }
    if (!any) o += "    ulong mgl_unused;\n";
    o += "};\n\n";
}

static const char* kNsNames[] = {"vs", "tcs", "tes", "gs", "fs", "cs", "ts", "ms"};

static std::string replaceJ(const std::string& s, const std::string& j) {
    std::string r = s;
    size_t p;
    while ((p = r.find("$J")) != std::string::npos) r.replace(p, 2, j);
    return r;
}

static std::string indentBy(const std::string& code, int n) {
    std::string pad(n, ' '), r;
    size_t a = 0;
    while (a < code.size()) {
        size_t b = code.find('\n', a);
        if (b == std::string::npos) b = code.size();
        if (b > a) r += pad + code.substr(a, b - a);
        r += "\n";
        a = b + 1;
    }
    return r;
}

void Emitter::prepareStage(Stage s) {
    useStage(s);
    StageInfo& si = si_[(int)s];
    if (si.prepared) return;
    si.prepared = true;
    std::vector<const Variable*> cand;
    for (auto* v : sc_->used) {
        if (v->builtin == BuiltinVar::None || v->builtin == BuiltinVar::CompatUniform || v->builtin == BuiltinVar::DepthRange ||
            v->builtin == BuiltinVar::NumSamples || v->builtin == BuiltinVar::WorkGroupSize || v->q.storage == Storage::Const || v->q.storage == Storage::Uniform)
            continue;
        cand.push_back(v);
    }
    std::sort(cand.begin(), cand.end(), [](const Variable* a, const Variable* b) { return a->name < b->name; });
    // member usage of builtin interface blocks
    std::function<void(const Expr*)> ve = [&](const Expr* e) {
        if (!e) return;
        if (e->kind == EK::Field) {
            const Expr* b = e->args[0];
            if (b->kind == EK::Index) b = b->args[0];
            if (b->kind == EK::Var && b->var->block &&
                (b->var->builtin == BuiltinVar::In || b->var->builtin == BuiltinVar::Out || isMeshBlock(b->var)))
                si.usedMembers[b->var].insert(e->field);
        }
        for (auto* a : e->args) ve(a);
        ve(e->aux);
    };
    std::function<void(const Stmt*)> vs = [&](const Stmt* st) {
        if (!st) return;
        for (auto* b : st->body) vs(b);
        ve(st->expr);
        vs(st->init);
        ve(st->cond);
        ve(st->incr);
        vs(st->then);
        vs(st->els);
        for (auto* v : st->vars) ve(v->init);
    };
    for (auto* f : sc_->reachable) vs(f->body);
    std::set<std::string> names;
    for (auto* v : cand) {
        if (!names.insert(v->name).second) continue;
        si.builtins.insert(v);
        if (!si.bi.count(v->builtin)) si.bi[v->builtin] = v;
    }
}

void Emitter::emitBody(Stage s, std::string& o, const std::string& preG, const std::string& extraMembers,
                       const std::string& extraMethods) {
    prepareStage(s);
    useStage(s);
    StageInfo& si = si_[(int)s];
    helpers_.clear();
    constArrays_.clear();
    constArrayByText_.clear();
    constArrayDecls_.clear();
    helperByKey_.clear();
    needEq_ = false;
    sgLane_ = false;
    fnNames_.clear();
    tempN_ = 0;
    ns_ = kNsNames[(int)s];

    std::map<std::string, int> counts;
    for (auto& [m, f] : sc_->defs) {
        if (!sc_->reachable.count(f)) continue;
        fnNames_[f] = "f_" + f->name + "_" + std::to_string(counts[f->name]++);
    }

    // per-vertex inputs of the TCS / TES sized for the patch (only arrays the stage indexes, never uses whole)
    resizedIn_.clear();
    if (int n = arrayedInputSize(s); n > 0) {
        std::set<const Variable*> whole;
        std::function<void(const Expr*, bool)> walkE = [&](const Expr* e, bool indexed) {
            if (!e) return;
            if (e->kind == EK::Var && !indexed) whole.insert(e->var);
            for (size_t i = 0; i < e->args.size(); i++) walkE(e->args[i], e->kind == EK::Index && i == 0);
            walkE(e->aux, false);
        };
        std::function<void(const Stmt*)> walkS = [&](const Stmt* st) {
            if (!st) return;
            for (auto* b : st->body) walkS(b);
            walkE(st->expr, false);
            walkS(st->init);
            walkE(st->cond, false);
            walkE(st->incr, false);
            walkS(st->then);
            walkS(st->els);
            for (auto* v : st->vars) walkE(v->init, false);
        };
        for (auto* f : sc_->reachable) walkS(f->body);
        auto consider = [&](const Variable* v) {
            if (v->global && v->q.storage == Storage::In && !v->q.patch && v->type.isArray() && v->type.dims[0] > n && !whole.count(v) &&
                inThreadgroup(v))
                resizedIn_[v] = n;
        };
        for (auto* v : sc_->globals) consider(v);
        for (auto* v : si.builtins) consider(v);
    }
    auto declType = [&](const Variable* v) {
        Type t = v->type;
        if (auto it = resizedIn_.find(v); it != resizedIn_.end()) t.dims[0] = it->second;
        return mt(t);
    };

    std::string structs, members, funcs, init, zero;
    std::vector<const StructDef*> order;
    collectStructs(order);
    // gl_in / gl_out (arrayed gl_PerVertex) keep only the members the stage references: the entry points copy only
    // those (fieldsOfVar), and unused gl_ClipDistance / gl_CullDistance arrays would take threadgroup memory
    std::map<const StructDef*, std::set<int>> keep;
    for (auto& [b, v] : si.bi)
        if ((b == BuiltinVar::In || b == BuiltinVar::Out) && v->block && v->type.isArray()) {
            auto& k = keep[v->block];
            k.insert(si.usedMembers[v].begin(), si.usedMembers[v].end());
        }
    auto memberDeclared = [&](const StructDef* sd, size_t mi) {
        const Member& m = sd->members[mi];
        if (m.type.isArray() && m.type.dims[0] == 0) return false;
        auto kept = keep.find(sd);
        return kept == keep.end() || kept->second.empty() || kept->second.count((int)mi);
    };
    for (auto* sd : order) {
        structs += "struct " + structName(sd) + " {\n";
        for (size_t mi = 0; mi < sd->members.size(); mi++)
            if (memberDeclared(sd, mi)) structs += "    " + mt(sd->members[mi].type) + " m_" + sd->members[mi].name + ";\n";
        structs += "};\n";
    }

    members += (s == Stage::Fragment && sc_->inLayout.interlock) ? "    device " : "    constant ";
    members += "MGLArgs* A;\n    constant MGLSys* sys;\n";
    std::string sharedDecl, payloadDecl;
    std::set<std::string> declared;
    for (auto* v : sc_->globals) {
        if (declared.count(v->name)) continue;
        declared.insert(v->name);
        if (v->q.storage == Storage::Uniform || v->q.storage == Storage::Buffer || constantTable(v)) continue;
        if (v->q.storage == Storage::TaskPayload) {
            payloadDecl += "    " + mt(v->type) + " g_" + v->name + ";\n";
            continue;
        }
        // mesh outputs nothing writes or reads take no threadgroup memory
        if (s == Stage::Mesh && v->q.storage == Storage::Out && !sc_->used.count(v)) continue;
        if (v->type.isArray() && v->type.dims[0] == 0) fail("unsized global array '" + v->name + "'");
        if (inThreadgroup(v)) {
            sharedDecl += "    " + declType(v) + " g_" + v->name + ";\n";
            continue;
        }
        members += "    " + mt(v->type) + " " + varName(v) + ";\n";
        // inputs are copied in by the entry point and initialized globals are set by mgl_init
        if (!v->init && v->q.storage != Storage::In) zero += "        " + varName(v) + " = {};\n";
    }
    for (auto* v : si.builtins) {
        if (isMeshBlock(v)) {
            for (int mi : si.usedMembers[v])
                sharedDecl += "    " + mt(v->block->members[mi].type.arrayOf(v->type.dims[0])) + " bi_" + v->name + "_" +
                              v->block->members[mi].name + ";\n";
            continue;
        }
        if (inThreadgroup(v)) sharedDecl += "    " + declType(v) + " bi_" + v->name + ";\n";
        else {
            members += "    " + mt(v->type) + " bi_" + v->name + ";\n";
            if (v->q.storage != Storage::In) zero += "        bi_" + v->name + " = {};\n";
        }
    }
    if ((s == Stage::Vertex || s == Stage::Geometry || s == Stage::TessEval) && !si.bi.count(BuiltinVar::Position)) {
        members += "    float4 bi_gl_Position;\n";
        zero += "        bi_gl_Position = {};\n";
    }
    if (s == Stage::Mesh) sharedDecl += "    uint mgl_nv, mgl_np;\n";  // SetMeshOutputsEXT()
    si.hasShared = hasShared_ = !sharedDecl.empty();
    if (hasShared_) members += "    " + sharedSpace_ + " MGLShared* S;\n";
    si.hasPayload = !payloadDecl.empty();
    if (si.hasPayload) members += "    " + payloadSpace_ + " MGLPayload* PL;\n";

    for (auto& [m, f] : sc_->defs)
        if (sc_->reachable.count(f)) funcs += emitFunction(f);
    funcs += subroutineDispatchers();
    temps_.clear();
    // Subgroup builtins, from the lane index: compute and fragment entry points set mgl_sgl from
    // [[thread_index_in_simdgroup]], other stages (which may run in vertex functions) derive it.
    std::string sgInit;
    for (auto* v : si.builtins) {
        std::string m = "        bi_" + v->name + " = ";
        if (v->type.base == BT::UInt64) {  // ARB_shader_ballot masks
            switch (v->builtin) {
                case BuiltinVar::SubgroupEqMask: sgInit += m + "ulong(1u << mgl_sgl);\n"; break;
                case BuiltinVar::SubgroupGeMask: sgInit += m + "ulong(0xffffffffu << mgl_sgl);\n"; break;
                case BuiltinVar::SubgroupGtMask: sgInit += m + "ulong(0xfffffffeu << mgl_sgl);\n"; break;
                case BuiltinVar::SubgroupLeMask: sgInit += m + "ulong(0xffffffffu >> (31u - mgl_sgl));\n"; break;
                case BuiltinVar::SubgroupLtMask: sgInit += m + "ulong((1u << mgl_sgl) - 1u);\n"; break;
                default: continue;
            }
            sgLane_ = true;
            continue;
        }
        switch (v->builtin) {
            case BuiltinVar::SubgroupSize: sgInit += m + "32u;\n"; break;
            case BuiltinVar::SubgroupInvocationID: sgInit += m + "mgl_sgl;\n"; break;
            case BuiltinVar::SubgroupEqMask: sgInit += m + "uint4(1u << mgl_sgl, 0u, 0u, 0u);\n"; break;
            case BuiltinVar::SubgroupGeMask: sgInit += m + "uint4(0xffffffffu << mgl_sgl, 0u, 0u, 0u);\n"; break;
            case BuiltinVar::SubgroupGtMask: sgInit += m + "uint4(0xfffffffeu << mgl_sgl, 0u, 0u, 0u);\n"; break;
            case BuiltinVar::SubgroupLeMask: sgInit += m + "uint4(0xffffffffu >> (31u - mgl_sgl), 0u, 0u, 0u);\n"; break;
            case BuiltinVar::SubgroupLtMask: sgInit += m + "uint4((1u << mgl_sgl) - 1u, 0u, 0u, 0u);\n"; break;
            default: continue;
        }
        if (v->builtin != BuiltinVar::SubgroupSize) sgLane_ = true;
    }
    si.sgLane = sgLane_;
    if (sgLane_) {
        members += "    uint mgl_sgl;\n";
        if (s != Stage::Fragment && s != Stage::Compute) sgInit = "        mgl_sgl = mgl_sg_lane();\n" + sgInit;
    }
    std::string initBody;
    declared.clear();
    for (auto* v : sc_->globals) {
        if (!v->init || declared.count(v->name)) continue;
        declared.insert(v->name);
        if (v->q.storage == Storage::Uniform || constantTable(v)) continue;
        initBody += "        " + varName(v) + " = " + ex(v->init) + ";\n";
    }
    init = "    void mgl_init() {\n";
    for (auto& t : temps_) init += "        " + t + "\n";
    init += sgInit + initBody + "    }\n";
    // Zeroes the members nothing else initializes (outputs, globals without initializer). Entry
    // points call this instead of value-initializing G: on Apple GPUs, zeroing all of a large G
    // (whether `G g = {}` or member by member) broke fragment shaders that can discard, which
    // then lost every fragment of the draw (Complementary's gbuffers_terrain).
    init += "    void mgl_zero() {\n" + zero + "    }\n";

    o += "namespace " + ns_ + " {\n";
    if (multi_) {
        emitArgs(o);
        argsEmitted_[(int)s] = true;
    }
    if (needEq_) o += "using ::mgl_eq;\n";
    if (needEq_ && usesFp64_) o += "// mgl_eq_f64_overloads\n";
    o += structs;
    for (auto* sd : needEq_ ? order : std::vector<const StructDef*>{}) {
        std::string n = structName(sd);
        o += "inline bool mgl_eq(" + n + " a, " + n + " b) { return true";
        for (size_t mi = 0; mi < sd->members.size(); mi++)
            if (memberDeclared(sd, mi)) o += " && mgl_eq(a.m_" + sd->members[mi].name + ", b.m_" + sd->members[mi].name + ")";
        o += "; }\n";
    }
    if (hasShared_) o += "struct MGLShared {\n" + sharedDecl + "};\n";
    if (si.hasPayload) o += "struct MGLPayload {\n" + payloadDecl + "};\n";
    o += constArrayDecls_ + helpers_;
    o += preG;
    o += "struct G {\n" + members + extraMembers + init + funcs + extraMethods + "};\n";
    si.mainName = fnNames_.at(sc_->main);
}

// ---------------------------------------------------------------------------
// Varying fields
// ---------------------------------------------------------------------------
std::string Emitter::builtinKey(BuiltinVar b) {
    switch (b) {
        case BuiltinVar::Position: return "pos";
        case BuiltinVar::PointSize: return "psize";
        case BuiltinVar::ClipDistance: return "clipd";
        case BuiltinVar::CullDistance: return "culld";
        case BuiltinVar::ClipVertex: return "clipv";
        case BuiltinVar::FrontColor:
        case BuiltinVar::FragColorIn: return "c0";
        case BuiltinVar::FrontSecondaryColor:
        case BuiltinVar::SecondaryColorIn: return "c1";
        case BuiltinVar::BackColor: return "bc0";
        case BuiltinVar::BackSecondaryColor: return "bc1";
        case BuiltinVar::TexCoord: return "tc";
        case BuiltinVar::FogFragCoord: return "fog";
        case BuiltinVar::PrimitiveShadingRate: return "psr";  // EXT_fragment_shading_rate: a flat int varying
        default: return "";
    }
}

void Emitter::fieldsOfVar(const Variable* v, Stage st, bool arrayed, std::vector<Field>& out) {
    Type t = arrayed && v->type.isArray() ? v->type.elem() : v->type;
    std::string base = arrayed ? "[$J]" : "";
    auto add = [&](const std::string& key, const Type& ty, const std::string& suffix) {
        std::vector<std::pair<Type, std::string>> L;
        flatten(ty, suffix, L);
        splitDoubleLeaves(L);
        for (size_t i = 0; i < L.size(); i++) out.push_back({key + "_" + std::to_string(i), L[i].first, v, L[i].second, key});
    };
    if (v->block && (v->builtin == BuiltinVar::In || v->builtin == BuiltinVar::Out)) {
        auto& used = si_[(int)st].usedMembers[v];
        for (size_t mi = 0; mi < v->block->members.size(); mi++) {
            const Member& m = v->block->members[mi];
            if (!used.count((int)mi)) continue;
            std::string key = builtinKey(builtinVarId(m.name, st));
            if (!key.empty()) add(key, m.type, base + ".m_" + m.name);
        }
        return;
    }
    std::string key = v->builtin != BuiltinVar::None ? builtinKey(v->builtin) : varyingKey(v, st);
    if (key.empty()) return;
    add(key, t, base);
}

std::vector<Emitter::Field> Emitter::producerFields(Stage st) {
    prepareStage(st);
    StageInfo& si = si_[(int)st];
    std::vector<Field> f;
    if (si.bi.count(BuiltinVar::Position)) fieldsOfVar(si.bi[BuiltinVar::Position], st, false, f);
    else f.push_back({"pos_0", Type::vector(BT::Float, 4), nullptr, "bi_gl_Position", "pos"});
    for (BuiltinVar b : {BuiltinVar::PointSize, BuiltinVar::ClipDistance, BuiltinVar::ClipVertex, BuiltinVar::CullDistance,
                         BuiltinVar::FrontColor, BuiltinVar::FrontSecondaryColor, BuiltinVar::BackColor, BuiltinVar::BackSecondaryColor,
                         BuiltinVar::TexCoord, BuiltinVar::FogFragCoord})
        if (si.bi.count(b) && si.bi[b]->q.storage == Storage::Out) fieldsOfVar(si.bi[b], st, false, f);
    // EXT_fragment_shading_rate: the primitive's rate (rasterOutput passes it to coarse-shading fragment shaders)
    if (si.bi.count(BuiltinVar::PrimitiveShadingRate) && si.bi[BuiltinVar::PrimitiveShadingRate]->q.storage == Storage::Out)
        fieldsOfVar(si.bi[BuiltinVar::PrimitiveShadingRate], st, false, f);
    for (auto* v : sc_->globals)
        if (v->q.storage == Storage::Out && v->builtin == BuiltinVar::None && !v->q.patch) fieldsOfVar(v, st, false, f);
    // de-duplicate (shader objects of one stage may redeclare outputs)
    std::vector<Field> r;
    std::set<std::string> seen;
    for (auto& x : f)
        if (seen.insert(x.name).second) r.push_back(x);
    return r;
}

std::vector<Emitter::Field> Emitter::arrayedFields(Stage st, Storage storage) {
    prepareStage(st);
    StageInfo& si = si_[(int)st];
    std::vector<Field> f;
    for (auto& [b, v] : si.bi)
        if ((b == BuiltinVar::In || b == BuiltinVar::Out) && v->q.storage == storage) fieldsOfVar(v, st, true, f);
    for (auto* v : sc_->globals)
        if (v->q.storage == storage && v->builtin == BuiltinVar::None && !v->q.patch && v->type.isArray()) fieldsOfVar(v, st, true, f);
    std::vector<Field> r;
    std::set<std::string> seen;
    for (auto& x : f)
        if (seen.insert(x.name).second) r.push_back(x);
    return r;
}

std::vector<Emitter::Field> Emitter::patchFields(Stage st, Storage storage) {
    prepareStage(st);
    std::vector<Field> f;
    for (auto* v : sc_->globals)
        if (v->q.storage == storage && v->builtin == BuiltinVar::None && v->q.patch) fieldsOfVar(v, st, false, f);
    return f;
}

std::string Emitter::acc(const Field& f, const std::string& prefix, const std::string& j) {
    return prefix + (f.var ? varName(f.var) : "") + replaceJ(f.suffix, j);
}


// ---------------------------------------------------------------------------
// Vertex inputs (stage_in or manual fetch from MGLDrawInfo)
// ---------------------------------------------------------------------------
std::string Emitter::vsInputs(bool stageIn, std::string& inS, bool& anyIn, const std::string& g) {
    useStage(Stage::Vertex);
    std::string code;
    anyIn = false;
    std::map<int, Type> declaredLoc;  // compatibility attributes and component-packed inputs may alias
    std::vector<const Variable*> attrs(sc_->used.begin(), sc_->used.end());
    std::sort(attrs.begin(), attrs.end(), [](const Variable* a, const Variable* b) { return a->id < b->id; });
    auto isInput = [](const Variable* v) {
        return v->q.storage == Storage::In && (v->builtin == BuiltinVar::None || v->builtin == BuiltinVar::Vertex ||
                                               v->builtin == BuiltinVar::Normal || v->builtin == BuiltinVar::Color ||
                                               v->builtin == BuiltinVar::SecondaryColor || v->builtin == BuiltinVar::MultiTexCoord ||
                                               v->builtin == BuiltinVar::FogCoord);
    };
    // layout(component = c) inputs share a location: the attribute is declared wide enough for all of them
    std::map<int, int> declWidth;
    uint32_t wideMask = 0;  // locations holding a dvec3/dvec4 (two Metal attributes)
    for (auto* v : attrs) {
        if (!isInput(v)) continue;
        auto it = P->attribLocations.find(v->name);
        if (it == P->attribLocations.end()) continue;
        int loc = it->second, comp = std::max(0, v->q.layout.component);
        std::vector<std::pair<Type, std::string>> leaves;
        flatten(v->type, "", leaves);
        for (auto& [lt, a] : leaves) {
            if (lt.base == BT::Double || lt.isHandle()) {
                if (lt.vec <= 2) declWidth[loc] = std::max(declWidth[loc], comp + 2 * lt.vec);
                else if (loc < 32) wideMask |= 1u << loc;
                loc++;
                continue;
            }
            declWidth[loc] = std::max(declWidth[loc], comp + lt.vec);
            loc++;
        }
    }
    for (auto* v : attrs) {
        if (!isInput(v)) continue;
        auto it = P->attribLocations.find(v->name);
        if (it == P->attribLocations.end()) continue;
        int loc = it->second;
        int comp = std::max(0, v->q.layout.component);
        std::vector<std::pair<Type, std::string>> leaves;
        flatten(v->type, g + varName(v), leaves);
        for (auto& [lt, a] : leaves) {
            std::string L0 = std::to_string(loc);
            if (lt.base == BT::Bool) fail("boolean vertex attributes are not allowed");
            int n = lt.vec;
            int sc = lt.base == BT::Double ? comp / 2 : comp;  // first component in units of the leaf's scalar type
            std::string sw = (n == 4 && sc == 0) ? "" : "." + std::string(kSwz + sc, n);
            if (stageIn) {
                if (lt.base == BT::Double && n <= 2 && declWidth[loc] > 2 * n) {
                    // packed with other components: uint4 attribute, this double at 32-bit component `comp`
                    if (!declaredLoc.count(loc)) {
                        inS += "    uint4 a" + L0 + " [[attribute(" + L0 + ")]];\n";
                        declaredLoc[loc] = Type::vector(BT::UInt, 4);
                    }
                    code += "    " + a + " = as_type<" + vecName(BT::Double, n) + ">(in.a" + L0 + "." + std::string(kSwz + comp, 2 * n) + ");\n";
                    loc++;
                    anyIn = true;
                    continue;
                }
                if (lt.base == BT::Double || lt.isHandle()) {
                    std::string L1 = std::to_string(secondHalfAttribute(loc, wideMask));  // second half
                    if (n <= 2) {
                        inS += "    uint" + std::to_string(2 * n) + " a" + L0 + " [[attribute(" + L0 + ")]];\n";
                        code += "    " + a + " = as_type<" + vecName(BT::Double, n) + ">(in.a" + L0 + ");\n";
                        loc++;
                    } else {
                        inS += "    uint4 a" + L0 + " [[attribute(" + L0 + ")]];\n";
                        inS += "    uint" + std::to_string(2 * (n - 2)) + " a" + L1 + " [[attribute(" + L1 + ")]];\n";
                        code += "    " + a + " = " + vecName(BT::Double, n) + "(as_type<ulong2>(in.a" + L0 + "), as_type<" +
                                vecName(BT::Double, n - 2) + ">(in.a" + L1 + "));\n";
                        loc += 1;
                    }
                    anyIn = true;
                    continue;
                }
                auto dl = declaredLoc.find(loc);
                if (dl != declaredLoc.end()) {
                    std::string src = "in.a" + L0;
                    int dn = dl->second.vec;
                    if (dn > n || comp) src += "." + std::string(kSwz + comp, n);
                    code += "    " + a + " = " + mt(lt) + "(" + src + ");\n";
                    loc++;
                    continue;
                }
                int w = std::max(n, std::min(4, declWidth[loc]));
                Type dt = lt;
                dt.vec = (uint8_t)w;
                declaredLoc[loc] = dt;
                BT declBase = lt.base;
                if (loc < 32 && (K.attribSignFlip >> loc & 1) && (lt.base == BT::Int || lt.base == BT::UInt))
                    declBase = lt.base == BT::Int ? BT::UInt : BT::Int;
                inS += "    " + vecName(declBase, w) + " a" + L0 + " [[attribute(" + L0 + ")]];\n";
                std::string src = "in.a" + L0;
                if (w > n || comp) src += "." + std::string(kSwz + comp, n);
                code += "    " + a + " = " + mt(lt) + "(" + src + ");\n";
                loc++;
                anyIn = true;
                continue;
            }
            // manual fetch
            const VertexFetch& f = K.attribs[loc < 32 ? loc : 31];
            std::string ptr = "mgl_vptr(D, " + std::to_string(f.binding) + "u, " + std::to_string(f.relativeOffset) + "u, mgl_vid, mgl_vinst)";
            std::string cur = "sys.currentAttrib[" + L0 + "]";
            std::string val;
            if (lt.base == BT::Double || lt.isHandle()) {
                std::string d4 = f.enabled ? (f.isDouble ? "mgl_fetch_d(" + ptr + ", " + std::to_string(f.size) + "u)"
                                                         : "mgl_f64_from_float(mgl_fetch_f(" + ptr + ", " + std::to_string(f.glType) + "u, " +
                                                               std::to_string(f.size) + "u, " + (f.normalized ? "true" : "false") + "))")
                                           : "ulong4(as_type<ulong2>(sys.currentAttribD[2 * " + L0 + "]), as_type<ulong2>(sys.currentAttribD[2 * " + L0 +
                                                 " + 1]))";
                val = d4 + sw;
                loc += 1;
            } else if (lt.base == BT::Float) {
                val = (f.enabled ? "mgl_fetch_f(" + ptr + ", " + std::to_string(f.glType) + "u, " + std::to_string(f.size) + "u, " +
                                       (f.normalized ? "true" : "false") + ")"
                                 : cur) + sw;
                loc++;
            } else {
                std::string i4 = f.enabled ? "mgl_fetch_i(" + ptr + ", " + std::to_string(f.glType) + "u, " + std::to_string(f.size) + "u)"
                                           : "as_type<int4>(" + cur + ")";
                val = (lt.base == BT::UInt ? "as_type<uint4>(" + i4 + ")" : i4) + sw;
                loc++;
            }
            code += "    " + a + " = " + val + ";\n";
            anyIn = true;
        }
    }
    return code;
}

std::string Emitter::runVS(const std::string& gv, const std::string& vid, const std::string& inst) {
    useStage(Stage::Vertex);
    StageInfo& si = si_[(int)Stage::Vertex];
    std::string c = "vs::G " + gv + " = {};\n" + gv + ".A = " + argsOf(Stage::Vertex) + ";\n" + gv + ".sys = &sys;\n";
    c += "{\n    uint mgl_vid = " + vid + ", mgl_vinst = " + inst + ";\n";
    std::string dummy;
    bool any;
    c += indentBy(vsInputs(false, dummy, any, gv + "."), 0);
    for (auto* v : si.builtins) {
        std::string m = gv + ".bi_" + v->name;
        switch (v->builtin) {
            case BuiltinVar::VertexID: c += "    " + m + " = int(mgl_vid);\n"; break;
            case BuiltinVar::InstanceID: c += "    " + m + " = int(mgl_vinst);\n"; break;
            case BuiltinVar::BaseVertex: c += "    " + m + " = " + vsBaseVertex_ + ";\n"; break;
            case BuiltinVar::BaseInstance: c += "    " + m + " = int(D.baseInstance);\n"; break;
            case BuiltinVar::DrawID: c += "    " + m + " = " + vsDrawID_ + ";\n"; break;
            case BuiltinVar::PointSize: c += "    " + m + " = sys.pointSize;\n"; break;
            default: break;
        }
    }
    c += "}\n" + gv + ".mgl_init();\n" + gv + "." + si.mainName + "();\n";
    return c;
}

// ---------------------------------------------------------------------------
// Rasterizer-facing outputs (classic vertex out struct or mesh vertex/primitive)
// ---------------------------------------------------------------------------
Emitter::RasterOut Emitter::rasterOutput(Stage st, const std::string& g, bool mesh, bool points, int meshV, int meshP, int ipp) {
    RasterOut r;
    auto fields = producerFields(st);
    useStage(st);
    StageInfo& si = si_[(int)st];
    const Variable* posV = si.bi.count(BuiltinVar::Position) ? si.bi[BuiltinVar::Position] : nullptr;
    std::string sys = g + "sys->";
    // VariantKey::pdc: the pre-pass and the main pass (different fragment functions) rasterize the same samples
    r.vertexStruct += std::string("    float4 mgl_pos [[position") + ((posV && posV->q.invariant) || K.pdc ? ", invariant" : "") + "]];\n";
    r.vertexCopy += "v.mgl_pos = " + g + "bi_gl_Position;\n";
    r.vertexCopy += "if ((" + sys + "flags & 4u) == 0u) v.mgl_pos.y = -v.mgl_pos.y;\n";
    r.vertexCopy += "if (" + sys + "depthMode == 0u) v.mgl_pos.z = (v.mgl_pos.z + v.mgl_pos.w) * 0.5f;\n";
    if (points) {
        r.vertexStruct += "    float mgl_psize [[point_size]];\n";
        if (si.bi.count(BuiltinVar::PointSize) && si.bi[BuiltinVar::PointSize]->q.storage == Storage::Out)
            r.vertexCopy += "v.mgl_psize = (" + sys + "flags & 1u) != 0u ? " + g + "bi_gl_PointSize : " + sys + "pointSize;\n";
        else
            r.vertexCopy += "v.mgl_psize = " + sys + "pointSize;\n";
    }
    bool hasClipD = si.bi.count(BuiltinVar::ClipDistance) && si.bi[BuiltinVar::ClipDistance]->q.storage == Storage::Out;
    bool hasClipV = si.bi.count(BuiltinVar::ClipVertex);
    bool hasCullD = si.bi.count(BuiltinVar::CullDistance) && si.bi[BuiltinVar::CullDistance]->q.storage == Storage::Out;
    int nclip = (hasClipD || hasClipV) ? (hasClipD ? si.bi[BuiltinVar::ClipDistance]->type.dims[0] : 8) : 0;
    int ncull = hasCullD ? si.bi[BuiltinVar::CullDistance]->type.dims[0] : 0;
    if (nclip + ncull > 0)
        r.vertexStruct += "    float mgl_clip [[clip_distance]] [" + std::to_string(nclip + ncull) + "];\n";
    // Cull distances (Metal has none) ride on extra clip distances: a vertex with a negative
    // cull distance outputs -1, others a huge positive value. A primitive whose vertices are all
    // negative is clipped away entirely (= culled); otherwise the clipped sliver next to the
    // negative vertices is ~1e-20 of the primitive, i.e. it is drawn whole as GL requires.
    for (int i = 0; i < ncull; i++)
        r.vertexCopy += "v.mgl_clip[" + std::to_string(nclip + i) + "] = " + g + varName(si.bi[BuiltinVar::CullDistance]) + "[" +
                        std::to_string(i) + "] < 0.0f ? -1.0f : 1e20f;\n";
    if (nclip > 0) {
        for (int i = 0; i < nclip; i++) {
            std::string val;
            if (hasClipD) val = g + varName(si.bi[BuiltinVar::ClipDistance]) + "[" + std::to_string(i) + "]";
            else {
                auto it = P->defaultOffsets.find("gl_ClipPlane");
                if (it == P->defaultOffsets.end()) fail("internal: gl_ClipVertex without gl_ClipPlane");
                val = "dot(" + g + "bi_gl_ClipVertex, mgl_ld_float4(" + g + "A->s" + std::to_string(P->defaultSlot) + ", " +
                      std::to_string(it->second + 16 * i) + "u))";
            }
            r.vertexCopy += "v.mgl_clip[" + std::to_string(i) + "] = ((" + sys + "clipDistanceMask >> " + std::to_string(i) +
                            "u) & 1u) != 0u ? " + val + " : 1.0f;\n";
        }
    }
    auto perPrim = [&](const char* type, const char* name, const char* attr, const std::string& value) {
        if (mesh) {
            r.primStruct += std::string("    ") + type + " " + name + " [[" + attr + "]];\n";
            r.primCopy += std::string("p.") + name + " = " + value + ";\n";
            r.hasPrim = true;
        } else {
            r.vertexStruct += std::string("    ") + type + " " + name + " [[" + attr + "]];\n";
            r.vertexCopy += std::string("v.") + name + " = " + value + ";\n";
        }
    };
    if (si.bi.count(BuiltinVar::Layer) && si.bi[BuiltinVar::Layer]->q.storage == Storage::Out)
        perPrim("uint", "mgl_layer", "render_target_array_index", "uint(" + g + "bi_gl_Layer)");
    if (si.bi.count(BuiltinVar::ViewportIndex) && si.bi[BuiltinVar::ViewportIndex]->q.storage == Storage::Out)
        perPrim("uint", "mgl_vp", "viewport_array_index", "uint(" + g + "bi_gl_ViewportIndex)");
    const StageCode& fsc = SC(Stage::Fragment);
    bool fsClip = fsc.main && fsc.usedNames.count("gl_ClipDistance");
    bool fsCull = fsc.main && fsc.usedNames.count("gl_CullDistance");
    // Mesh vertex outputs are limited (124 scalars): only pass varyings the fragment shader reads.
    std::set<std::string> fsNames;
    bool filter = (mesh || filterOutputs_) && fsc.main;
    if (filter) {
        Stage keep = stage_;
        useStage(Stage::Fragment);
        prepareStage(Stage::Fragment);
        for (auto* v : sc_->globals) {
            if (v->q.storage != Storage::In || v->builtin != BuiltinVar::None) continue;
            std::vector<std::pair<Type, std::string>> leaves;
            flatten(v->type, "", leaves);
            splitDoubleLeaves(leaves);
            std::string key = varyingKey(v, Stage::Fragment);
            for (size_t i = 0; i < leaves.size(); i++) fsNames.insert(key + "_" + std::to_string(i));
        }
        for (auto& [k, v] : si_[(int)Stage::Fragment].bi)
            if (k == BuiltinVar::FragColorIn || k == BuiltinVar::SecondaryColorIn || k == BuiltinVar::TexCoord || k == BuiltinVar::FogFragCoord) {
                std::vector<std::pair<Type, std::string>> leaves;
                flatten(v->type, "", leaves);
                std::string key = builtinKey(k);
                for (size_t i = 0; i < leaves.size(); i++) fsNames.insert(key + "_" + std::to_string(i));
            }
        useStage(keep);
    }
    // EXT_fragment_shading_rate: coarse-shading fragment shaders read the primitive's rate (flat, never spilled)
    std::string psr;
    for (auto& f : fields)
        if (f.key == "psr") psr = acc(f, g);
    if (K.fsr) {
        r.vertexStruct += "    int psr_0 [[user(psr_0)]];\n";
        r.vertexCopy += "v.psr_0 = " + (psr.empty() ? std::string("0") : psr) + ";\n";
        r.names.insert("psr_0");
    }
    std::vector<Field> passed;
    for (auto& f : fields) {
        if (f.key == "pos" || f.key == "psize" || f.key == "clipv" || f.key == "psr") continue;
        if (filter && f.key != "clipd" && f.key != "culld" && !fsNames.count(f.name)) continue;
        if (f.key == "clipd" && !fsClip) continue;
        if (f.key == "culld" && !fsCull) continue;
        if (f.type.base == BT::Bool) fail("boolean varyings are not allowed");
        passed.push_back(f);
    }
    if (mesh) {
        // Metal limits a mesh vertex + primitive to 124 unique scalars (position included) and the whole
        // mesh (meshV vertices + meshP primitives + indices) to 32 KB. Varyings past those budgets are
        // spilled: each vertex writes them to a device buffer record, primitives carry their vertices'
        // record slots, and the fragment shader interpolates them from [[barycentric_coord]].
        // Programs within the budgets are unaffected.
        auto scalars = [](const Type& t) { return (t.is64() ? 2 : 1) * t.components(); };
        int vbase = 4 + ((!mesh || points) ? 1 : 0) + nclip + ncull + (K.fsr ? 1 : 0);
        int pbase = (fsReadsPrimitiveId() ? 1 : 0) /* mgl_primid */ + (r.hasPrim ? (int)std::count(r.primStruct.begin(), r.primStruct.end(), ';') : 0);
        int total = 0;
        for (auto& f : passed) total += scalars(f.type);
        auto vertexBudget = [&](int pscalars) {
            int b = kMeshOutputScalars - pscalars;
            if (meshV > 0) b = std::min(b, (kMeshBytes - meshP * (4 * pscalars + 2 * ipp)) / (4 * meshV));
            return b;
        };
        if (vbase + total > vertexBudget(pbase)) {
            int avail = vertexBudget(pbase + 3 /* mgl_spill */) - vbase;
            if (avail < 0) fail("too many varyings for a mesh pipeline");
            std::vector<Field> keep;
            for (auto& f : passed) {
                if (r.spill.empty() && scalars(f.type) <= avail) {
                    avail -= scalars(f.type);
                    keep.push_back(f);
                } else {
                    if (f.key == "clipd" || f.key == "culld") fail("too many varyings together with gl_ClipDistance/gl_CullDistance");
                    r.spill.push_back(f);
                }
            }
            passed.swap(keep);
            r.primStruct += "    uint3 mgl_spill [[user(mgl_spill)]];\n";
            r.hasPrim = true;
            for (auto& f : r.spill) r.names.insert(f.name);
        }
    }
    for (auto& f : passed) {
        std::string a = acc(f, g);
        if (f.type.is64()) {
            r.vertexStruct += "    uint2 " + f.name + " [[user(" + f.name + ")]];\n";
            r.vertexCopy += "v." + f.name + " = as_type<uint2>(" + a + ");\n";
        } else {
            r.vertexStruct += "    " + mt(f.type) + " " + f.name + " [[user(" + f.name + ")]];\n";
            r.vertexCopy += "v." + f.name + " = " + a + ";\n";
        }
        r.names.insert(f.name);
    }
    return r;
}

std::string Emitter::spillVertexCode(const RasterOut& ro, const std::string& g, const std::string& D, const std::string& slot) {
    if (ro.spill.empty()) return "";
    size_t NS = ro.spill.size();
    std::string c = slot + " = atomic_fetch_add_explicit(" + D + "spillCounter, 1u, memory_order_relaxed);\n";
    c += "if (" + slot + " < " + D + "spillCapacity) {\n    device uint4* mgl_w = " + D + "spillBuffer + " + slot + " * " +
         std::to_string(NS) + "u;\n";
    for (size_t i = 0; i < NS; i++) c += "    mgl_w[" + std::to_string(i) + "] = " + pk(ro.spill[i], acc(ro.spill[i], g)) + ";\n";
    c += "} else {\n    " + slot + " = 0xffffffffu;\n}\n";
    return c;
}

std::string Emitter::spillPrimCode(const RasterOut& ro, int ipp, const std::function<std::string(int)>& slotOf) {
    if (ro.spill.empty()) return "";
    std::string v[3] = {"0u", "0u", "0u"};
    for (int k = 0; k < ipp; k++) v[k] = slotOf(k);
    return "p.mgl_spill = uint3(" + v[0] + ", " + v[1] + ", " + v[2] + ");\n";
}

// ---------------------------------------------------------------------------
// Classic pipelines
// ---------------------------------------------------------------------------
void Emitter::emitClassicVS(std::string& o) {
    emitBody(Stage::Vertex, o);
    StageInfo& si = si_[(int)Stage::Vertex];
    std::string inS;
    bool anyIn = false;
    std::string copyIn;
    if (K.manualFetch) {
        bool any = false;
        std::string dummy;
        copyIn = "    uint mgl_vinst = mgl_iid - mgl_bi;\n" + vsInputs(false, dummy, any, "g.");
    } else {
        copyIn = vsInputs(true, inS, anyIn, "g.");
    }
    // A classic vertex function writes the point size for every topology (one variant) unless it
    // writes gl_Layer: the pipeline then needs a topology class, which forbids a point size for
    // lines and triangles. Variants are per primitive mode already.
    const Variable* layerV = si.bi.count(BuiltinVar::Layer) ? si.bi[BuiltinVar::Layer] : nullptr;
    bool layered = layerV && layerV->q.storage == Storage::Out && layerV->written;
    RasterOut ro = rasterOutput(Stage::Vertex, "g.", false, !layered || K.primitive == 0 /* GL_POINTS */);
    o += "struct In {\n" + inS + "};\nstruct Out {\n" + ro.vertexStruct + "};\n}  // namespace vs\n\n";
    if (K.xfbInVertex) {
        // Transform feedback with vertex shader side effects: the vertex shader runs once per
        // vertex of the decomposed primitive list (non-indexed draw) and captures its outputs
        // itself, so its side effects happen exactly once.
        std::string e = "vertex vs::Out mgl_vs(constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], "
                        "constant MGLDrawInfo& D [[buffer(22)]], uint mgl_lv [[vertex_id]], uint mgl_li [[instance_id]]) {\n";
        e += "    uint mgl_t = mgl_li * D.count + mgl_lv;\n";
        e += indentBy(runVS("g", "D.indexBuffer[mgl_lv] + uint(D.baseVertex)", "mgl_li"), 4);
        e += xfbVertexStores();
        e += "    vs::Out v;\n" + indentBy(ro.vertexCopy, 4) + "    return v;\n}\n\n";
        entries_ += e;
        fragInputsAvailable_ = ro.names;
        haveVsOutputs_ = true;
        out_.entryPoints.push_back({"mgl_vs", Stage::Vertex, EntryPoint::Vertex});
        return;
    }
    // Rasterizer discard: Metal needs a void vertex function when rasterization is disabled.
    std::string e = K.rasterDiscard ? "vertex void mgl_vs(" : "vertex vs::Out mgl_vs(";
    if (anyIn) e += "vs::In in [[stage_in]], ";
    e += "constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], uint mgl_vid [[vertex_id]], uint mgl_iid [[instance_id]]";
    // VariantKey::pdc: draws split per instance pass the instance as Metal's base instance (per-instance
    // attributes), so gl_InstanceID / gl_BaseInstance count from the draw's base instance in MGLSys
    if (si.bi.count(BuiltinVar::ViewID)) e += ", uint mgl_view [[amplification_id]]";
    if (!K.pdc) e += ", uint mgl_bi [[base_instance]]";
    if (K.manualFetch) e += ", constant MGLDrawInfo& D [[buffer(22)]]";
    if (si.bi.count(BuiltinVar::BaseVertex)) e += ", uint mgl_bv [[base_vertex]]";
    e += ") {\n    vs::G g;\n    g.mgl_zero();\n    g.A = " + argsOf(Stage::Vertex) + ";\n    g.sys = &sys;\n";
    if (K.pdc) e += "    uint mgl_bi = uint(sys.baseInstance);\n";
    e += copyIn;
    for (auto* v : si.builtins) {
        if (v->builtin == BuiltinVar::ViewID) e += "    g.bi_" + v->name + " = mgl_view;\n";
        if (v->builtin == BuiltinVar::VertexID) e += "    g.bi_" + v->name + " = int(mgl_vid);\n";
        if (v->builtin == BuiltinVar::InstanceID) e += "    g.bi_" + v->name + " = int(mgl_iid - mgl_bi);\n";
        if (v->builtin == BuiltinVar::BaseVertex) e += "    g.bi_" + v->name + " = (sys.flags & 16u) ? 0 : int(mgl_bv);\n";
        if (v->builtin == BuiltinVar::BaseInstance) e += "    g.bi_" + v->name + " = int(mgl_bi);\n";
        if (v->builtin == BuiltinVar::DrawID) e += "    g.bi_" + v->name + " = sys.drawID;\n";
        if (v->builtin == BuiltinVar::PointSize) e += "    g.bi_" + v->name + " = sys.pointSize;\n";
    }
    if (K.rasterDiscard) e += "    g.mgl_init();\n    g." + si.mainName + "();\n}\n\n";
    else e += "    g.mgl_init();\n    g." + si.mainName + "();\n    vs::Out v;\n" + indentBy(ro.vertexCopy, 4) + "    return v;\n}\n\n";
    entries_ += e;
    fragInputsAvailable_ = ro.names;
    haveVsOutputs_ = true;
    out_.entryPoints.push_back({"mgl_vs", Stage::Vertex, EntryPoint::Vertex});
    out_.entryPoints.back().usesDrawID = si.bi.count(BuiltinVar::DrawID);
}

void Emitter::emitFS(std::string& o, bool meshInput) {
    prepareStage(Stage::Fragment);
    useStage(Stage::Fragment);
    StageInfo& si = si_[(int)Stage::Fragment];
    // EXT_fragment_shading_rate coarse shading (VariantKey::fsr): every lane of a 2x2 quad runs the shader
    // for one fragment of a 2x2 block of coarse fragments (mgl_fsr_setup); inputs are re-evaluated at
    // that fragment's centre from their planes (fsrLeaves), and each pixel takes the outputs of the lane
    // that shaded its own coarse fragment.
    fsr_ = K.fsr;
    fsrInterp_.clear();
    struct FsrLeaf {
        std::string acc, type, plane;  // plane: interpolant name whose plane G keeps for interpolateAt*
        bool persp, centroid;
    };
    std::vector<FsrLeaf> fsrLeaves;
    std::string fsrPost;  // entry point code after mgl_fsr_setup
    // inputs used with interpolateAt* stay interpolants, reachable from G through mgl_in
    std::set<const Variable*> interpVars;
    {
        std::function<void(const Expr*)> ve = [&](const Expr* e) {
            if (!e) return;
            if (e->kind == EK::Builtin && e->fn->name.compare(0, 13, "interpolateAt") == 0) {
                const Expr* r = e->args[0];
                while (r->kind == EK::Swizzle || r->kind == EK::Index || r->kind == EK::Field) r = r->args[0];
                if (r->kind == EK::Var && r->var->q.storage == Storage::In && r->var->builtin == BuiltinVar::None) interpVars.insert(r->var);
            }
            for (auto* a : e->args) ve(a);
            ve(e->aux);
        };
        std::function<void(const Stmt*)> vs = [&](const Stmt* st) {
            if (!st) return;
            for (auto* b : st->body) vs(b);
            ve(st->expr);
            vs(st->init);
            ve(st->cond);
                ve(st->incr);
            vs(st->then);
            vs(st->els);
            for (auto* v : st->vars) ve(v->init);
        };
        for (auto* f : sc_->reachable) vs(f->body);
    }
    interpLeaf_.clear();
    auto& biByKind = si.bi;
    std::string inS = "struct In {\n", outS = "struct Out {\n", copyIn, copyOut, params;
    bool anyIn = false, anyOut = false;
    // Per-sample shading: forced by the state (GL_SAMPLE_SHADING), by gl_SampleID /
    // gl_SamplePosition, or by sample-qualified inputs. Metal runs a fragment function at
    // sample rate when it takes [[sample_id]].
    bool perSample = K.sampleShading || biByKind.count(BuiltinVar::SampleID) || biByKind.count(BuiltinVar::SamplePosition);
    bool haveSid = false;
    auto needSid = [&]() {
        if (!haveSid) params += ", uint mgl_sid [[sample_id]]";
        haveSid = true;
    };
    std::vector<const Variable*> ins;
    for (auto* v : sc_->globals)
        if (v->q.storage == Storage::In && v->builtin == BuiltinVar::None) ins.push_back(v);
    for (auto& [k, v] : biByKind)
        if (k == BuiltinVar::FragColorIn || k == BuiltinVar::SecondaryColorIn || k == BuiltinVar::TexCoord || k == BuiltinVar::FogFragCoord)
            ins.push_back(v);
    std::set<std::string> names;
    bool spillIn = false;
    std::set<std::string> baryModes;
    for (auto* v : ins) {
        std::string key = varyingKey(v, Stage::Fragment);
        std::vector<std::pair<Type, std::string>> leaves;
        flatten(v->type, "g." + varName(v), leaves);
        splitDoubleLeaves(leaves);
        const Qualifiers& q = v->q;
        for (size_t i = 0; i < leaves.size(); i++) {
            std::string nm = key + "_" + std::to_string(i);
            if (names.count(nm)) continue;
            names.insert(nm);
            if (haveVsOutputs_ && !fragInputsAvailable_.count(nm)) {
                if (v->builtin == BuiltinVar::FragColorIn || v->builtin == BuiltinVar::SecondaryColorIn)
                    copyIn += "    " + leaves[i].second + " = float4(1.0f);\n";
                continue;
            }
            Type lt = leaves[i].first;
            Qualifiers lq = q;
            auto spIt = spillIdx_.find(nm);
            if (v->block) {
                size_t dot = leaves[i].second.find(".m_", 2 + varName(v).size());
                if (dot != std::string::npos) {
                    std::string mn = leaves[i].second.substr(dot + 3);
                    mn = mn.substr(0, mn.find_first_of(".["));
                    int mi = v->block->findMember(mn);
                    if (mi >= 0) lq = v->block->members[mi].q;
                    lq.perprimitive = lq.perprimitive || q.perprimitive;
                }
            }
            if (spIt != spillIdx_.end()) {
                // spilled varying: the primitive's vertex values come from the spill buffer
                if (interpVars.count(v)) fail("interpolateAt*() on a varying past the mesh output budget is not supported");
                size_t NS = spillIdx_.size(), si0 = spIt->second;
                if (!spillIn) {
                    spillIn = true;
                    inS += "    uint3 mgl_spill [[user(mgl_spill), flat]];\n";
                    params += ", constant MGLDrawInfo& D [[buffer(22)]]";
                    std::string ok;
                    for (int k = 0; k < spillIpp_; k++) {
                        std::string sk = "in.mgl_spill[" + std::to_string(k) + "]";
                        copyIn += "    device const uint4* mgl_sr" + std::to_string(k) + " = D.spillBuffer + min(" + sk +
                                  ", D.spillCapacity - 1u) * " + std::to_string(NS) + "u;\n";
                        ok += (k ? " && " : "") + sk + " < D.spillCapacity";
                    }
                    copyIn += "    bool mgl_spok = " + ok + ";\n";
                    anyIn = true;
                }
                std::string tn = mt(lt);
                auto vtx = [&](int k) { return "mgl_upk_" + tn + "(mgl_sr" + std::to_string(k) + "[" + std::to_string(si0) + "])"; };
                std::string val;
                if (lt.base != BT::Float || lq.interp == Interp::Flat || spillIpp_ == 1) {
                    val = vtx(0);  // flat: vertex 0 of the record is the provoking vertex
                } else {
                    if (fsr_) {
                        // coarse shading: barycentrics at the pixel centre, then the value at the fragment's
                        fsrLeaves.push_back({leaves[i].second, mt(lt), "", lq.interp != Interp::NoPerspective, lq.centroid});
                        lq.centroid = false;
                    }
                    std::string mode = std::string(lq.sample ? "sample" : lq.centroid ? "centroid" : "center") +
                                       (lq.interp == Interp::NoPerspective ? "_no_perspective" : "_perspective");
                    if (lq.sample) needSid();
                    std::string bv = "mgl_b_" + mode;
                    if (!baryModes.count(mode)) {
                        baryModes.insert(mode);
                        params += ", float3 " + bv + " [[barycentric_coord, " + mode + "]]";
                    }
                    val = vtx(0) + " * " + bv + ".x + " + vtx(1) + " * " + bv + ".y";
                    if (spillIpp_ == 3) val += " + " + vtx(2) + " * " + bv + ".z";
                }
                copyIn += "    if (mgl_spok) " + leaves[i].second + " = " + val + ";\n";
                continue;
            }
            if (lt.is64()) {
                inS += "    uint2 " + nm + " [[user(" + nm + "), flat]];\n";
                copyIn += "    " + leaves[i].second + " = as_type<" + mt(lt) + ">(in." + nm + ");\n";
                anyIn = true;
                continue;
            }
            // Sample shading evaluates every interpolated input at the invocation's sample.
            if (K.sampleShading && lq.interp != Interp::Flat) lq.sample = true, lq.centroid = false;
            if (lq.sample && lq.interp != Interp::Flat) perSample = true;
            bool fsrPlane = fsr_ && lt.base == BT::Float && lq.interp != Interp::Flat && !lq.perprimitive;
            if (fsrPlane && interpVars.count(v)) {
                // coarse shading: interpolateAt* evaluates the input's plane (mgl_fsr_at)
                bool persp = lq.interp != Interp::NoPerspective;
                inS += "    " + mt(lt) + " " + nm + " [[user(" + nm + ")" + (persp ? "" : ", center_no_perspective") + "]];\n";
                copyIn += "    " + leaves[i].second + " = in." + nm + ";\n";
                interpLeaf_[leaves[i].second.substr(2)] = nm;  // strip "g."
                fsrInterp_[nm] = persp;
                fsrLeaves.push_back({leaves[i].second, mt(lt), nm, persp, lq.centroid});
                anyIn = true;
                continue;
            }
            if (fsrPlane) {
                fsrLeaves.push_back({leaves[i].second, mt(lt), "", lq.interp != Interp::NoPerspective, lq.centroid});
                lq.centroid = false;  // read at the pixel centre
            }
            if (interpVars.count(v) && lt.base == BT::Float && lq.interp != Interp::Flat) {
                std::string mode = lq.interp == Interp::NoPerspective ? "no_perspective" : "perspective";
                inS += "    interpolant<" + mt(lt) + ", interpolation::" + mode + "> " + nm + " [[user(" + nm + ")]];\n";
                std::string at = lq.centroid ? "interpolate_at_centroid()" : "interpolate_at_center()";
                if (lq.sample) {
                    needSid();
                    at = "interpolate_at_sample(mgl_sid)";
                }
                copyIn += "    " + leaves[i].second + " = in." + nm + "." + at + ";\n";
                interpLeaf_[leaves[i].second.substr(2)] = nm;  // strip "g."
                anyIn = true;
                continue;
            }
            inS += "    " + mt(lt) + " " + nm + " [[user(" + nm + ")" + interpAttr(lq, lt) + "]];\n";
            copyIn += "    " + leaves[i].second + " = in." + nm + ";\n";
            anyIn = true;
        }
    }
    bool pdcMask = false, pdcPrim = false;  // VariantKey::pdc: gl_SampleMaskIn / gl_PrimitiveID read MGLPdc
    bool haveFc = false;
    auto needFc = [&]() {
        if (!haveFc) params += ", float4 mgl_fc [[position]]";
        haveFc = true;
    };
    for (auto* v : si.builtins) {
        switch (v->builtin) {
            case BuiltinVar::ViewID:
                if (!biByKind.count(BuiltinVar::Layer)) params += ", uint mgl_layer [[render_target_array_index]]";
                copyIn += "    g.bi_" + v->name + " = mgl_layer;\n";
                break;
            case BuiltinVar::FragCoord: {
                needFc();
                // coarse shading: the centre of the coarse fragment, depth and 1/w from their planes
                std::string fx = fsr_ ? "g.mgl_fe.x" : "mgl_fc.x", fy = fsr_ ? "g.mgl_fe.y" : "mgl_fc.y";
                std::string x = fx, y = fy;
                if (v->q.layout.originUpperLeft) y = "(sys.renderTargetHeight - " + fy + ")";
                if (v->q.layout.pixelCenterInteger) { x = "(" + x + " - 0.5f)"; y = "(" + y + " - 0.5f)"; }
                if (fsr_)
                    fsrPost += "    g.bi_" + v->name + " = float4(" + x + ", " + y + ", g.mgl_fsr_ip(mgl_fc.z, false, g.mgl_d), g.mgl_w0);\n";
                else
                    copyIn += "    g.bi_" + v->name + " = float4(" + x + ", " + y + ", mgl_fc.z, mgl_fc.w);\n";
                break;
            }
            case BuiltinVar::FrontFacing:
                params += ", bool mgl_ff [[front_facing]]";
                copyIn += "    g.bi_" + v->name + " = mgl_ff;\n";
                break;
            case BuiltinVar::PointCoord:
                params += ", float2 mgl_pc [[point_coord]]";
                if (fsr_)
                    fsrPost += "    { float2 mgl_pcr = g.mgl_fsr_ip(mgl_pc, false, g.mgl_d); g.bi_" + v->name +
                               " = float2(mgl_pcr.x, (sys.flags & 2u) != 0u ? mgl_pcr.y : 1.0f - mgl_pcr.y); }\n";
                else
                    copyIn += "    g.bi_" + v->name + " = float2(mgl_pc.x, (sys.flags & 2u) != 0u ? mgl_pc.y : 1.0f - mgl_pc.y);\n";
                break;
            case BuiltinVar::SampleID:
                needSid();
                copyIn += "    g.bi_" + v->name + " = int(mgl_sid);\n";
                break;
            case BuiltinVar::SamplePosition:
                needSid();
                copyIn += "    g.bi_" + v->name + " = get_sample_position(mgl_sid);\n";
                break;
            case BuiltinVar::SampleMaskIn:
                params += ", uint mgl_smi [[sample_mask]]";
                // With per-sample shading each invocation covers only its own sample.
                if (K.pdc) {
                    // ARB_post_depth_coverage: only the samples that passed the depth/stencil tests (marked by the
                    // pre-pass in the coverage attachment)
                    needFc();
                    pdcMask = true;
                    std::string m = "mgl_smi & mgl_pdc_mask(mgl_P, mgl_fc, mgl_P.layered != 0u ? mgl_layer : 0u)";
                    if (perSample) {
                        needSid();
                        m += " & (1u << mgl_sid)";
                    }
                    copyIn += "    g.bi_" + v->name + "[0] = int(" + m + ");\n";
                } else if (fsr_) {
                    fsrPost += "    g.bi_" + v->name + "[0] = int(g.mgl_fsr_smask(mgl_smi));\n";  // all pixels of the coarse fragment
                } else if (perSample) {
                    needSid();
                    copyIn += "    g.bi_" + v->name + "[0] = int(mgl_smi & (1u << mgl_sid));\n";
                } else {
                    copyIn += "    g.bi_" + v->name + "[0] = int(mgl_smi);\n";
                }
                break;
            case BuiltinVar::PrimitiveID:
                if (meshInput) {
                    inS += "    int mgl_primid [[user(mgl_primid), flat]];\n";
                    copyIn += "    g.bi_" + v->name + " = in.mgl_primid;\n";
                    anyIn = true;
                } else {
                    params += ", uint mgl_pid [[primitive_id]]";
                    // ARB_post_depth_coverage draws split per primitive count from MGLPdc::primBase
                    copyIn += "    g.bi_" + v->name + " = int(mgl_pid" + (K.pdc ? " + mgl_P.primBase" : "") + ");\n";
                    pdcPrim = K.pdc;
                }
                break;
            case BuiltinVar::Layer:
                params += ", uint mgl_layer [[render_target_array_index]]";
                copyIn += "    g.bi_" + v->name + " = int(mgl_layer);\n";
                break;
            case BuiltinVar::ViewportIndex:
                params += ", uint mgl_vpi [[viewport_array_index]]";
                copyIn += "    g.bi_" + v->name + " = int(mgl_vpi);\n";
                break;
            case BuiltinVar::HelperInvocation:
                if (fsr_) fsrPost += "    g.bi_" + v->name + " = !g.mgl_fl;\n";
                else copyIn += "    g.bi_" + v->name + " = simd_is_helper_thread();\n";
                break;
            case BuiltinVar::ShadingRate:
                if (fsr_) fsrPost += "    g.bi_" + v->name + " = int(g.mgl_rate);\n";
                else copyIn += "    g.bi_" + v->name + " = 0;\n";  // 1x1
                break;
            case BuiltinVar::ClipDistance:
            case BuiltinVar::CullDistance: {
                std::string key = v->builtin == BuiltinVar::ClipDistance ? "clipd" : "culld";
                int n = v->type.isArray() ? v->type.dims[0] : 1;
                for (int i = 0; i < n; i++) {
                    std::string nm = key + "_" + std::to_string(i);
                    if (haveVsOutputs_ && !fragInputsAvailable_.count(nm)) {
                        copyIn += "    g.bi_" + v->name + "[" + std::to_string(i) + "] = 0.0f;\n";
                        continue;
                    }
                    inS += "    float " + nm + " [[user(" + nm + ")]];\n";
                    copyIn += "    g.bi_" + v->name + "[" + std::to_string(i) + "] = in." + nm + ";\n";
                    if (fsr_) fsrLeaves.push_back({"g.bi_" + v->name + "[" + std::to_string(i) + "]", "float", "", true, false});
                    anyIn = true;
                }
                break;
            }
            default: break;
        }
    }
    if (K.sampleShading) needSid();
    if (pdcMask || pdcPrim) {
        params += ", constant fs::MGLPdc& mgl_P [[buffer(" + std::to_string(kBufPdc) + ")]]";
        if (pdcMask && !biByKind.count(BuiltinVar::Layer) && !biByKind.count(BuiltinVar::ViewID)) params += ", uint mgl_layer [[render_target_array_index]]";
        inS = R"(struct MGLPdc {
    texture2d_ms_array<float> covMS;
    texture2d_array<float> cov;
    uint primBase, layered;
};
// ARB_post_depth_coverage: the samples of this pixel that the pre-pass marked (passed the depth/stencil tests)
inline uint mgl_pdc_mask(constant MGLPdc& P, float4 fc, uint layer) {
    uint2 p = uint2(fc.xy);
    uint n = get_num_samples(), m = 0u;
    if (n <= 1u) return P.cov.read(p, layer).x > 0.5f ? 1u : 0u;
    for (uint s = 0u; s < n; s++)
        if (P.covMS.read(p, layer, s).x > 0.5f) m |= 1u << s;
    return m;
}
)" + inS;
    }
    std::string depthCheck;
    if (K.depthBounds) {
        needFc();
        bool ms = K.depthBounds == 2;
        if (ms) needSid();
        inS = "struct DepthBounds { " + std::string(ms ? "depth2d_ms" : "depth2d") +
              "<float, access::read> tex; float lo, hi; };\n" + inS;
        params += ", constant fs::DepthBounds& db [[buffer(25)]]";
        depthCheck = "    float stored = db.tex.read(uint2(mgl_fc.xy)" + std::string(ms ? ", mgl_sid" : "") +
                     ");\n    if (stored < db.lo || stored > db.hi) discard_fragment();\n";
    }
    bool fragDepth = biByKind.count(BuiltinVar::FragDepth) && sc_->writesFragDepth;
    if (fragDepth) needFc();
    if (fragDepth) copyIn += "    g.bi_gl_FragDepth = mgl_fc.z;\n";
    if (biByKind.count(BuiltinVar::SampleMask)) copyIn += "    g.bi_gl_SampleMask[0] = -1;\n";
    bool color0Float = false;
    std::string color0;
    std::set<std::string> colorDecls;      // outputs with layout(component) share a location
    std::vector<std::string> colorFields;  // Out members taken from the lane that shaded the coarse fragment
    for (auto* v : sc_->globals) {
        if (v->q.storage != Storage::Out || v->builtin != BuiltinVar::None) continue;
        // Outputs the shader never touches are inactive and leave their attachments alone: Unigine's
        // lighting passes declare the G-buffer outputs too but write only s_frag_color.
        auto it = P->fragOutputs.find(v->name);
        if (it == P->fragOutputs.end()) continue;
        bool source1 = K.source1FromLocation1 && it->second.second == 0 && it->second.first <= 1 &&
                       it->second.first + (v->type.isArray() ? v->type.dims[0] : 1) > 1;
        if (!sc_->used.count(v) && !source1) continue;  // the blend still needs its second source
        auto [loc, idx] = it->second;
        int n = v->type.isArray() ? v->type.dims[0] : 1;
        Type et = v->type.stripArrays();
        for (int i = 0; i < n; i++) {
            std::string a = "g." + varName(v) + (v->type.isArray() ? "[" + std::to_string(i) + "]" : "");
            int l = loc + i, x = idx;
            if (K.source1FromLocation1 && l == 1 && x == 0) l = 0, x = 1;  // the second blend source
            std::string fn = "mgl_c" + std::to_string(l) + (x ? "_1" : "");
            std::string vt = vecName(et.base == BT::Double ? BT::Float : et.base, 4);
            const bool first = colorDecls.insert(fn).second;
            anyOut = true;
            if (first) outS += "    " + vt + " " + fn + " [[color(" + std::to_string(l) + ")" + (x ? ", index(1)" : "") + "]];\n";
            const int comp = std::max(0, v->q.layout.component);
            if (comp || !first) {
                if (first) {
                    copyOut += "    o." + fn + " = " + vt + "(0, 0, 0, 1);\n";
                    colorFields.push_back("o." + fn);
                }
                copyOut += "    o." + fn + "." + std::string(kSwz + comp, et.vec) + " = " + a + ";\n";
                if (loc + i == 0 && idx == 0 && et.base == BT::Float) { color0Float = true; color0 = "o." + fn; }
                continue;
            }
            std::string val = a;
            if (et.vec == 1) val = vt + "(" + a + ", 0, 0, 1)";
            else if (et.vec == 2) val = vt + "(" + a + ", 0, 1)";
            else if (et.vec == 3) val = vt + "(" + a + ", 1)";
            copyOut += "    o." + fn + " = " + val + ";\n";
            colorFields.push_back("o." + fn);
            if (loc + i == 0 && idx == 0 && et.base == BT::Float) { color0Float = true; color0 = "o." + fn; }
        }
    }
    if (biByKind.count(BuiltinVar::FragColor)) {
        outS += "    float4 mgl_c0 [[color(0)]];\n";
        copyOut += "    o.mgl_c0 = g.bi_gl_FragColor;\n";
        colorFields.push_back("o.mgl_c0");
        color0Float = true;
        color0 = "o.mgl_c0";
        anyOut = true;
    }
    if (biByKind.count(BuiltinVar::FragData)) {
        int n = biByKind[BuiltinVar::FragData]->type.dims[0];
        for (int i = 0; i < n; i++) {
            if (i == 0 && biByKind.count(BuiltinVar::FragColor)) continue;
            outS += "    float4 mgl_c" + std::to_string(i) + " [[color(" + std::to_string(i) + ")]];\n";
            copyOut += "    o.mgl_c" + std::to_string(i) + " = g.bi_gl_FragData[" + std::to_string(i) + "];\n";
            colorFields.push_back("o.mgl_c" + std::to_string(i));
        }
        color0Float = true;
        color0 = "o.mgl_c0";
        anyOut = true;
    }
    if (fragDepth) {
        const Variable* fd = biByKind[BuiltinVar::FragDepth];
        const char* mode = fd->q.layout.depthLayout == 2 ? "greater" : fd->q.layout.depthLayout == 3 ? "less" : "any";
        outS += std::string("    float mgl_depth [[depth(") + mode + ")]];\n";
        copyOut += "    o.mgl_depth = g.bi_gl_FragDepth;\n";
        anyOut = true;
    }
    if (biByKind.count(BuiltinVar::SampleMask) || K.sampleMask) {
        // gl_SampleMask and GL_SAMPLE_MASK only apply to multisample framebuffers.
        std::string m = biByKind.count(BuiltinVar::SampleMask) ? "uint(g.bi_gl_SampleMask[0])" : "0xffffffffu";
        if (K.sampleMask) m = "(" + m + " & sys.sampleMask & mgl_coverage_mask(sys.sampleCoverage, (sys.flags & 8u) != 0u))";
        outS += "    uint mgl_mask [[sample_mask]];\n";
        copyOut += "    o.mgl_mask = get_num_samples() > 1u ? " + m + " : 0xffffffffu;\n";
        anyOut = true;
    }
    // coarse shading: the primitive's rate (gl_PrimitiveShadingRateEXT of the provoking vertex, 0 if not written)
    if (fsr_) {
        inS += "    int psr_0 [[user(psr_0), flat]];\n";
        anyIn = true;
    }
    outS += "};\n";
    inS += "};\n";
    std::string alpha;
    if (color0Float && sc_->primary->compat)
        alpha = "    if (sys.alphaFunc != 0x0207u && !mgl_alpha_pass(" + color0 + ".a, sys.alphaFunc, sys.alphaRef)) discard_fragment();\n";
    std::string advBlend;
    if (color0Float && (K.advancedBlend & kAdvancedBlendEquationMask)) {
        // KHR_blend_equation_advanced: blend color output 0 with the destination read by framebuffer fetch
        // (fixed-function blending is off for the attachment).
        params += ", float4 mgl_dst [[color(0)]]";
        advBlend = "    " + color0 + " = mgl_blend_advanced(" + color0 + ", mgl_dst, " +
                 std::to_string((K.advancedBlend & kAdvancedBlendEquationMask) - 1) + "u, " +
                 ((K.advancedBlend & kAdvancedBlendNoDstAlpha) ? "true" : "false") + ", " +
                 ((K.advancedBlend & kAdvancedBlendClamp) ? "true" : "false") + ");\n";
    }
    bool useInterp = !interpLeaf_.empty() && !fsr_;
    std::string fsrMembers, fsrMethods;
    if (fsr_) {
        needFc();
        params += ", uint mgl_q [[thread_index_in_quadgroup]], constant fs::MGLFsr& mgl_F [[buffer(" + std::to_string(kBufFsr) + ")]]";
        std::string post = "    g.mgl_fsr_setup(mgl_F, mgl_fc, mgl_q, in.psr_0);\n";
        for (auto& l : fsrLeaves) {
            std::string pf = l.persp ? "true" : "false";
            if (!l.plane.empty()) {
                fsrMembers += "    " + l.type + " mgl_pa_" + l.plane + ", mgl_px_" + l.plane + ", mgl_py_" + l.plane + ";\n";
                post += "    g.mgl_fsr_plane(" + l.acc + ", " + pf + ", g.mgl_pa_" + l.plane + ", g.mgl_px_" + l.plane + ", g.mgl_py_" + l.plane + ");\n";
            }
            post += "    " + l.acc + " = g.mgl_fsr_ip(" + l.acc + ", " + pf + ", " + (l.centroid ? "g.mgl_cd" : "g.mgl_d") + ");\n";
        }
        fsrPost = post + fsrPost;
        inS = R"(struct MGLFsr {
    uint state;  // glsl::MGLFsr
    uint pad;
    texture2d<uint> att;
};
// a combiner operation on log2 fragment sizes: KEEP, REPLACE, MIN, MAX, MUL
inline uint2 mgl_fsr_comb(uint2 a, uint2 b, uint op) {
    switch (op) {
        case 0u: return a;
        case 1u: return b;
        case 2u: return min(a, b);
        case 3u: return max(a, b);
        default: return a + b;
    }
}
)" + inS;
        fsrMembers += R"(    // EXT_fragment_shading_rate coarse shading (mgl_fsr_setup)
    uint mgl_q, mgl_rate, mgl_bp;
    ushort mgl_home, mgl_bl[4];
    bool mgl_fl, mgl_disc;
    float2 mgl_fe, mgl_fcen, mgl_d, mgl_cd, mgl_isz;
    float mgl_sx, mgl_sy, mgl_wn, mgl_wnx, mgl_wny, mgl_w0;
)";
        fsrMethods = R"(    // The effective rate (log2 width/height, clamped to the supported 1x1, 1x2, 2x1 and 2x2), and the lane roles.
    // A 2x2 Metal quad (aligned to even pixels) covers one coarse fragment (2x2), two (2x1, 1x2) or four (1x1).
    // Its four lanes run the shader for a 2x2 block of coarse fragments aligned to even coarse coordinates
    // (mgl_bl: the lane of each block position, mgl_bp: this lane's), which holds the quad's fragments: each
    // fragment with coverage is shaded by a covered lane (helper lanes cannot write memory), the other block
    // positions are helper invocations that serve derivatives and quad operations. mgl_fl: this lane shades a
    // fragment with coverage; mgl_home: the lane that shades the fragment of this lane's pixel.
    void mgl_fsr_setup(constant MGLFsr& F, float4 fc, uint q, int prim) {
        mgl_q = q;
        mgl_disc = false;
        uint2 l = uint2(q & 1u, q >> 1u);
        uint2 p0 = uint2(fc.xy) - l;  // the quad's top-left pixel
        uint st = F.state;
        uint2 r = mgl_fsr_comb(uint2((st >> 2u) & 3u, st & 3u), uint2((uint(prim) >> 2u) & 3u, uint(prim) & 3u), (st >> 4u) & 7u);
        uint2 ar = uint2(0u);
        if ((st & 0x400u) != 0u) {
            // attachment texels cover at least 2x2 pixels (aligned), so one per quad
            uint2 tc = p0 >> uint2((st >> 11u) & 31u, (st >> 16u) & 31u);
            if (tc.x < F.att.get_width() && tc.y < F.att.get_height()) {
                uint v = F.att.read(tc).x;
                ar = uint2((v >> 2u) & 3u, v & 3u);
            }
        }
        r = min(mgl_fsr_comb(r, ar, (st >> 7u) & 7u), uint2(1u));
        mgl_rate = (r.x << 2u) | r.y;
        uint c = simd_is_helper_thread() ? 0u : 1u << q;  // covered lanes of the quad
        c |= quad_shuffle_xor(c, ushort(1));
        c |= quad_shuffle_xor(c, ushort(2));
        uint fm = (r.x != 0u ? 0u : 1u) | (r.y != 0u ? 0u : 2u);  // lane i is in the quad's fragment i & fm
        uint2 cb = uint2(r.x != 0u ? (p0.x >> 1u) & 1u : 0u, r.y != 0u ? (p0.y >> 1u) & 1u : 0u);
        uint off = cb.x | (cb.y << 1u);  // block position of fragment f: f | off
        uint used = 0u, real = 0u;
        for (uint b = 0u; b < 4u; b++) mgl_bl[b] = 4;
        for (uint f = 0u; f < 4u; f++) {
            if ((f & ~fm) != 0u) continue;
            uint lanes = 0u;
            for (uint i = 0u; i < 4u; i++)
                if ((i & fm) == f) lanes |= 1u << i;
            uint cov = lanes & c;
            if (cov == 0u) continue;
            mgl_bl[f | off] = ushort(ctz(cov));
            used |= 1u << ctz(cov);
            real |= 1u << (f | off);
        }
        for (uint b = 0u; b < 4u; b++)
            if (mgl_bl[b] == 4) {
                uint i = ctz(~used & 15u);
                mgl_bl[b] = ushort(i);
                used |= 1u << i;
            }
        mgl_bp = 0u;
        for (uint b = 0u; b < 4u; b++)
            if (mgl_bl[b] == q) mgl_bp = b;
        mgl_fl = ((real >> mgl_bp) & 1u) != 0u;
        mgl_home = mgl_bl[(q & fm) | off];
        float2 sz = float2(1u + r.x, 1u + r.y);
        float2 rc = float2(p0) / sz - float2(cb) + float2(mgl_bp & 1u, mgl_bp >> 1u);  // coarse coordinates
        mgl_fe = (rc + 0.5f) * sz;  // the fragment's centre
        mgl_isz = 1.0f / sz;
        mgl_d = mgl_fe - fc.xy;
        mgl_fcen = mgl_fl ? fc.xy : mgl_fe;  // centroid: the centre of a covered pixel of the fragment
        mgl_cd = mgl_fcen - fc.xy;
        // planes: a value of this lane plus its differences to the horizontal and vertical neighbours
        mgl_sx = l.x != 0u ? -1.0f : 1.0f;
        mgl_sy = l.y != 0u ? -1.0f : 1.0f;
        mgl_wn = fc.w;  // 1/w, affine in window coordinates
        mgl_wnx = (quad_shuffle_xor(fc.w, ushort(1)) - fc.w) * mgl_sx;
        mgl_wny = (quad_shuffle_xor(fc.w, ushort(2)) - fc.w) * mgl_sy;
        mgl_w0 = mgl_wn + mgl_wnx * mgl_d.x + mgl_wny * mgl_d.y;
    }
    // gl_SampleMaskIn: the coverage of every pixel of the fragment, pixel by pixel (lane order)
    uint mgl_fsr_smask(uint smi) {
        uint s = simd_is_helper_thread() ? 0u : smi;
        uint fm = ((mgl_rate & 4u) != 0u ? 0u : 1u) | ((mgl_rate & 1u) != 0u ? 0u : 2u);
        uint n = get_num_samples(), m = 0u, k = 0u;
        for (ushort i = 0; i < 4; i++) {
            uint si = quad_shuffle(s, i);
            if ((i & fm) == (mgl_q & fm)) {
                m |= si << (k * n);
                k++;
            }
        }
        return mgl_fl ? m : 0u;
    }
    // An input at this lane's pixel centre + d: perspective-correct inputs interpolate v/w and 1/w, which
    // are affine in window coordinates.
    template <typename T> T mgl_fsr_ip(T v, bool persp, float2 d) {
        T q = persp ? v * mgl_wn : v;
        T qx = (quad_shuffle_xor(q, ushort(1)) - q) * mgl_sx, qy = (quad_shuffle_xor(q, ushort(2)) - q) * mgl_sy;
        T r = q + qx * d.x + qy * d.y;
        return persp ? r / (mgl_wn + mgl_wnx * d.x + mgl_wny * d.y) : r;
    }
    // The plane of an input around the fragment's centre (interpolateAt*), and its value at offset o.
    template <typename T> void mgl_fsr_plane(T v, bool persp, thread T& a, thread T& x, thread T& y) {
        T q = persp ? v * mgl_wn : v;
        x = (quad_shuffle_xor(q, ushort(1)) - q) * mgl_sx;
        y = (quad_shuffle_xor(q, ushort(2)) - q) * mgl_sy;
        a = q + x * mgl_d.x + y * mgl_d.y;
    }
    template <typename T> T mgl_fsr_at(T a, T x, T y, float2 o, bool persp) {
        T r = a + x * o.x + y * o.y;
        return persp ? r / (mgl_w0 + mgl_wnx * o.x + mgl_wny * o.y) : r;
    }
    // Differences to the neighbouring coarse fragments (mgl_gdx/gdy: what the LOD computation scales by
    // the fragment size), and the derivatives per pixel (dFdx/dFdy: divided by it).
    template <typename T> T mgl_gdx(T v) {
        T n = quad_shuffle(v, mgl_bl[mgl_bp ^ 1u]);
        return (mgl_bp & 1u) != 0u ? v - n : n - v;
    }
    template <typename T> T mgl_gdy(T v) {
        T n = quad_shuffle(v, mgl_bl[mgl_bp ^ 2u]);
        return (mgl_bp & 2u) != 0u ? v - n : n - v;
    }
    template <typename T> T mgl_ddx(T v) { return mgl_gdx(v) * mgl_isz.x; }
    template <typename T> T mgl_ddy(T v) { return mgl_gdy(v) * mgl_isz.y; }
    // textureQueryLod: for each lane in turn, all lanes pass a coordinate whose differences across the quad
    // are that lane's gradients.
    template <typename TT, typename C> float2 mgl_qlod(TT t, sampler s, C c) {
        C gx = mgl_gdx(c), gy = mgl_gdy(c);
        float2 me = float2(mgl_q & 1u, mgl_q >> 1u), r = float2(0.0f);
        for (ushort k = 0; k < 4; k++) {
            float2 o = me - float2(k & 1, k >> 1);
            C syn = quad_shuffle(c, k) + quad_shuffle(gx, k) * o.x + quad_shuffle(gy, k) * o.y;
            float2 lod = float2(t.calculate_clamped_lod(s, syn), t.calculate_unclamped_lod(s, syn));
            if (k == mgl_q) r = lod;
        }
        return r;
    }
    // subgroup quad operations: the simdgroup lane of a block position
    uint mgl_fsr_lane(uint bp, uint sgl) { return (sgl & ~3u) | uint(mgl_bl[bp & 3u]); }
)";
    }
    emitBody(Stage::Fragment, o, inS, (useInterp ? "    thread In* mgl_in;\n" : "") + fsrMembers, fsrMethods);
    if (useInterp) copyIn += "    g.mgl_in = &in;\n";
    if (si.sgLane) {
        params += ", uint mgl_sgl [[thread_index_in_simdgroup]]";
        copyIn += "    g.mgl_sgl = mgl_sgl;\n";
    }
    o += outS + "}  // namespace fs\n\n";
    std::string e;
    // ARB_post_depth_coverage implies early fragment tests
    if (!K.depthBounds && (sc_->inLayout.earlyFragmentTests || sc_->inLayout.postDepthCoverage)) e += "[[early_fragment_tests]]\n";
    e += std::string("fragment ") + (anyOut ? "fs::Out" : "void") + " mgl_fs(";
    if (anyIn) e += "fs::In in [[stage_in]], ";
    // Ordering must cover the argument buffer itself. Decorating only the
    // indirectly accessed resources loses updates on Apple9. Metal requires
    // a device pointer here. Order the entire shader even for unordered sections.
    e += sc_->inLayout.interlock ? "device MGLArgs& A [[buffer(0), raster_order_group(0)]], "
                                 : "constant MGLArgs& A [[buffer(0)]], ";
    e += "constant MGLSys& sys [[buffer(1)]]" + params + ") {\n";
    e += depthCheck;
    e += "    fs::G g;\n    g.mgl_zero();\n    g.A = " + argsOf(Stage::Fragment) + ";\n    g.sys = &sys;\n" + copyIn;
    e += fsrPost;
    e += "    g.mgl_init();\n    g." + si.mainName + "();\n";
    std::string fsrOut;
    if (fsr_) {
        // every pixel takes the outputs (and the discard) of the lane that shaded its coarse fragment
        e += "    bool mgl_dc = quad_shuffle(uint(g.mgl_disc), g.mgl_home) != 0u;\n";
        for (auto& f : colorFields) fsrOut += "    " + f + " = quad_shuffle(" + f + ", g.mgl_home);\n";
        fsrOut += "    if (mgl_dc) discard_fragment();\n";
    }
    if (anyOut) e += "    fs::Out o;\n" + copyOut + fsrOut + alpha + advBlend + "    return o;\n";
    else e += fsrOut;
    e += "}\n\n";
    entries_ += e;
    out_.entryPoints.push_back({"mgl_fs", Stage::Fragment, EntryPoint::Fragment});
    out_.entryPoints.back().colorOnly = !fragDepth && !biByKind.count(BuiltinVar::SampleMask) && !K.sampleMask && alpha.empty() &&
                                        !fsr_ && !K.pdc && !K.depthBounds;
    if (K.pdc) {
        // ARB_post_depth_coverage pre-pass: marks the samples that pass the depth/stencil tests (writes disabled)
        entries_ += "[[early_fragment_tests]]\nfragment float4 mgl_fs_pdc() {\n    return float4(1.0f);\n}\n\n";
        out_.entryPoints.push_back({"mgl_fs_pdc", Stage::Fragment, EntryPoint::Fragment});
    }
    fsr_ = false;
}

void Emitter::emitCS(std::string& o) {
    emitBody(Stage::Compute, o);
    StageInfo& si = si_[(int)Stage::Compute];
    o += "}  // namespace cs\n\n";
    const auto& r = P->refl;
    // The local size is usually absent from the body; state it so kernels that differ only in
    // local size get distinct AIR (Metal's pipeline cache ignores requiredThreadsPerThreadgroup).
    std::string e = "[[max_total_threads_per_threadgroup(" + std::to_string(r.localSize[0] * r.localSize[1] * r.localSize[2]) +
                    ")]] kernel void mgl_cs(constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], uint3 mgl_gid [[thread_position_in_grid]], "
                    "uint3 mgl_lid [[thread_position_in_threadgroup]], uint3 mgl_wid [[threadgroup_position_in_grid]], uint mgl_lidx [[thread_index_in_threadgroup]], "
                    "uint3 mgl_nwg [[threadgroups_per_grid]]";
    if (si.sgLane) e += ", uint mgl_sgl [[thread_index_in_simdgroup]]";
    if (si.bi.count(BuiltinVar::SubgroupID)) e += ", uint mgl_sgid [[simdgroup_index_in_threadgroup]]";
    if (si.bi.count(BuiltinVar::NumSubgroups)) e += ", uint mgl_nsg [[simdgroups_per_threadgroup]]";
    e += ") {\n";
    if (si.hasShared) e += "    threadgroup cs::MGLShared mgl_shared;\n";
    e += "    cs::G g;\n    g.mgl_zero();\n    g.A = &A;\n    g.sys = &sys;\n";
    if (si.hasShared) e += "    g.S = &mgl_shared;\n";
    if (si.sgLane) e += "    g.mgl_sgl = mgl_sgl;\n";
    for (auto* v : si.builtins) {
        switch (v->builtin) {
            case BuiltinVar::NumWorkGroups: e += "    g.bi_" + v->name + " = mgl_nwg;\n"; break;
            case BuiltinVar::WorkGroupID: e += "    g.bi_" + v->name + " = mgl_wid;\n"; break;
            case BuiltinVar::LocalInvocationID: e += "    g.bi_" + v->name + " = mgl_lid;\n"; break;
            case BuiltinVar::GlobalInvocationID: e += "    g.bi_" + v->name + " = mgl_gid;\n"; break;
            case BuiltinVar::LocalInvocationIndex:
                // GL's linearization of the local id (z * X * Y + y * X + x).
                e += "    g.bi_" + v->name + " = (mgl_lid.z * " + std::to_string(r.localSize[1]) + "u + mgl_lid.y) * " +
                     std::to_string(r.localSize[0]) + "u + mgl_lid.x;\n";
                break;
            case BuiltinVar::SubgroupID: e += "    g.bi_" + v->name + " = mgl_sgid;\n"; break;
            case BuiltinVar::NumSubgroups: e += "    g.bi_" + v->name + " = mgl_nsg;\n"; break;
            default: break;
        }
    }
    e += "    g.mgl_init();\n    g." + si.mainName + "();\n}\n\n";
    entries_ += e;
    EntryPoint ep{"mgl_cs", Stage::Compute, EntryPoint::Kernel};
    ep.threadsPerThreadgroup[0] = r.localSize[0];
    ep.threadsPerThreadgroup[1] = r.localSize[1];
    ep.threadsPerThreadgroup[2] = r.localSize[2];
    out_.entryPoints.push_back(ep);
}

// ---------------------------------------------------------------------------
// Geometry shaders on mesh shaders
// ---------------------------------------------------------------------------
static int primVerts(uint32_t prim) {
    switch (prim) {
        case gl::POINTS: return 1;
        case gl::LINES: return 2;
        case gl::LINES_ADJACENCY: return 4;
        case gl::TRIANGLES: return 3;
        case gl::TRIANGLES_ADJACENCY: return 6;
        default: return 0;
    }
}

// Unpacks the per-vertex inputs of the geometry shader (accessor prefix `gp`) for vertex j from
// varying records laid out like `src` (one 16-byte slot per field); `rec` is the expression of
// slot $I of vertex j.
std::string Emitter::gsUnpack(const std::vector<Field>& src, const std::string& rec, const std::string& gp) {
    std::map<std::string, size_t> slot;
    for (size_t i = 0; i < src.size(); i++) slot[src[i].name] = i;
    auto gin = arrayedFields(Stage::Geometry, Storage::In);
    useStage(Stage::Geometry);
    std::string c;
    for (auto& f : gin) {
        auto it = slot.find(f.name);
        if (it == slot.end()) continue;
        std::string r = rec;
        for (size_t p; (p = r.find("$I")) != std::string::npos;) r.replace(p, 2, std::to_string(it->second));
        c += acc(f, gp, "j") + " = mgl_upk_" + mt(f.type) + "(" + r + ");\n";
    }
    return c;
}

// Geometry shader rasterized through a mesh shader. Inputs come from the vertex shader (run per
// input vertex) or, after tessellation, from the TES output records.
void Emitter::emitGeometry(std::string& o, bool fromTes) {
    const Reflection& R = RF(Stage::Geometry);
    int NV = primVerts(R.gsInputPrimitive);
    if (!NV) fail("unsupported geometry shader input primitive");
    uint32_t outPrim = R.gsOutputPrimitive;
    bool points = outPrim == gl::POINTS, lines = outPrim == gl::LINE_STRIP;
    int maxV = std::clamp(R.gsMaxVertices, 1, 256);
    int maxP = points ? maxV : lines ? std::max(1, maxV - 1) : std::max(1, maxV - 2);
    maxP = std::min(maxP, 512);
    std::string topo = points ? "point" : lines ? "line" : "triangle";
    std::vector<Field> vf;
    if (!fromTes) {
        emitBody(Stage::Vertex, o);
        vf = producerFields(Stage::Vertex);
        o += "struct Rec { uint4 s[" + std::to_string(std::max<size_t>(1, vf.size())) + "]; };\n}  // namespace vs\n\n";
    } else {
        vf = tesRec_;
    }
    // geometry stage
    prepareStage(Stage::Geometry);
    StageInfo& gsi = si_[(int)Stage::Geometry];
    bool writesPrimId = gsi.bi.count(BuiltinVar::PrimitiveID) && gsi.bi[BuiltinVar::PrimitiveID]->q.storage == Storage::Out;
    RasterOut ro = rasterOutput(Stage::Geometry, "", true, points, maxV, maxP, points ? 1 : lines ? 2 : 3);
    if (fsReadsPrimitiveId()) {  // per-primitive outputs count against the 124-scalar interface limit
        ro.primStruct += "    int mgl_primid [[user(mgl_primid)]];\n";
        ro.primCopy += std::string("p.mgl_primid = ") + (writesPrimId ? "bi_gl_PrimitiveID" : "mgl_primIn") + ";\n";
    }
    std::string preG = "struct MV {\n" + ro.vertexStruct + "};\nstruct MP {\n" + ro.primStruct + "};\n";
    preG += "using MeshT = mesh<MV, MP, " + std::to_string(maxV) + ", " + std::to_string(maxP) + ", topology::" + topo + ">;\n";
    std::string members = "    thread MeshT* mgl_mo;\n    uint mgl_nv, mgl_np, mgl_strip;\n    int mgl_primIn;\n";
    std::string MV = std::to_string(maxV), MP = std::to_string(maxP);
    int gipp = points ? 1 : lines ? 2 : 3;
    std::string spillV;  // spill record slots of the last three emitted vertices
    if (!ro.spill.empty()) {
        members += "    uint mgl_svs[3];\n    constant MGLDrawInfo* mgl_SD;\n";
        spillV = indentBy(spillVertexCode(ro, "", "mgl_SD->", "mgl_svs[mgl_nv % 3u]"), 8);
    }
    // only vertex stream 0 is rasterized
    std::string m = "    void mgl_EmitVertex(int s) {\n        if (s != 0 || mgl_nv >= " + MV + "u) return;\n        MV v;\n" +
                    indentBy(ro.vertexCopy, 8) + spillV + "        mgl_mo->set_vertex(mgl_nv, v);\n        uint c = mgl_nv++;\n        mgl_strip++;\n";
    auto prim = [&](std::vector<std::string> idx) {
        std::string sp = spillPrimCode(ro, gipp, [&](int k) { return "mgl_svs[(" + idx[k] + ") % 3u]"; });
        return "            MP p;\n" + indentBy(ro.primCopy, 12) + indentBy(sp, 12) + "            mgl_mo->set_primitive(mgl_np, p);\n            mgl_np++;\n";
    };
    if (points)
        m += "        if (mgl_np < " + MP + "u) {\n            mgl_mo->set_index(mgl_np, c);\n" + prim({"c"}) + "        }\n";
    else if (lines)
        m += "        if (mgl_strip >= 2u && mgl_np < " + MP + "u) {\n            mgl_mo->set_index(2u * mgl_np, c);\n"
             "            mgl_mo->set_index(2u * mgl_np + 1u, c - 1u);\n" + prim({"c", "c - 1u"}) + "        }\n";
    else
        m += "        if (mgl_strip >= 3u && mgl_np < " + MP + "u) {\n            uint a = c - 2u, b = c - 1u;\n"
             "            if (((mgl_strip - 3u) & 1u) != 0u) { uint t = a; a = b; b = t; }\n"
             "            mgl_mo->set_index(3u * mgl_np, c);\n            mgl_mo->set_index(3u * mgl_np + 1u, a);\n"
             "            mgl_mo->set_index(3u * mgl_np + 2u, b);\n" + prim({"c", "a", "b"}) + "        }\n";
    m += "    }\n    void mgl_EndPrimitive(int s) { if (s == 0) mgl_strip = 0u; }\n";
    emitBody(Stage::Geometry, o, preG, members, m);
    o += "}  // namespace gs\n\n";
    std::string e = "[[mesh]] void mgl_gs(gs::MeshT mgl_mo, constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], "
                    "constant MGLDrawInfo& D [[buffer(22)]], uint3 mgl_tg [[threadgroup_position_in_grid]], uint mgl_tid [[thread_index_in_threadgroup]]) {\n";
    std::string N = std::to_string(NV);
    std::string loop = "        for (uint j = 0; j < " + N + "u; j++) {\n";
    if (!fromTes) {
        e += "    threadgroup vs::Rec mgl_vin[" + N + "];\n    uint mgl_prim = mgl_tg.x + D.gridBase, mgl_inst = mgl_tg.y;\n";
        e += "    if (mgl_tid < " + N + "u) {\n";
        e += indentBy(runVS("vg", "D.indexBuffer[mgl_prim * " + N + "u + mgl_tid] + uint(D.baseVertex)", "mgl_inst"), 8);
        useStage(Stage::Vertex);
        for (size_t i = 0; i < vf.size(); i++) e += "        mgl_vin[mgl_tid].s[" + std::to_string(i) + "] = " + pk(vf[i], acc(vf[i], "vg.")) + ";\n";
        e += "    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        loop += indentBy(gsUnpack(vf, "mgl_vin[j].s[$I]", "g."), 12);
    } else {
        e += "    uint mgl_prim = mgl_tg.x + D.gridBase;\n";
        loop = "        for (uint j = 0; j < " + std::to_string(std::min(NV, tesIpp_)) + "u; j++) {\n";
        loop += "            device const uint4* r = (device const uint4*)(D.tesVertexOut + D.tesPrimOut[mgl_prim * " + std::to_string(tesIpp_) +
                "u + j] * " + std::to_string(tesRB_) + "u);\n";
        loop += indentBy(gsUnpack(vf, "r[$I]", "g."), 12);
    }
    loop += "        }\n";
    e += "    if (mgl_tid == 0u) {\n";
    e += "        gs::G g = {};\n        g.A = " + argsOf(Stage::Geometry) + ";\n        g.sys = &sys;\n        g.mgl_mo = &mgl_mo;\n        g.mgl_nv = 0u;\n"
         "        g.mgl_np = 0u;\n        g.mgl_strip = 0u;\n        g.mgl_primIn = int(mgl_prim);\n";
    if (!ro.spill.empty()) e += "        g.mgl_SD = &D;\n";
    e += loop;
    useStage(Stage::Geometry);
    for (auto* v : gsi.builtins) {
        if (v->builtin == BuiltinVar::PrimitiveIDIn) e += "        g.bi_" + v->name + " = int(mgl_prim);\n";
        if (v->builtin == BuiltinVar::InvocationID) e += "        g.bi_" + v->name + " = int(mgl_tg.z);\n";
        if (v->builtin == BuiltinVar::PrimitiveID && v->q.storage == Storage::Out) e += "        g.bi_" + v->name + " = int(mgl_prim);\n";
    }
    e += "        g.mgl_init();\n        g." + gsi.mainName + "();\n        mgl_mo.set_primitive_count(g.mgl_np);\n";
    e += "        if (D.stats != nullptr) atomic_fetch_add_explicit(D.stats, g.mgl_np, memory_order_relaxed);  // pipeline statistics\n";
    e += "    }\n}\n\n";
    entries_ += e;
    EntryPoint ep{"mgl_gs", Stage::Geometry, EntryPoint::Mesh};
    ep.threadsPerThreadgroup[0] = NV;
    ep.maxMeshVertices = maxV;
    ep.maxMeshPrimitives = maxP;
    ep.spillRecordBytes = (uint32_t)(16 * ro.spill.size());
    out_.entryPoints.push_back(ep);
    noteSpill(ro, gipp);
    fragInputsAvailable_ = ro.names;
    haveVsOutputs_ = true;
}

// ---------------------------------------------------------------------------
// Vertex shader on a mesh stage (no GS/tessellation): used when the fragment inputs do not fit a classic
// Metal vertex -> fragment interface, so that the excess can be spilled (see rasterOutput). One threadgroup per
// input primitive of the decomposed list, one thread per vertex.
// ---------------------------------------------------------------------------
void Emitter::emitVertexMesh(std::string& o) {
    uint32_t prim = K.primitive;
    bool points = prim == gl::POINTS, lines = prim == gl::LINES || prim == gl::LINES_ADJACENCY;
    bool adj = prim == gl::LINES_ADJACENCY || prim == gl::TRIANGLES_ADJACENCY;
    if (prim != gl::POINTS && prim != gl::LINES && prim != gl::TRIANGLES && !adj) fail("unsupported primitive for a vertex mesh pipeline");
    int NV = points ? 1 : lines ? (adj ? 4 : 2) : (adj ? 6 : 3);
    int ipp = points ? 1 : lines ? 2 : 3;
    // vertices of the rasterized primitive, provoking vertex first (flat inputs read the first mesh vertex)
    std::vector<int> used = points ? std::vector<int>{0} : lines ? (adj ? std::vector<int>{1, 2} : std::vector<int>{0, 1})
                                                                 : (adj ? std::vector<int>{0, 2, 4} : std::vector<int>{0, 1, 2});
    if (K.flatshadeLastVertex) std::rotate(used.begin(), used.end() - 1, used.end());
    emitBody(Stage::Vertex, o);
    o += "}  // namespace vs\n\n";
    RasterOut ro = rasterOutput(Stage::Vertex, "vg.", true, points, NV, 1, ipp);
    if (fsReadsPrimitiveId()) {
        ro.primStruct += "    int mgl_primid [[user(mgl_primid)]];\n";
        ro.primCopy += "p.mgl_primid = int(mgl_prim);\n";
    }
    std::string topo = points ? "point" : lines ? "line" : "triangle";
    o += "struct mgl_VM_V {\n" + ro.vertexStruct + "};\nstruct mgl_VM_P {\n" + ro.primStruct + "};\n";
    o += "using mgl_VM_T = mesh<mgl_VM_V, mgl_VM_P, " + std::to_string(NV) + ", 1, topology::" + topo + ">;\n\n";
    std::string N = std::to_string(NV);
    std::string e = "[[mesh]] void mgl_vsm(mgl_VM_T mgl_mo, constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], "
                    "constant MGLDrawInfo& D [[buffer(22)]], uint3 mgl_tg [[threadgroup_position_in_grid]], "
                    "uint mgl_tid [[thread_index_in_threadgroup]]) {\n";
    e += "    uint mgl_prim = mgl_tg.x + D.gridBase, mgl_inst = mgl_tg.y;\n";
    if (!ro.spill.empty()) e += "    threadgroup uint mgl_svs[" + N + "];\n";
    e += "    if (mgl_tid < " + N + "u) {\n";
    e += indentBy(runVS("vg", "D.indexBuffer[mgl_prim * " + N + "u + mgl_tid] + uint(D.baseVertex)", "mgl_inst"), 8);
    useStage(Stage::Vertex);
    e += "        mgl_VM_V v;\n" + indentBy(ro.vertexCopy, 8);
    e += indentBy(spillVertexCode(ro, "vg.", "D.", "mgl_svs[mgl_tid]"), 8);
    e += "        mgl_mo.set_vertex(mgl_tid, v);\n    }\n";
    if (!ro.spill.empty()) e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    if (mgl_tid == 0u) {\n";
    for (int k = 0; k < ipp; k++) e += "        mgl_mo.set_index(" + std::to_string(k) + ", " + std::to_string(used[k]) + ");\n";
    std::string sp = spillPrimCode(ro, ipp, [&](int k) { return "mgl_svs[" + std::to_string(used[k]) + "]"; });
    e += "        mgl_VM_P p;\n" + indentBy(ro.primCopy, 8) + indentBy(sp, 8);
    e += "        mgl_mo.set_primitive(0, p);\n        mgl_mo.set_primitive_count(1);\n    }\n}\n\n";
    entries_ += e;
    EntryPoint ep{"mgl_vsm", Stage::Vertex, EntryPoint::Mesh};
    ep.threadsPerThreadgroup[0] = NV;
    ep.maxMeshVertices = NV;
    ep.maxMeshPrimitives = 1;
    ep.spillRecordBytes = (uint32_t)(16 * ro.spill.size());
    out_.entryPoints.push_back(ep);
    noteSpill(ro, ipp);
    fragInputsAvailable_ = ro.names;
    haveVsOutputs_ = true;
}

// ---------------------------------------------------------------------------
// Mesh shaders (EXT_mesh_shader): the task shader runs as a Metal object function, the mesh shader as a Metal
// mesh function. Mesh outputs are written to threadgroup memory (they are shared by the workgroup and indexed
// freely); after the shader the workgroup copies the SetMeshOutputsEXT() counts of vertices and primitives
// into the Metal mesh.
// ---------------------------------------------------------------------------
// Size and alignment of a type in MSL (as declared by mt()).
static void mslLayout(const Type& t, uint32_t& size, uint32_t& align) {
    if (!t.dims.empty()) {
        uint32_t es, ea;
        mslLayout(t.elem(), es, ea);
        size = es * (uint32_t)std::max(1, t.dims[0]);
        align = ea;
        return;
    }
    if (t.base == BT::Struct) {
        uint32_t off = 0, al = 1;
        for (auto& m : t.sdef->members) {
            if (m.type.isArray() && m.type.dims[0] == 0) continue;
            uint32_t ms, ma;
            mslLayout(m.type, ms, ma);
            off = (off + ma - 1) / ma * ma + ms;
            al = std::max(al, ma);
        }
        size = std::max<uint32_t>(al, (off + al - 1) / al * al);
        align = al;
        return;
    }
    uint32_t sc = t.is64() ? 8 : t.base == BT::Bool ? 1 : 4;
    auto vecSize = [&](int n) { return n == 1 ? sc : n == 2 ? 2 * sc : 4 * sc; };
    if (t.cols) {
        size = t.cols * vecSize(t.vec);
        align = vecSize(t.vec);
        return;
    }
    size = align = vecSize(t.vec);
}

// Entry point parameters and G initialization of the workgroup built-ins of task / mesh shaders.
std::string Emitter::workgroupBuiltins(Stage st, const int* ls, std::string& params) {
    params += ", uint3 mgl_wid [[threadgroup_position_in_grid]], uint3 mgl_lid [[thread_position_in_threadgroup]], "
              "uint mgl_lidx [[thread_index_in_threadgroup]]";
    std::string c;
    bool nwg = false;
    for (auto* v : si_[(int)st].builtins) {
        std::string m = "    g.bi_" + v->name + " = ";
        switch (v->builtin) {
            case BuiltinVar::NumWorkGroups:
                if (!nwg) params += ", uint3 mgl_nwg [[threadgroups_per_grid]]";
                nwg = true;
                c += m + "mgl_nwg;\n";
                break;
            case BuiltinVar::WorkGroupID: c += m + "mgl_wid;\n"; break;
            case BuiltinVar::LocalInvocationID: c += m + "mgl_lid;\n"; break;
            case BuiltinVar::GlobalInvocationID:
                c += m + "mgl_wid * uint3(" + std::to_string(ls[0]) + "u, " + std::to_string(ls[1]) + "u, " + std::to_string(ls[2]) +
                     "u) + mgl_lid;\n";
                break;
            case BuiltinVar::LocalInvocationIndex:
                c += m + "(mgl_lid.z * " + std::to_string(ls[1]) + "u + mgl_lid.y) * " + std::to_string(ls[0]) + "u + mgl_lid.x;\n";
                break;
            case BuiltinVar::DrawID: c += m + "sys.drawID;\n"; break;
            default: break;
        }
    }
    return c;
}

void Emitter::emitMesh(std::string& o) {
    const Reflection& MR = RF(Stage::Mesh);
    const bool hasTask = SC(Stage::Task).main != nullptr;
    const uint32_t outPrim = MR.meshOutputPrimitive;
    const bool points = outPrim == gl::POINTS, lines = outPrim == gl::LINES;
    const int ipp = points ? 1 : lines ? 2 : 3;
    const int maxV = std::clamp(MR.meshMaxVertices, 1, 256), maxP = std::clamp(MR.meshMaxPrimitives, 1, 256);
    const std::string MV = std::to_string(maxV), MP = std::to_string(maxP);
    uint32_t payloadBytes = 0;

    // ---- task shader -> object function
    if (hasTask) {
        payloadSpace_ = "object_data";
        const int* ls = RF(Stage::Task).taskLocalSize;
        prepareStage(Stage::Task);
        emitBody(Stage::Task, o, "", "    uint3 mgl_tasks;\n", "    void mgl_EmitMeshTasks(uint3 n) { mgl_tasks = n; }\n");
        StageInfo& tsi = si_[(int)Stage::Task];
        o += "}  // namespace ts\n\n";
        std::string params;
        std::string bi = workgroupBuiltins(Stage::Task, ls, params);
        std::string e = "[[object]] void mgl_ts(";
        if (tsi.hasPayload) {
            e += "object_data ts::MGLPayload& mgl_pl [[payload]], ";
            for (auto* v : SC(Stage::Task).globals)
                if (v->q.storage == Storage::TaskPayload) {
                    uint32_t sz, al;
                    mslLayout(v->type, sz, al);
                    payloadBytes = (sz + al - 1) / al * al;
                }
            if (payloadBytes > 16384) fail("taskPayloadSharedEXT variable exceeds GL_MAX_TASK_PAYLOAD_SIZE_EXT (16384 bytes)");
        }
        e += "mesh_grid_properties mgl_mgp, constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]]" + params + ") {\n";
        if (tsi.hasShared) e += "    threadgroup ts::MGLShared mgl_shared;\n";
        e += "    ts::G g;\n    g.mgl_zero();\n    g.A = " + argsOf(Stage::Task) + ";\n    g.sys = &sys;\n    g.mgl_tasks = uint3(0u);\n";
        if (tsi.hasShared) e += "    g.S = &mgl_shared;\n";
        if (tsi.hasPayload) e += "    g.PL = &mgl_pl;\n";
        e += bi;
        // EmitMeshTasksEXT() is called in uniform control flow: the first invocation's counts size the mesh grid.
        // The (always true) sys test works around a Metal compiler crash at pipeline creation: an object function whose
        // only buffer accesses go through pointers loaded from the argument buffer, and that writes its payload, takes
        // down the compiler service (XPC_ERROR_CONNECTION_INTERRUPTED); a read of a directly bound buffer avoids it.
        e += "    g.mgl_init();\n    g." + tsi.mainName + "();\n"
             "    if (mgl_lidx == 0u && sys.depthMode != 0xffffffffu) mgl_mgp.set_threadgroups_per_grid(g.mgl_tasks);\n}\n\n";
        entries_ += e;
        EntryPoint ep{"mgl_ts", Stage::Task, EntryPoint::Object};
        for (int i = 0; i < 3; i++) ep.threadsPerThreadgroup[i] = ls[i];
        ep.payloadBytes = payloadBytes;
        out_.entryPoints.push_back(ep);
    }

    // ---- mesh shader -> mesh function
    const int* ls = MR.meshLocalSize;
    const int NT = ls[0] * ls[1] * ls[2];
    prepareStage(Stage::Mesh);
    useStage(Stage::Mesh);
    StageInfo& msi = si_[(int)Stage::Mesh];
    // accessor of a used member of gl_MeshVerticesEXT / gl_MeshPrimitivesEXT for element `k` ("" when unused)
    auto member = [&](BuiltinVar block, const char* name) -> std::string {
        auto it = msi.bi.find(block);
        if (it == msi.bi.end()) return "";
        const Variable* v = it->second;
        int mi = v->block->findMember(name);
        if (mi < 0 || !msi.usedMembers[v].count(mi)) return "";
        return "g." + meshMemberArray(v, mi) + "[k]";
    };
    auto byName = [&](const char* name) -> const Variable* {
        for (auto* v : msi.builtins)
            if (v->name == name) return v;
        return nullptr;
    };
    std::string vs, vc, ps, pc;  // vertex / primitive struct members and copies
    int vscalars = 4, pscalars = 0;
    vs += "    float4 mgl_pos [[position]];\n";
    std::string pos = member(BuiltinVar::MeshVertices, "gl_Position");
    vc += "v.mgl_pos = " + (pos.empty() ? std::string("float4(0.0f)") : pos) + ";\n";
    vc += "if ((sys.flags & 4u) == 0u) v.mgl_pos.y = -v.mgl_pos.y;\n";
    vc += "if (sys.depthMode == 0u) v.mgl_pos.z = (v.mgl_pos.z + v.mgl_pos.w) * 0.5f;\n";
    if (points) {
        std::string psz = member(BuiltinVar::MeshVertices, "gl_PointSize");
        vs += "    float mgl_psize [[point_size]];\n";
        vc += "v.mgl_psize = " + (psz.empty() ? std::string("sys.pointSize") : "(sys.flags & 1u) != 0u ? " + psz + " : sys.pointSize") + ";\n";
        vscalars++;
    }
    std::string clipD = member(BuiltinVar::MeshVertices, "gl_ClipDistance"), cullD = member(BuiltinVar::MeshVertices, "gl_CullDistance");
    int nclip = clipD.empty() ? 0 : 8, ncull = cullD.empty() ? 0 : 8;
    if (nclip + ncull > 0) {
        vs += "    float mgl_clip [[clip_distance]] [" + std::to_string(nclip + ncull) + "];\n";
        vscalars += nclip + ncull;
    }
    for (int i = 0; i < nclip; i++)
        vc += "v.mgl_clip[" + std::to_string(i) + "] = ((sys.clipDistanceMask >> " + std::to_string(i) + "u) & 1u) != 0u ? " + clipD + "[" +
              std::to_string(i) + "] : 1.0f;\n";
    for (int i = 0; i < ncull; i++)
        vc += "v.mgl_clip[" + std::to_string(nclip + i) + "] = " + cullD + "[" + std::to_string(i) + "] < 0.0f ? -1.0f : 1e20f;\n";
    // per-primitive built-ins
    if (fsReadsPrimitiveId()) {
        std::string pid = member(BuiltinVar::MeshPrimitives, "gl_PrimitiveID");
        ps += "    int mgl_primid [[user(mgl_primid)]];\n";
        pc += "p.mgl_primid = " + (pid.empty() ? std::string("int(k)") : pid) + ";\n";
        pscalars++;
    }
    if (std::string l = member(BuiltinVar::MeshPrimitives, "gl_Layer"); !l.empty()) {
        ps += "    uint mgl_layer [[render_target_array_index]];\n";
        pc += "p.mgl_layer = uint(" + l + ");\n";
        pscalars++;
    }
    if (std::string l = member(BuiltinVar::MeshPrimitives, "gl_ViewportIndex"); !l.empty()) {
        ps += "    uint mgl_vp [[viewport_array_index]];\n";
        pc += "p.mgl_vp = uint(" + l + ");\n";
        pscalars++;
    }
    std::string cull = member(BuiltinVar::MeshPrimitives, "gl_CullPrimitiveEXT");
    // user varyings the fragment shader reads
    std::set<std::string> fsNames = fragmentInputNames();
    bool flatPerVertex = false;  // a flat per-vertex varying reaches the fragment shader
    std::set<std::string> names;
    // EXT_fragment_shading_rate: the primitive's rate, read by the coarse-shading fragment shader
    if (K.fsr) {
        std::string r = member(BuiltinVar::MeshPrimitives, "gl_PrimitiveShadingRateEXT");
        ps += "    int psr_0 [[user(psr_0)]];\n";
        pc += "p.psr_0 = " + (r.empty() ? std::string("0") : r) + ";\n";
        pscalars++;
        names.insert("psr_0");
    }
    for (auto* v : SC(Stage::Mesh).globals) {
        if (v->q.storage != Storage::Out || v->builtin != BuiltinVar::None || !SC(Stage::Mesh).used.count(v)) continue;
        std::vector<Field> f;
        fieldsOfVar(v, Stage::Mesh, true, f);
        for (auto& x : f) {
            if (!fsNames.count(x.name) || !names.insert(x.name).second) continue;
            if (x.type.base == BT::Bool) fail("boolean varyings are not allowed");
            bool dbl = x.type.is64();  // as uint2, see splitDoubleLeaves()
            std::string decl = "    " + (dbl ? std::string("uint2") : mt(x.type)) + " " + x.name + " [[user(" + x.name + ")]];\n";
            std::string val = dbl ? "as_type<uint2>(" + acc(x, "g.", "k") + ")" : acc(x, "g.", "k");
            int n = (dbl ? 2 : 1) * x.type.components();
            if (v->q.perprimitive) {
                ps += decl;
                pc += "p." + x.name + " = " + val + ";\n";
                pscalars += n;
            } else {
                vs += decl;
                vc += "v." + x.name + " = " + val + ";\n";
                vscalars += n;
                if (x.type.base != BT::Float || v->q.interp == Interp::Flat) flatPerVertex = true;
            }
        }
    }
    // Metal: at most 124 unique scalars per vertex + primitive and 32 KB per mesh
    if (vscalars + pscalars > kMeshOutputScalars)
        fail("mesh shader outputs read by the fragment shader exceed 124 scalars per vertex and primitive");
    if (maxV * 4 * vscalars + maxP * (4 * pscalars + 2 * ipp) > kMeshBytes)
        fail("mesh shader outputs exceed the mesh output memory (max_vertices / max_primitives too large for the outputs)");
    if (ps.empty()) ps = "    uint mgl_unused [[user(mgl_unused)]];\n";  // keep the primitive struct non-empty
    std::string topo = points ? "point" : lines ? "line" : "triangle";
    std::string preG = "struct MV {\n" + vs + "};\nstruct MP {\n" + ps + "};\n";
    preG += "using MeshT = mesh<MV, MP, " + MV + ", " + MP + ", topology::" + topo + ">;\n";
    payloadSpace_ = hasTask ? "const object_data" : "thread";
    emitBody(Stage::Mesh, o, preG, "", "    void mgl_SetMeshOutputs(uint nv, uint np) { S->mgl_nv = nv; S->mgl_np = np; }\n");
    o += "}  // namespace ms\n\n";

    std::string params;
    std::string bi = workgroupBuiltins(Stage::Mesh, ls, params);
    std::string e = "[[mesh]] void mgl_ms(ms::MeshT mgl_mo, ";
    if (msi.hasPayload && hasTask) e += "const object_data ms::MGLPayload& mgl_pl [[payload]], ";
    // Ordering must cover the argument buffer itself. Decorating only the
    // indirectly accessed resources loses updates on Apple9. Metal requires
    // a device pointer here. Order the entire shader even for unordered sections.
    e += sc_->inLayout.interlock ? "device MGLArgs& A [[buffer(0), raster_order_group(0)]], "
                                 : "constant MGLArgs& A [[buffer(0)]], ";
    e += "constant MGLSys& sys [[buffer(1)]]" + params + ") {\n";
    e += "    threadgroup ms::MGLShared mgl_shared;\n";
    e += "    if (mgl_lidx == 0u) {\n        mgl_shared.mgl_nv = 0u;\n        mgl_shared.mgl_np = 0u;\n    }\n";
    e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    ms::G g;\n    g.mgl_zero();\n    g.A = " + argsOf(Stage::Mesh) + ";\n    g.sys = &sys;\n    g.S = &mgl_shared;\n";
    if (msi.hasPayload) {
        if (!hasTask) e += "    ms::MGLPayload mgl_pl = {};  // no task shader: the payload is undefined\n";
        e += "    g.PL = &mgl_pl;\n";
    }
    e += bi;
    e += "    g.mgl_init();\n    g." + msi.mainName + "();\n";
    e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    uint nv = min(mgl_shared.mgl_nv, " + MV + "u), np = min(mgl_shared.mgl_np, " + MP + "u);\n";
    e += "    for (uint k = mgl_lidx; k < nv; k += " + std::to_string(NT) + "u) {\n        ms::MV v;\n" + indentBy(vc, 8) +
         "        mgl_mo.set_vertex(k, v);\n    }\n";
    // indices (GL's last-vertex provoking convention rotates flat-shaded primitives)
    const Variable* iv = byName(points ? "gl_PrimitivePointIndicesEXT" : lines ? "gl_PrimitiveLineIndicesEXT" : "gl_PrimitiveTriangleIndicesEXT");
    std::string ixT = points ? "uint" : lines ? "uint2" : "uint3";
    std::string idx = ixT + " ix = min(" + (iv ? "g." + varName(iv) + "[k]" : ixT + "(0u)") + ", " + ixT + "(" + MV + "u - 1u));\n";
    std::vector<std::string> order = points ? std::vector<std::string>{"ix"} : lines ? std::vector<std::string>{"ix.x", "ix.y"}
                                                                                     : std::vector<std::string>{"ix.x", "ix.y", "ix.z"};
    if (K.flatshadeLastVertex && flatPerVertex && !points) std::rotate(order.begin(), order.end() - 1, order.end());
    auto prim = [&](const std::string& slot) {
        std::string c = idx;
        for (int i = 0; i < ipp; i++)
            c += "mgl_mo.set_index(" + slot + " * " + std::to_string(ipp) + "u + " + std::to_string(i) + "u, " + order[i] + ");\n";
        c += "ms::MP p;\n" + (pc.empty() ? std::string("p.mgl_unused = 0u;\n") : pc) + "mgl_mo.set_primitive(" + slot + ", p);\n";
        return c;
    };
    if (cull.empty()) {
        e += "    for (uint k = mgl_lidx; k < np; k += " + std::to_string(NT) + "u) {\n" + indentBy(prim("k"), 8) + "    }\n";
        e += "    if (mgl_lidx == 0u) mgl_mo.set_primitive_count(np);\n";
    } else {
        // gl_CullPrimitiveEXT: compact the kept primitives
        e += "    if (mgl_lidx == 0u) {\n        uint j = 0u;\n        for (uint k = 0u; k < np; k++) {\n            if (" + cull +
             ") continue;\n" + indentBy(prim("j"), 12) + "            j++;\n        }\n        mgl_mo.set_primitive_count(j);\n    }\n";
    }
    e += "}\n\n";
    entries_ += e;
    EntryPoint ep{"mgl_ms", Stage::Mesh, EntryPoint::Mesh};
    for (int i = 0; i < 3; i++) ep.threadsPerThreadgroup[i] = ls[i];
    ep.maxMeshVertices = maxV;
    ep.maxMeshPrimitives = maxP;
    out_.entryPoints.push_back(ep);
    fragInputsAvailable_ = names;
    haveVsOutputs_ = true;
}

// Varying leaf names the fragment shader reads (user inputs and compatibility varyings).
std::set<std::string> Emitter::fragmentInputNames() {
    std::set<std::string> fsNames;
    if (!SC(Stage::Fragment).main) return fsNames;
    Stage keep = stage_;
    prepareStage(Stage::Fragment);
    useStage(Stage::Fragment);
    for (auto* v : sc_->globals) {
        if (v->q.storage != Storage::In || v->builtin != BuiltinVar::None) continue;
        std::vector<std::pair<Type, std::string>> leaves;
        flatten(v->type, "", leaves);
        splitDoubleLeaves(leaves);
        std::string key = varyingKey(v, Stage::Fragment);
        for (size_t i = 0; i < leaves.size(); i++) fsNames.insert(key + "_" + std::to_string(i));
    }
    useStage(keep);
    return fsNames;
}

// ---------------------------------------------------------------------------
// Tessellation: pass 1 = VS + TCS (in the object stage of pass 2, or the mgl_tcs kernel), pass 2 =
// object (patch) + mesh (TES), or TES records (mgl_tes_count / mgl_tes_gen) feeding a geometry shader or
// transform feedback. Patches come from the sub-draw table (MGLDrawInfo::subDraws). emitTessFused: the
// fast path's single vertex function.
// ---------------------------------------------------------------------------
// VS + TCS for patch mgl_patch of sub-draw mgl_sd (grid patch mgl_gp, instance mgl_inst), as thread mgl_tid of
// ts_.threads: writes the control point records and the patch record (levels first: outer[4], inner[2]) to the
// device scratch (recordsTo "device": MGLDrawInfo::tcsVertexOut / tcsPatchOut) or to the payload ("object_data":
// pl.rec, the patch record after ts_.cpsMax control points).
std::string Emitter::tessControlBody(const std::vector<Field>& vf, const std::vector<Field>& recV, const std::vector<Field>& recP,
                                     const std::string& to) {
    bool dev = to == "device";
    std::string ns = std::to_string(ts_.VB / 16) + "u";
    std::string rec = ts_.pieces ? "pl.rec + mgl_lp * " + std::to_string(ts_.NREC) + "u + " : "pl.rec + ";
    auto cpRec = [&](const std::string& cp) {
        return dev ? "device uint4* r = (device uint4*)(D.tcsVertexOut + (mgl_gp * " + ts_.cps + " + " + cp + ") * " + std::to_string(ts_.VB) + "u);\n"
                   : "object_data uint4* r = " + rec + cp + " * " + ns + ";\n";
    };
    std::string lvDecl = dev ? "device float* lv = (device float*)(D.tcsPatchOut + mgl_gp * " + std::to_string(ts_.PB) + "u);\n"
                             : "object_data float* lv = (object_data float*)(" + rec + std::to_string(ts_.cpsMax) + "u * " + ns + ");\n";
    std::string prDecl = to + " uint4* pr = (" + to + " uint4*)((" + to + " uchar*)lv + 32u);\n";
    vsBaseVertex_ = "mgl_sd.baseVertex";
    vsDrawID_ = "int(mgl_sd.drawID)";
    std::string vsRun = runVS("vg", "mgl_sd_vertex(D, mgl_sd, mgl_patch * mgl_pv + mgl_cp)", "mgl_inst");
    vsBaseVertex_ = "D.baseVertex";
    vsDrawID_ = "sys.drawID";
    std::string e;
    if (!ts_.hasTCS) {
        e += "    uint mgl_cp = mgl_tid;\n    if (mgl_cp < mgl_pv) {\n" + indentBy(vsRun, 8);
        useStage(Stage::Vertex);
        e += "        " + cpRec("mgl_cp");
        for (size_t i = 0; i < recV.size(); i++) e += "        r[" + std::to_string(i) + "] = " + pk(recV[i], acc(recV[i], "vg.")) + ";\n";
        e += "    }\n    if (mgl_tid == 0u) {\n        " + lvDecl;
        e += "        for (int i = 0; i < 4; i++) lv[i] = sys.tessDefaultOuter[i];\n        lv[4] = sys.tessDefaultInner[0];\n"
             "        lv[5] = sys.tessDefaultInner[1];\n" + tessMetalFactors() + "    }\n";
        return e;
    }
    int OUTV = ts_.OUTV;
    StageInfo& tsi = si_[(int)Stage::TessControl];
    if (tsi.hasShared && ts_.batched)
        e += "    threadgroup tcs::MGLShared mgl_sh[" + std::to_string(ts_.NB) + "];\n    threadgroup tcs::MGLShared* S = &mgl_sh[mgl_lp];\n";
    else if (tsi.hasShared)
        e += "    threadgroup tcs::MGLShared mgl_sh;\n    threadgroup tcs::MGLShared* S = &mgl_sh;\n";
    auto tin = arrayedFields(Stage::TessControl, Storage::In);
    std::map<std::string, size_t> vsIdx;
    for (size_t i = 0; i < vf.size(); i++) vsIdx[vf[i].name] = i;
    e += "    for (uint mgl_cp = mgl_tid; mgl_cp < mgl_pv; mgl_cp += " + std::to_string(OUTV) + "u) {\n";
    e += indentBy(vsRun, 8);
    for (auto& f : tin) {
        auto it = vsIdx.find(f.name);
        if (it == vsIdx.end()) continue;
        useStage(Stage::Vertex);
        std::string src = acc(vf[it->second], "vg.");
        useStage(Stage::TessControl);
        e += "        " + acc(f, "", "mgl_cp") + " = " + src + ";\n";
    }
    e += "    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    tcs::G g = {};\n    g.A = " + argsOf(Stage::TessControl) + ";\n    g.sys = &sys;\n";
    if (tsi.hasShared) e += "    g.S = S;\n";
    for (auto* v : tsi.builtins) {
        if (v->builtin == BuiltinVar::InvocationID) e += "    g.bi_" + v->name + " = int(mgl_tid);\n";
        if (v->builtin == BuiltinVar::PrimitiveID) e += "    g.bi_" + v->name + " = int(mgl_patch);\n";
        if (v->builtin == BuiltinVar::PatchVerticesIn) e += "    g.bi_" + v->name + " = int(mgl_pv);\n";
    }
    e += "    g.mgl_init();\n    g." + tsi.mainName + "();\n";
    e += "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n";
    useStage(Stage::TessControl);
    const Variable* lo = tsi.bi.count(BuiltinVar::TessLevelOuter) ? tsi.bi[BuiltinVar::TessLevelOuter] : nullptr;
    const Variable* li = tsi.bi.count(BuiltinVar::TessLevelInner) ? tsi.bi[BuiltinVar::TessLevelInner] : nullptr;
    auto level = [&](int i) {
        return i < 4 ? (lo ? varName(lo) + "[" + std::to_string(i) + "]" : std::string("1.0f")) : (li ? varName(li) + "[" + std::to_string(i - 4) + "]" : std::string("1.0f"));
    };
    if (K.tessMetal) {
        // Metal's tessellator drops patches with an outer factor of 0 without running the TES: their records aren't
        // written, and the levels only reach memory when the TES reads them
        const StageCode& es = SC(Stage::TessEval);
        bool tesLevels = es.usedNames.count("gl_TessLevelOuter") || es.usedNames.count("gl_TessLevelInner");
        bool quads = RF(Stage::TessEval).tesPrimitiveMode == gl::QUADS;
        e += "    float mgl_lv[6] = {";
        for (int i = 0; i < 6; i++) e += (i ? ", " : "") + level(i);
        e += "};\n    bool mgl_culled = !(mgl_lv[0] > 0.0f && mgl_lv[1] > 0.0f && mgl_lv[2] > 0.0f" + std::string(quads ? " && mgl_lv[3] > 0.0f" : "") + ");\n";
        e += "    if (!mgl_culled) {\n        " + cpRec("mgl_tid");
        for (size_t i = 0; i < recV.size(); i++) e += "        r[" + std::to_string(i) + "] = " + pk(recV[i], acc(recV[i], "", "mgl_tid")) + ";\n";
        e += "    }\n    if (mgl_tid == 0u) {\n";
        if (tesLevels || !recP.empty()) {
            e += "        if (!mgl_culled) {\n            " + lvDecl;
            if (tesLevels)
                for (int i = 0; i < 6; i++) e += "            lv[" + std::to_string(i) + "] = mgl_lv[" + std::to_string(i) + "];\n";
            e += "            " + prDecl;
            for (size_t i = 0; i < recP.size(); i++) e += "            pr[" + std::to_string(i) + "] = " + pk(recP[i], acc(recP[i], "")) + ";\n";
            e += "        }\n";
        }
        e += std::string("        mgl_tess_metal_factors(D.tessFactors, mgl_gp, mgl_lv, ") + (quads ? "true" : "false") + ");\n    }\n";
        return e;
    }
    e += "    {\n        " + cpRec("mgl_tid");
    for (size_t i = 0; i < recV.size(); i++) e += "        r[" + std::to_string(i) + "] = " + pk(recV[i], acc(recV[i], "", "mgl_tid")) + ";\n";
    e += "    }\n    if (mgl_tid == 0u) {\n        " + lvDecl;
    for (int i = 0; i < 6; i++) e += "        lv[" + std::to_string(i) + "] = " + level(i) + ";\n";
    e += "        " + prDecl;
    for (size_t i = 0; i < recP.size(); i++) e += "        pr[" + std::to_string(i) + "] = " + pk(recP[i], acc(recP[i], "")) + ";\n";
    e += "    }\n";
    return e;
}

// VariantKey::tessMetal: thread 0 of the patch converts the levels `lv` it just stored to Metal's factors.
std::string Emitter::tessMetalFactors() {
    if (!K.tessMetal) return "";
    bool quads = RF(Stage::TessEval).tesPrimitiveMode == gl::QUADS;
    return std::string("        mgl_tess_metal_factors(D.tessFactors, mgl_gp, lv, ") + (quads ? "true" : "false") + ");\n";
}

void Emitter::emitTessControlPass(std::string& o) {
    const Reflection& R = RF(Stage::TessEval);
    ts_.hasTCS = SC(Stage::TessControl).main != nullptr;
    int OUTV = ts_.hasTCS ? RF(Stage::TessControl).tcsOutputVertices : 0;
    ts_.OUTV = OUTV;
    if (ts_.hasTCS && (OUTV < 1 || OUTV > 32)) fail("invalid tessellation control output vertex count");
    // VS
    emitBody(Stage::Vertex, o);
    auto vf = producerFields(Stage::Vertex);
    o += "}  // namespace vs\n\n";
    // TCS
    std::vector<Field> recV, recP;
    if (ts_.hasTCS) {
        emitBody(Stage::TessControl, o);
        o += "}  // namespace tcs\n\n";
        recV = arrayedFields(Stage::TessControl, Storage::Out);
        recP = patchFields(Stage::TessControl, Storage::Out);
    } else {
        recV = vf;
    }
    ts_.VB = 16 * std::max<size_t>(1, recV.size());
    ts_.PB = 32 + 16 * recP.size();
    ts_.vslot.clear();
    ts_.pslot.clear();
    for (size_t i = 0; i < recV.size(); i++) ts_.vslot[recV[i].name] = i;
    for (size_t i = 0; i < recP.size(); i++) ts_.pslot[recP[i].name] = i;
    ts_.cps = ts_.hasTCS ? std::to_string(OUTV) + "u" : "D.patchVertices";
    ts_.threads = ts_.hasTCS ? OUTV : 32;
    ts_.cpsMax = ts_.hasTCS ? OUTV : 32;  // gl_MaxPatchVertices
    // Rasterized tessellation runs VS + TCS in the object stage of the TES pipeline when the patch fits the
    // payload (Metal: 16 KB), so the draw stays in the render pass; otherwise (and for the counted passes of
    // geometry shaders / transform feedback) pass 1 is the mgl_tcs kernel.
    bool gs = stageMask_ & (1u << (int)Stage::Geometry);
    size_t payload = (ts_.hasTCS ? std::max(kTessPayloadHeader, tessBatchHeader(1)) : kTessPayloadHeader) + (size_t)ts_.cpsMax * ts_.VB + ts_.PB;
    ts_.inObject = K.kind == PipelineKind::Tessellation && !gs && !K.tessComputePass && !K.tessMetal && payload <= 16384;
    ts_.NREC = (size_t)ts_.cpsMax * (ts_.VB / 16) + ts_.PB / 16;
    ts_.NB = 1;
    ts_.pieces = ts_.inObject && ts_.hasTCS;
    if (ts_.pieces && R.tessBatchable) {
        // as many patches as fit 32 threads, the 16 KB payload and (their TES inputs) the mesh threadgroup memory
        int nb = std::min(32 / OUTV, kTessMaxBatch);
        while (nb > 1 && (tessBatchHeader(nb) + nb * ts_.NREC * 16 > 16384 || nb * ts_.NREC * 16 > 12288)) nb--;
        ts_.NB = nb;
    }
    if (K.tessMetal && ts_.hasTCS && R.tessBatchable) {
        // the mgl_tcs kernel of Metal's tessellator: as many patches as fit 256 threads (eight SIMD groups) and the
        // threadgroup memory. One SIMD group per threadgroup, as Apple's GL driver does, left the pre-pass a fifth
        // slower: displacebench 2.32 -> 1.93 ms/frame GPU, Heaven 131.6 -> 134.4 fps (2026-10-19, M4 Pro).
        int nb = std::max(1, 256 / OUTV);
        while (nb > 1 && nb * ts_.NREC * 16 > 16384) nb--;
        ts_.NB = nb;
    }
    ts_.batched = ts_.pieces || ts_.NB > 1;
    if (ts_.batched) ts_.threads = ts_.NB * OUTV;
    std::string prefix = "    uint mgl_gpatch = mgl_tg.x + D.gridBase, mgl_inst = mgl_tg.y, mgl_gp = mgl_inst * D.primitiveCount + mgl_gpatch, mgl_pv = D.patchVertices;\n"
                         "    device const MGLSubDraw& mgl_sd = D.subDraws[mgl_sd_find(D, mgl_gpatch)];\n"
                         "    uint mgl_patch = mgl_gpatch - mgl_sd.firstPatch;\n";
    if (ts_.batched) {
        // threads past the draw's last patch repeat it (barrier() needs every thread) and their patch is dropped
        std::string sO = std::to_string(OUTV) + "u";
        prefix = "    uint mgl_lp = mgl_tid0 / " + sO + ", mgl_tid = mgl_tid0 % " + sO + ";\n"
                 "    uint mgl_gpatch0 = D.gridBase + mgl_tg.x * " + std::to_string(ts_.NB) + "u + mgl_lp;\n"
                 "    bool mgl_valid = mgl_gpatch0 < D.primitiveCount;\n"
                 "    uint mgl_gpatch = min(mgl_gpatch0, D.primitiveCount - 1u), mgl_inst = mgl_tg.y, mgl_gp = mgl_inst * D.primitiveCount + mgl_gpatch, "
                 "mgl_pv = D.patchVertices;\n"
                 "    device const MGLSubDraw& mgl_sd = D.subDraws[mgl_sd_find(D, mgl_gpatch)];\n"
                 "    uint mgl_patch = mgl_gpatch - mgl_sd.firstPatch;\n";
    }
    if (ts_.inObject) {
        ts_.objBody = prefix + tessControlBody(vf, recV, recP, "object_data");
    } else {
        std::string e = "kernel void mgl_tcs(constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], constant MGLDrawInfo& D [[buffer(22)]], "
                        "uint3 mgl_tg [[threadgroup_position_in_grid]], uint " + std::string(ts_.batched ? "mgl_tid0" : "mgl_tid") +
                        " [[thread_index_in_threadgroup]]) {\n";
        e += prefix + tessControlBody(vf, recV, recP, "device") + "}\n\n";
        entries_ += e;
        EntryPoint k1{"mgl_tcs", Stage::TessControl, EntryPoint::Kernel};
        k1.threadsPerThreadgroup[0] = ts_.threads;
        k1.patchesPerObjectGroup = (uint32_t)ts_.NB;
        out_.entryPoints.push_back(k1);
    }
    // tessellator configuration shared by the TES passes
    uint32_t pm = R.tesPrimitiveMode;
    uint32_t domain = pm == gl::TRIANGLES ? 0 : pm == gl::QUADS ? 1 : 2;
    uint32_t spacing = R.tesSpacing == gl::FRACTIONAL_EVEN ? 1 : R.tesSpacing == gl::FRACTIONAL_ODD ? 2 : 0;
    ts_.setup = "mgl_tess_setup(" + std::to_string(domain) + "u, " + std::to_string(spacing) + "u, " + (R.tesPointMode ? "1u" : "0u") + ", " +
                (R.tesOrder == gl::CW ? "0u" : "1u") + ", float4(lv[0], lv[1], lv[2], lv[3]), float2(lv[4], lv[5]))";
    tesIpp_ = R.tesPointMode ? 1 : domain == 2 ? 2 : 3;
}

// TES input loading. Control points: loop over j (threads of the threadgroup), `rec` declares `r`,
// the records of control point j; patch data and levels: statements for one thread (expects `lv` =
// the patch record in address space `space`).
std::string Emitter::tesDeviceRecord(const std::string& gp, const std::string& cps) {
    return "device const uint4* r = (device const uint4*)(D.tcsVertexOut + (" + gp + " * " + cps + " + j) * " + std::to_string(ts_.VB) + "u);\n";
}

std::string Emitter::tesLoadControlPoints(const std::string& rec, const std::string& cps, int NT) {
    return "for (uint j = mgl_tid; j < " + cps + "; j += " + std::to_string(NT) + "u) {\n    " + rec + indentBy(tesControlPointLoads("j"), 4) + "}\n";
}

// Statements loading control point `j` of the TES inputs from the records `r`.
std::string Emitter::tesControlPointLoads(const std::string& j) {
    useStage(Stage::TessEval);
    std::string e;
    for (auto& f : arrayedFields(Stage::TessEval, Storage::In)) {
        auto it = ts_.vslot.find(f.name);
        if (it == ts_.vslot.end()) continue;
        e += acc(f, "", j) + " = mgl_upk_" + mt(f.type) + "(r[" + std::to_string(it->second) + "]);\n";
    }
    return e;
}

std::string Emitter::tesLoadPatch(const std::string& space) {
    useStage(Stage::TessEval);
    StageInfo& esi = si_[(int)Stage::TessEval];
    std::string e;
    if (esi.bi.count(BuiltinVar::TessLevelOuter))
        for (int i = 0; i < 4; i++) e += varName(esi.bi[BuiltinVar::TessLevelOuter]) + "[" + std::to_string(i) + "] = lv[" + std::to_string(i) + "];\n";
    if (esi.bi.count(BuiltinVar::TessLevelInner))
        for (int i = 0; i < 2; i++) e += varName(esi.bi[BuiltinVar::TessLevelInner]) + "[" + std::to_string(i) + "] = lv[" + std::to_string(4 + i) + "];\n";
    auto epin = patchFields(Stage::TessEval, Storage::In);
    e += space + " const uint4* pr = (" + space + " const uint4*)((" + space + " const uchar*)lv + 32u);\n";
    for (auto& f : epin) {
        auto it = ts_.pslot.find(f.name);
        if (it == ts_.pslot.end()) continue;
        e += acc(f, "") + " = mgl_upk_" + mt(f.type) + "(pr[" + std::to_string(it->second) + "]);\n";
    }
    return e;
}

// Runs the TES for one domain point into `tes::G g`.
std::string Emitter::tesRun(const std::string& coord, const std::string& patch, const std::string& cps) {
    useStage(Stage::TessEval);
    StageInfo& esi = si_[(int)Stage::TessEval];
    std::string e = "tes::G g = {};\ng.A = " + argsOf(Stage::TessEval) + ";\ng.sys = &sys;\n";
    if (esi.hasShared) e += "g.S = S;\n";
    for (auto* v : esi.builtins) {
        if (v->builtin == BuiltinVar::TessCoord) e += "g.bi_" + v->name + " = " + coord + ";\n";
        if (v->builtin == BuiltinVar::PrimitiveID) e += "g.bi_" + v->name + " = int(" + patch + ");\n";
        if (v->builtin == BuiltinVar::PatchVerticesIn) e += "g.bi_" + v->name + " = int(" + cps + ");\n";
    }
    return e + "g.mgl_init();\ng." + esi.mainName + "();\n";
}

void Emitter::emitTessEvalMesh(std::string& o) {
    const Reflection& R = RF(Stage::TessEval);
    bool points = R.tesPointMode;
    bool isolines = R.tesPrimitiveMode != gl::TRIANGLES && R.tesPrimitiveMode != gl::QUADS;
    std::string topo = points ? "point" : isolines ? "line" : "triangle";
    int ipp = tesIpp_;
    // One SIMD-group per mesh threadgroup: most units (and groups of them) have far fewer than 64 vertices.
    const int MAXV = ts_.pieces ? kTessPiece + 2 : 130, MAXP = ts_.pieces ? kTessPiece : 128, NT = 32;
    std::string sPB = std::to_string(ts_.PB) + "u";
    prepareStage(Stage::TessEval);
    StageInfo& esi = si_[(int)Stage::TessEval];
    RasterOut ro = rasterOutput(Stage::TessEval, "g.", true, points, MAXV, MAXP, ipp);
    if (fsReadsPrimitiveId()) {
        ro.primStruct += "    int mgl_primid [[user(mgl_primid)]];\n";
        ro.primCopy += "p.mgl_primid = int(pl.patch);\n";
    }
    // gl_Layer / gl_ViewportIndex (ARB_shader_viewport_layer_array) are per primitive while the TES runs
    // per vertex: the vertex loop saves them and each primitive takes its first vertex's value.
    std::string perVertexSave, perVertexDecl;
    for (const char* bi : {"gl_Layer", "gl_ViewportIndex"}) {
        std::string src = std::string("g.bi_") + bi, arr = std::string("mgl_pv_") + bi;
        size_t at = ro.primCopy.find(src);
        if (at == std::string::npos) continue;
        ro.primCopy.replace(at, src.size(), arr + "[mgl_idx[k * " + std::to_string(ipp) + "u]]");
        perVertexDecl += "    threadgroup int " + arr + "[" + std::to_string(MAXV) + "];\n";
        perVertexSave += arr + "[k] = " + src + ";\n";
    }
    std::string preG = "struct MV {\n" + ro.vertexStruct + "};\nstruct MP {\n" + ro.primStruct + "};\n";
    preG += "using MeshT = mesh<MV, MP, " + std::to_string(MAXV) + ", " + std::to_string(MAXP) + ", topology::" + topo + ">;\n";
    emitBody(Stage::TessEval, o, preG);
    o += "}  // namespace tes\n\n";
    if (ts_.pieces) {
        emitTessEvalMeshBatched(o, ro, perVertexDecl, perVertexSave, MAXV, MAXP, NT);
        return;
    }
    // Object stage: one threadgroup per patch. With ts_.inObject it runs VS + TCS and passes the control
    // points and the patch record in the payload; otherwise they come from the mgl_tcs kernel's records.
    // It packs the patch's units (mgl_tess_unit) into groups that fit one mesh threadgroup (<= MAXV vertices,
    // <= MAXP primitives); mesh threadgroup g generates units gstart[g] .. gstart[g + 1] - 1.
    std::string ns = std::to_string(ts_.VB / 16) + "u";
    size_t nrec = (size_t)ts_.cpsMax * (ts_.VB / 16) + ts_.PB / 16;
    o += "struct mgl_TPayload {\n    uint gp, patch, inst, cps;\n    mgl_tess T;\n    uint groups;\n    ushort gstart[" +
         std::to_string(kTessMaxUnits + 1) + "];\n";
    if (ts_.inObject) o += "    uint4 rec[" + std::to_string(nrec) + "];\n";
    o += "};\n\n";
    std::string e = "[[object]] void mgl_tes_obj(object_data mgl_TPayload& pl [[payload]], mesh_grid_properties mgp, ";
    if (ts_.inObject) e += "constant MGLArgs& A [[buffer(0)]], ";
    e += "constant MGLSys& sys [[buffer(1)]], constant MGLDrawInfo& D [[buffer(22)]], uint3 mgl_tg [[threadgroup_position_in_grid]], "
         "uint mgl_tid [[thread_index_in_threadgroup]]) {\n";
    if (ts_.inObject) {
        e += ts_.objBody + "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_object_data);\n    if (mgl_tid != 0u) return;\n";
        e += "    object_data const float* lv = (object_data const float*)(pl.rec + " + std::to_string(ts_.cpsMax) + "u * " + ns + ");\n";
        e += "    pl.gp = mgl_gp;\n    pl.patch = mgl_patch;\n    pl.inst = mgl_inst;\n    pl.cps = " + (ts_.hasTCS ? ts_.cps : std::string("mgl_pv")) + ";\n";
    } else {
        e += "    if (mgl_tid != 0u) return;\n";
        e += "    uint mgl_gpatch = mgl_tg.x + D.gridBase, gp = mgl_tg.y * D.primitiveCount + mgl_gpatch;\n";
        e += "    device const float* lv = (device const float*)(D.tcsPatchOut + gp * " + sPB + ");\n";
        e += "    pl.gp = gp;\n    pl.patch = mgl_gpatch - D.subDraws[mgl_sd_find(D, mgl_gpatch)].firstPatch;\n    pl.inst = mgl_tg.y;\n    pl.cps = " + ts_.cps + ";\n";
    }
    e += "    mgl_tess T = " + ts_.setup + ";\n    pl.T = T;\n";
    e += "    uint mgl_g = 0u, mgl_gnv = 0u, mgl_gnp = 0u;\n    pl.gstart[0] = 0;\n";
    e += "    for (uint u = 0; u < T.units; u++) {\n        uint2 sz = mgl_tess_unit_size(T, u);\n";
    e += "        if (u > uint(pl.gstart[mgl_g]) && (mgl_gnv + sz.x > " + std::to_string(MAXV) + "u || mgl_gnp + sz.y > " + std::to_string(MAXP) +
         "u)) {\n            mgl_g++;\n            pl.gstart[mgl_g] = ushort(u);\n            mgl_gnv = 0u;\n            mgl_gnp = 0u;\n        }\n";
    e += "        mgl_gnv += sz.x;\n        mgl_gnp += sz.y;\n    }\n";
    e += "    pl.gstart[mgl_g + 1u] = ushort(T.units);\n    pl.groups = T.units != 0u ? mgl_g + 1u : 0u;\n";
    e += "    mgp.set_threadgroups_per_grid(uint3(pl.groups, 1u, 1u));\n}\n\n";
    e += "[[mesh]] void mgl_tes(tes::MeshT mgl_mo, const object_data mgl_TPayload& pl [[payload]], constant MGLArgs& A [[buffer(0)]], "
         "constant MGLSys& sys [[buffer(1)]], constant MGLDrawInfo& D [[buffer(22)]], uint3 mgl_tg [[threadgroup_position_in_grid]], "
         "uint mgl_tid [[thread_index_in_threadgroup]]) {\n";
    if (esi.hasShared) e += "    threadgroup tes::MGLShared mgl_sh;\n    threadgroup tes::MGLShared* S = &mgl_sh;\n";
    e += "    threadgroup float3 mgl_co[" + std::to_string(MAXV) + "];\n    threadgroup float mgl_tp[" + std::to_string(MAXV) + "];\n";
    e += "    threadgroup ushort mgl_idx[" + std::to_string(MAXP * 3) + "];\n    threadgroup uint mgl_cnt[2];\n" + perVertexDecl;
    e += "    threadgroup ushort mgl_uv[" + std::to_string(kTessMaxUnits + 1) + "], mgl_up[" + std::to_string(kTessMaxUnits + 1) + "];\n";
    if (ts_.inObject) {
        e += "    object_data const float* lv = (object_data const float*)(pl.rec + " + std::to_string(ts_.cpsMax) + "u * " + ns + ");\n";
        e += indentBy(tesLoadControlPoints("object_data const uint4* r = pl.rec + j * " + ns + ";\n", "pl.cps", NT), 4);
        e += "    if (mgl_tid == 0u) {\n" + indentBy(tesLoadPatch("object_data"), 8);
    } else {
        e += "    device const float* lv = (device const float*)(D.tcsPatchOut + pl.gp * " + sPB + ");\n";
        e += indentBy(tesLoadControlPoints(tesDeviceRecord("pl.gp", "pl.cps"), "pl.cps", NT), 4);
        e += "    if (mgl_tid == 0u) {\n" + indentBy(tesLoadPatch(), 8);
    }
    // The group's units are generated in parallel: thread 0 lays out where each unit's vertices and
    // primitives go, then every thread computes vertices, then primitives (mgl_tess_unit_vertex / _prim,
    // identical to mgl_tess_unit's serial output).
    std::string sipp = std::to_string(ipp) + "u";
    e += "        uint u0 = pl.gstart[mgl_tg.x], nu = uint(pl.gstart[mgl_tg.x + 1u]) - u0;\n";
    e += "        mgl_tess T0 = pl.T;\n        mgl_uv[0] = 0;\n        mgl_up[0] = 0;\n";
    e += "        for (uint i = 0; i < nu; i++) {\n            uint2 sz = mgl_tess_unit_size(T0, u0 + i);\n";
    e += "            mgl_uv[i + 1u] = ushort(mgl_uv[i] + sz.x);\n            mgl_up[i + 1u] = ushort(mgl_up[i] + sz.y);\n        }\n";
    e += "        mgl_cnt[0] = nu;\n    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    mgl_tess T = pl.T;\n    uint u0 = pl.gstart[mgl_tg.x], nu = mgl_cnt[0], nv = mgl_uv[nu], np = mgl_up[nu];\n";
    e += "    for (uint k = mgl_tid; k < nv; k += " + std::to_string(NT) + "u) {\n";
    e += "        uint i = 0u;\n        while (uint(mgl_uv[i + 1u]) <= k) i++;\n";
    e += "        float t;\n        mgl_co[k] = mgl_tess_unit_vertex(T, u0 + i, k - mgl_uv[i], t);\n        mgl_tp[k] = t;\n    }\n";
    e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    for (uint m = mgl_tid; m < np; m += " + std::to_string(NT) + "u) {\n";
    e += "        uint i = 0u;\n        while (uint(mgl_up[i + 1u]) <= m) i++;\n";
    e += "        uint3 t = mgl_tess_unit_prim(T, u0 + i, m - mgl_up[i], mgl_co + mgl_uv[i], mgl_tp + mgl_uv[i]);\n";
    e += "        for (uint c = 0; c < " + sipp + "; c++) mgl_idx[m * " + sipp + " + c] = ushort(t[c] + mgl_uv[i]);\n    }\n";
    e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    if (!ro.spill.empty()) e += "    threadgroup uint mgl_svs[" + std::to_string(MAXV) + "];\n";
    e += "    for (uint k = mgl_tid; k < nv; k += " + std::to_string(NT) + "u) {\n";
    e += indentBy(tesRun("mgl_co[k]", "pl.patch", "pl.cps"), 8);
    e += "        tes::MV v;\n" + indentBy(ro.vertexCopy, 8) + indentBy(perVertexSave, 8);
    e += indentBy(spillVertexCode(ro, "g.", "D.", "mgl_svs[k]"), 8);
    e += "        mgl_mo.set_vertex(k, v);\n    }\n";
    if (!ro.spill.empty() || !perVertexSave.empty()) e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    for (uint k = mgl_tid; k < np * " + std::to_string(ipp) + "u; k += " + std::to_string(NT) + "u) mgl_mo.set_index(k, mgl_idx[k]);\n";
    std::string sp = spillPrimCode(ro, ipp, [&](int k) {
        return "mgl_svs[mgl_idx[k * " + std::to_string(ipp) + "u + " + std::to_string(k) + "u]]";
    });
    e += "    for (uint k = mgl_tid; k < np; k += " + std::to_string(NT) + "u) {\n        tes::MP p;\n" + indentBy(ro.primCopy, 8) +
         indentBy(sp, 8) + "        mgl_mo.set_primitive(k, p);\n    }\n";
    e += "    if (mgl_tid == 0u) {\n        mgl_mo.set_primitive_count(np);\n"
         "        if (D.stats != nullptr) {  // pipeline statistics: TES invocations, tessellated primitives\n"
         "            atomic_fetch_add_explicit(D.stats + 1, nv, memory_order_relaxed);\n"
         "            atomic_fetch_add_explicit(D.stats + 2, np, memory_order_relaxed);\n        }\n    }\n}\n\n";
    entries_ += e;
    EntryPoint obj{"mgl_tes_obj", Stage::TessEval, EntryPoint::Object};
    obj.payloadBytes = (uint32_t)(kTessPayloadHeader + (ts_.inObject ? 16 * nrec : 0));
    if (ts_.inObject) obj.threadsPerThreadgroup[0] = ts_.threads;
    out_.entryPoints.push_back(obj);
    EntryPoint ms{"mgl_tes", Stage::TessEval, EntryPoint::Mesh};
    ms.threadsPerThreadgroup[0] = NT;
    ms.maxMeshVertices = MAXV;
    ms.maxMeshPrimitives = MAXP;
    ms.spillRecordBytes = (uint32_t)(16 * ro.spill.size());
    out_.entryPoints.push_back(ms);
    noteSpill(ro, ipp);
    fragInputsAvailable_ = ro.names;
    haveVsOutputs_ = true;
}

// Tessellation with VS + TCS in the object stage (ts_.pieces): the object stage runs VS + TCS for ts_.NB patches (thread
// t: patch t / OUTV, invocation t % OUTV; NB > 1 needs Reflection::tessBatchable), sets up each patch's tessellation and
// packs the pieces of all of them (units split into runs of <= kTessPiece primitives, mgl_tess_piece_*), in order, into
// mesh threadgroups of <= MAXV vertices / MAXP primitives; payload gdesc[g] is mesh threadgroup g's first piece. A mesh
// threadgroup may hold pieces of several patches: each has its own TES shared state (inputs, levels) and each vertex
// runs the TES with its patch's. Small mesh threadgroups (kTessPiece + 2 vertices) let more of them run at once.
void Emitter::emitTessEvalMeshBatched(std::string& o, RasterOut& ro, const std::string& perVertexDecl, const std::string& perVertexSave,
                                      int MAXV, int MAXP, int NT) {
    StageInfo& esi = si_[(int)Stage::TessEval];
    const int NB = ts_.NB, ipp = tesIpp_;
    std::string sNB = std::to_string(NB) + "u", sNREC = std::to_string(ts_.NREC) + "u", ns = std::to_string(ts_.VB / 16) + "u";
    std::string sipp = std::to_string(ipp) + "u", sNT = std::to_string(NT) + "u";
    std::string lvAt = std::to_string(ts_.cpsMax) + "u * " + ns;
    o += "struct mgl_TPayload {\n    uint inst, groups;\n    uint patch[" + std::to_string(NB) + "];\n    mgl_tess T[" + std::to_string(NB) +
         "];\n    ushort gdesc[" + std::to_string(NB * kTessMaxPieces + 1) + "];\n";
    o += "    uint4 rec[" + std::to_string(NB * ts_.NREC) + "];\n};\n\n";
    // gdesc[g]: the first piece of mesh threadgroup g as patch << 11 | unit << 2 | piece (units < 512, pieces < 4);
    // gdesc[groups] = NB << 11. A group runs until the next one's first piece.
    std::string e = "[[object]] void mgl_tes_obj(object_data mgl_TPayload& pl [[payload]], mesh_grid_properties mgp, constant MGLArgs& A [[buffer(0)]], "
                    "constant MGLSys& sys [[buffer(1)]], constant MGLDrawInfo& D [[buffer(22)]], uint3 mgl_tg [[threadgroup_position_in_grid]], "
                    "uint mgl_tid0 [[thread_index_in_threadgroup]]) {\n";
    e += ts_.objBody + "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_object_data);\n";
    e += "    if (mgl_tid == 0u) {\n        object_data const float* lv = (object_data const float*)(pl.rec + mgl_lp * " + sNREC + " + " + lvAt + ");\n";
    e += "        mgl_tess T = " + ts_.setup + ";\n        if (!mgl_valid) T.units = 0u;\n        pl.T[mgl_lp] = T;\n        pl.patch[mgl_lp] = mgl_patch;\n    }\n";
    e += "    threadgroup_barrier(mem_flags::mem_object_data);\n    if (mgl_tid0 != 0u) return;\n    pl.inst = mgl_tg.y;\n";
    e += "    uint mgl_g = 0u, mgl_gnv = 0u, mgl_gnp = 0u;\n    bool mgl_open = false;\n";
    e += "    for (uint lp = 0; lp < " + sNB + "; lp++) {\n        mgl_tess T = pl.T[lp];\n        for (uint u = 0; u < T.units; u++) {\n";
    e += "            uint2 usz = mgl_tess_unit_size(T, u);\n            uint pieces = max(1u, (usz.y + " + std::to_string(kTessPiece - 1) + "u) / " +
         std::to_string(kTessPiece) + "u);\n            for (uint pc = 0; pc < pieces; pc++) {\n";
    e += "                uint2 sz = mgl_tess_piece_size(T, u, pc, usz);\n";
    e += "                if (mgl_open && (mgl_gnv + sz.x > " + std::to_string(MAXV) + "u || mgl_gnp + sz.y > " + std::to_string(MAXP) + "u)) {\n"
         "                    mgl_g++;\n                    mgl_open = false;\n                }\n";
    e += "                if (!mgl_open) {\n                    pl.gdesc[mgl_g] = ushort(lp << 11 | u << 2 | pc);\n                    mgl_open = true;\n"
         "                    mgl_gnv = 0u;\n                    mgl_gnp = 0u;\n                }\n";
    e += "                mgl_gnv += sz.x;\n                mgl_gnp += sz.y;\n            }\n        }\n    }\n";
    e += "    pl.groups = mgl_open ? mgl_g + 1u : 0u;\n    pl.gdesc[pl.groups] = ushort(" + sNB + " << 11);\n";
    e += "    mgp.set_threadgroups_per_grid(uint3(pl.groups, 1u, 1u));\n}\n\n";

    std::string PC = std::to_string(kTessPiece + 1);
    e += "[[mesh]] void mgl_tes(tes::MeshT mgl_mo, const object_data mgl_TPayload& pl [[payload]], constant MGLArgs& A [[buffer(0)]], "
         "constant MGLSys& sys [[buffer(1)]], constant MGLDrawInfo& D [[buffer(22)]], uint3 mgl_tg [[threadgroup_position_in_grid]], "
         "uint mgl_tid [[thread_index_in_threadgroup]]) {\n";
    if (esi.hasShared) e += "    threadgroup tes::MGLShared mgl_sh[" + std::to_string(NB) + "];\n";
    e += "    threadgroup float3 mgl_co[" + std::to_string(MAXV) + "];\n    threadgroup float mgl_tp[" + std::to_string(MAXV) + "];\n";
    e += "    threadgroup ushort mgl_idx[" + std::to_string(MAXP * 3) + "];\n    threadgroup uint mgl_cnt[2];\n" + perVertexDecl;
    e += "    threadgroup ushort mgl_uv[" + PC + "], mgl_up[" + PC + "], mgl_uu[" + PC + "];\n";
    e += "    threadgroup uchar mgl_ulp[" + PC + "], mgl_upc[" + PC + "], mgl_vlp[" + std::to_string(MAXV) + "];\n";
    e += "    threadgroup uint4 mgl_pb[" + PC + "];\n";
    // the group's pieces (patch, unit, piece) and where their vertices / primitives go
    e += "    if (mgl_tid == 0u) {\n        uint d = pl.gdesc[mgl_tg.x], dend = pl.gdesc[mgl_tg.x + 1u];\n";
    e += "        uint lp = d >> 11, u = (d >> 2) & 511u, pc = d & 3u, lp0 = lp, n = 0u;\n        mgl_tess T0 = pl.T[lp];\n";
    e += "        uint2 usz = mgl_tess_unit_size(T0, u);\n";
    e += "        mgl_uv[0] = 0;\n        mgl_up[0] = 0;\n        while ((lp << 11 | u << 2 | pc) != dend) {\n";
    e += "            uint2 sz = mgl_tess_piece_size(T0, u, pc, usz);\n            mgl_ulp[n] = uchar(lp - lp0);\n            mgl_uu[n] = ushort(u);\n"
         "            mgl_upc[n] = uchar(pc);\n            mgl_uv[n + 1u] = ushort(mgl_uv[n] + sz.x);\n            mgl_up[n + 1u] = ushort(mgl_up[n] + sz.y);\n"
         "            n++;\n";
    e += "            if (++pc == max(1u, (usz.y + " + std::to_string(kTessPiece - 1) + "u) / " + std::to_string(kTessPiece) + "u)) {\n"
         "                pc = 0u;\n                if (++u == T0.units) {\n                    u = 0u;\n"
         "                    do lp++;\n                    while (lp < " + sNB + " && pl.T[lp].units == 0u);\n"
         "                    if (lp < " + sNB + ") T0 = pl.T[lp];\n                }\n"
         "                if (lp < " + sNB + ") usz = mgl_tess_unit_size(T0, u);\n            }\n        }\n";
    e += "        mgl_cnt[0] = n;\n        mgl_cnt[1] = lp0 | ((mgl_ulp[n - 1u] + 1u) << 16);\n    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    uint nu = mgl_cnt[0], mgl_lp0 = mgl_cnt[1] & 0xffffu, mgl_nlp = mgl_cnt[1] >> 16, nv = mgl_uv[nu], np = mgl_up[nu];\n";
    e += "    for (uint i = mgl_tid; i < nu; i += " + sNT + ") {\n        mgl_tess T = pl.T[mgl_lp0 + mgl_ulp[i]];\n"
         "        mgl_pb[i] = mgl_tess_piece_bounds(T, mgl_uu[i], mgl_upc[i]);\n    }\n";
    // TES inputs of the group's patches
    std::string cps = ts_.cps;
    e += "    for (uint q = mgl_tid; q < mgl_nlp * " + cps + "; q += " + sNT + ") {\n        uint lq = q / " + cps + ", j = q % " + cps + ";\n";
    if (esi.hasShared) e += "        threadgroup tes::MGLShared* S = &mgl_sh[lq];\n";
    e += "        object_data const uint4* r = pl.rec + (mgl_lp0 + lq) * " + sNREC + " + j * " + ns + ";\n";
    e += indentBy(tesControlPointLoads("j"), 8) + "    }\n";
    e += "    for (uint lq = mgl_tid; lq < mgl_nlp; lq += " + sNT + ") {\n";
    if (esi.hasShared) e += "        threadgroup tes::MGLShared* S = &mgl_sh[lq];\n";
    e += "        object_data const float* lv = (object_data const float*)(pl.rec + (mgl_lp0 + lq) * " + sNREC + " + " + lvAt + ");\n";
    e += indentBy(tesLoadPatch("object_data"), 8) + "    }\n";
    // domain points, then primitives, in parallel
    e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    for (uint k = mgl_tid; k < nv; k += " + sNT + ") {\n        uint i = 0u;\n        while (uint(mgl_uv[i + 1u]) <= k) i++;\n";
    e += "        mgl_tess T = pl.T[mgl_lp0 + mgl_ulp[i]];\n        float t;\n";
    e += "        mgl_co[k] = mgl_tess_piece_vertex(T, mgl_uu[i], mgl_pb[i], k - mgl_uv[i], t);\n        mgl_tp[k] = t;\n        mgl_vlp[k] = mgl_ulp[i];\n    }\n";
    e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    for (uint m = mgl_tid; m < np; m += " + sNT + ") {\n        uint i = 0u;\n        while (uint(mgl_up[i + 1u]) <= m) i++;\n";
    e += "        mgl_tess T = pl.T[mgl_lp0 + mgl_ulp[i]];\n";
    e += "        uint3 t = mgl_tess_piece_prim(T, mgl_uu[i], mgl_pb[i], m - mgl_up[i], mgl_co + mgl_uv[i], mgl_tp + mgl_uv[i]);\n";
    e += "        for (uint c = 0; c < " + sipp + "; c++) mgl_idx[m * " + sipp + " + c] = ushort(t[c] + mgl_uv[i]);\n    }\n";
    e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    if (!ro.spill.empty()) e += "    threadgroup uint mgl_svs[" + std::to_string(MAXV) + "];\n";
    e += "    for (uint k = mgl_tid; k < nv; k += " + sNT + ") {\n";
    if (esi.hasShared) e += "        threadgroup tes::MGLShared* S = &mgl_sh[mgl_vlp[k]];\n";
    e += indentBy(tesRun("mgl_co[k]", "pl.patch[mgl_lp0 + mgl_vlp[k]]", cps), 8);
    e += "        tes::MV v;\n" + indentBy(ro.vertexCopy, 8) + indentBy(perVertexSave, 8);
    e += indentBy(spillVertexCode(ro, "g.", "D.", "mgl_svs[k]"), 8);
    e += "        mgl_mo.set_vertex(k, v);\n    }\n";
    if (!ro.spill.empty() || !perVertexSave.empty()) e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    for (uint k = mgl_tid; k < np * " + sipp + "; k += " + sNT + ") mgl_mo.set_index(k, mgl_idx[k]);\n";
    std::string sp = spillPrimCode(ro, ipp, [&](int k) {
        return "mgl_svs[mgl_idx[k * " + std::to_string(ipp) + "u + " + std::to_string(k) + "u]]";
    });
    std::string primCopy = ro.primCopy;
    for (size_t at = primCopy.find("int(pl.patch)"); at != std::string::npos; at = primCopy.find("int(pl.patch)", at + 1))
        primCopy.replace(at, 13, "int(pl.patch[mgl_lp0 + mgl_vlp[mgl_idx[k * " + sipp + "]]])");
    e += "    for (uint k = mgl_tid; k < np; k += " + sNT + ") {\n        tes::MP p;\n" + indentBy(primCopy, 8) + indentBy(sp, 8) +
         "        mgl_mo.set_primitive(k, p);\n    }\n";
    e += "    if (mgl_tid == 0u) {\n        mgl_mo.set_primitive_count(np);\n"
         "        if (D.stats != nullptr) {  // pipeline statistics: TES invocations, tessellated primitives\n"
         "            atomic_fetch_add_explicit(D.stats + 1, nv, memory_order_relaxed);\n"
         "            atomic_fetch_add_explicit(D.stats + 2, np, memory_order_relaxed);\n        }\n    }\n}\n\n";
    entries_ += e;
    EntryPoint obj{"mgl_tes_obj", Stage::TessEval, EntryPoint::Object};
    obj.payloadBytes = (uint32_t)(tessBatchHeader(NB) + 16 * NB * ts_.NREC);
    obj.threadsPerThreadgroup[0] = ts_.threads;
    obj.patchesPerObjectGroup = (uint32_t)NB;
    out_.entryPoints.push_back(obj);
    EntryPoint ms{"mgl_tes", Stage::TessEval, EntryPoint::Mesh};
    ms.threadsPerThreadgroup[0] = NT;
    ms.maxMeshVertices = MAXV;
    ms.maxMeshPrimitives = MAXP;
    ms.spillRecordBytes = (uint32_t)(16 * ro.spill.size());
    out_.entryPoints.push_back(ms);
    noteSpill(ro, ipp);
    fragInputsAvailable_ = ro.names;
    haveVsOutputs_ = true;
}

// ---------------------------------------------------------------------------
// Tessellation fast path (VariantKey::tessFused, Reflection::tessFusable): the draw's levels make every
// patch exactly one primitive at the domain corners (triangles: one triangle, quads: two), so the stages run
// fused in a classic vertex function over a non-indexed list of 3 (quads: 6) vertices per patch. Each output
// vertex runs the VS for the patch's K.tessFused input vertices, the TCS invocations one after another (the
// TCS has no barrier()), and the TES at its domain corner; TCS outputs reach the TES through the same packed
// records as in the emulation. Vertices come in the emulation's order (mgl_tess_unit's special cases), so
// winding and the provoking vertex (the first) match it.
// ---------------------------------------------------------------------------
void Emitter::emitTessFused(std::string& o) {
    const Reflection& R = RF(Stage::TessEval);
    // the emulation's stages all follow the tessellator chunk's pragmas: the same arithmetic here
    o += "#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n";
    sharedSpace_ = "thread";
    ts_.hasTCS = SC(Stage::TessControl).main != nullptr;
    int PV = K.tessFused;
    int OUTV = ts_.hasTCS ? RF(Stage::TessControl).tcsOutputVertices : PV;
    ts_.OUTV = OUTV;
    if (OUTV < 1 || OUTV > 32 || PV < 1 || PV > 32) fail("invalid tessellation patch size");
    emitBody(Stage::Vertex, o);
    auto vf = producerFields(Stage::Vertex);
    o += "}  // namespace vs\n\n";
    std::vector<Field> recV, recP;
    if (ts_.hasTCS) {
        emitBody(Stage::TessControl, o);
        o += "}  // namespace tcs\n\n";
        recV = arrayedFields(Stage::TessControl, Storage::Out);
        recP = patchFields(Stage::TessControl, Storage::Out);
    } else {
        recV = vf;
    }
    ts_.VB = 16 * std::max<size_t>(1, recV.size());
    ts_.PB = 32 + 16 * recP.size();
    ts_.vslot.clear();
    ts_.pslot.clear();
    for (size_t i = 0; i < recV.size(); i++) ts_.vslot[recV[i].name] = i;
    for (size_t i = 0; i < recP.size(); i++) ts_.pslot[recP[i].name] = i;
    ts_.cpsMax = OUTV;
    std::string ns = std::to_string(ts_.VB / 16) + "u";
    size_t nrec = (size_t)OUTV * (ts_.VB / 16) + ts_.PB / 16;
    // TES with classic outputs (only the varyings the fragment shader reads)
    prepareStage(Stage::TessEval);
    filterOutputs_ = true;
    RasterOut ro = rasterOutput(Stage::TessEval, "g.", false, false);
    filterOutputs_ = false;
    emitBody(Stage::TessEval, o);
    o += "struct Out {\n" + ro.vertexStruct + "};\n}  // namespace tes\n\n";

    bool quads = R.tesPrimitiveMode == gl::QUADS, cw = R.tesOrder == gl::CW;
    int vpp = quads ? 6 : 3;
    // corners in mgl_tess_unit's order: triangles (0,0,1) (1,0,0) (0,1,0), quads (0,0) (1,0) (1,1) (0,1)
    // as triangles (0,1,2) (0,2,3); cw swaps the last two vertices of each triangle
    std::string corners;
    if (quads) corners = cw ? "float3(0, 0, 0), float3(1, 1, 0), float3(1, 0, 0), float3(0, 0, 0), float3(0, 1, 0), float3(1, 1, 0)"
                            : "float3(0, 0, 0), float3(1, 0, 0), float3(1, 1, 0), float3(0, 0, 0), float3(1, 1, 0), float3(0, 1, 0)";
    else corners = cw ? "float3(0, 0, 1), float3(0, 1, 0), float3(1, 0, 0)" : "float3(0, 0, 1), float3(1, 0, 0), float3(0, 1, 0)";

    std::string e = "vertex tes::Out mgl_vs(constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], "
                    "constant MGLDrawInfo& D [[buffer(22)]], uint mgl_v [[vertex_id]], uint mgl_inst [[instance_id]]) {\n";
    e += "    const float3 mgl_corner[" + std::to_string(vpp) + "] = {" + corners + "};\n";
    e += "    uint mgl_gpatch = mgl_v / " + std::to_string(vpp) + "u, mgl_pv = " + std::to_string(PV) + "u;\n";
    e += "    device const MGLSubDraw& mgl_sd = D.subDraws[mgl_sd_find(D, mgl_gpatch)];\n";
    e += "    uint mgl_patch = mgl_gpatch - mgl_sd.firstPatch;\n";
    e += "    uint4 mgl_rec[" + std::to_string(nrec) + "];\n";
    e += "    thread float* lv = (thread float*)(mgl_rec + " + std::to_string(OUTV) + "u * " + ns + ");\n";
    vsBaseVertex_ = "mgl_sd.baseVertex";
    vsDrawID_ = "int(mgl_sd.drawID)";
    auto vsRun = [&](int cp) {
        return "{\n    const uint mgl_cp = " + std::to_string(cp) + "u;\n" +
               indentBy(runVS("vg", "mgl_sd_vertex(D, mgl_sd, mgl_patch * mgl_pv + mgl_cp)", "mgl_inst"), 4);
    };
    if (!ts_.hasTCS) {
        for (int cp = 0; cp < PV; cp++) {
            e += indentBy(vsRun(cp), 4);
            useStage(Stage::Vertex);
            e += "        thread uint4* r = mgl_rec + mgl_cp * " + ns + ";\n";
            for (size_t i = 0; i < recV.size(); i++) e += "        r[" + std::to_string(i) + "] = " + pk(recV[i], acc(recV[i], "vg.")) + ";\n";
            e += "    }\n";
        }
        e += "    for (int i = 0; i < 4; i++) lv[i] = sys.tessDefaultOuter[i];\n    lv[4] = sys.tessDefaultInner[0];\n"
             "    lv[5] = sys.tessDefaultInner[1];\n";
    } else {
        StageInfo& tsi = si_[(int)Stage::TessControl];
        e += "    {\n";
        // Not zero-initialized (neither is the emulation's threadgroup memory): zeroing these structs (TCS
        // inputs are gl_MaxPatchVertices long) keeps the compiler from promoting them to registers.
        if (tsi.hasShared) e += "        tcs::MGLShared mgl_sh;\n        thread tcs::MGLShared* S = &mgl_sh;\n";
        auto tin = arrayedFields(Stage::TessControl, Storage::In);
        std::map<std::string, size_t> vsIdx;
        for (size_t i = 0; i < vf.size(); i++) vsIdx[vf[i].name] = i;
        for (int cp = 0; cp < PV; cp++) {
            e += indentBy(vsRun(cp), 8);
            for (auto& f : tin) {
                auto it = vsIdx.find(f.name);
                if (it == vsIdx.end()) continue;
                useStage(Stage::Vertex);
                std::string src = acc(vf[it->second], "vg.");
                useStage(Stage::TessControl);
                e += "            " + acc(f, "", "mgl_cp") + " = " + src + ";\n";
            }
            e += "        }\n";
        }
        for (int iv = 0; iv < OUTV; iv++) {
            e += "        {\n            tcs::G g = {};\n            g.A = " + argsOf(Stage::TessControl) + ";\n            g.sys = &sys;\n";
            if (tsi.hasShared) e += "            g.S = S;\n";
            for (auto* v : tsi.builtins) {
                if (v->builtin == BuiltinVar::InvocationID) e += "            g.bi_" + v->name + " = " + std::to_string(iv) + ";\n";
                if (v->builtin == BuiltinVar::PrimitiveID) e += "            g.bi_" + v->name + " = int(mgl_patch);\n";
                if (v->builtin == BuiltinVar::PatchVerticesIn) e += "            g.bi_" + v->name + " = int(mgl_pv);\n";
            }
            e += "            g.mgl_init();\n            g." + tsi.mainName + "();\n        }\n";
        }
        useStage(Stage::TessControl);
        for (int iv = 0; iv < OUTV; iv++) {
            std::string j = std::to_string(iv);
            e += "        {\n            thread uint4* r = mgl_rec + " + j + "u * " + ns + ";\n";
            for (size_t i = 0; i < recV.size(); i++) e += "            r[" + std::to_string(i) + "] = " + pk(recV[i], acc(recV[i], "", j)) + ";\n";
            e += "        }\n";
        }
        const Variable* lo = tsi.bi.count(BuiltinVar::TessLevelOuter) ? tsi.bi[BuiltinVar::TessLevelOuter] : nullptr;
        const Variable* li = tsi.bi.count(BuiltinVar::TessLevelInner) ? tsi.bi[BuiltinVar::TessLevelInner] : nullptr;
        for (int i = 0; i < 4; i++) e += "        lv[" + std::to_string(i) + "] = " + (lo ? varName(lo) + "[" + std::to_string(i) + "]" : "1.0f") + ";\n";
        for (int i = 0; i < 2; i++) e += "        lv[" + std::to_string(4 + i) + "] = " + (li ? varName(li) + "[" + std::to_string(i) + "]" : "1.0f") + ";\n";
        e += "        thread uint4* pr = (thread uint4*)((thread uchar*)lv + 32u);\n";
        for (size_t i = 0; i < recP.size(); i++) e += "        pr[" + std::to_string(i) + "] = " + pk(recP[i], acc(recP[i], "")) + ";\n";
        e += "    }\n";
    }
    vsBaseVertex_ = "D.baseVertex";
    vsDrawID_ = "sys.drawID";
    // TES at the corner
    StageInfo& esi = si_[(int)Stage::TessEval];
    if (esi.hasShared) e += "    tes::MGLShared mgl_sh;\n    thread tes::MGLShared* S = &mgl_sh;\n";
    e += "    const uint mgl_tid = 0u;\n";
    e += indentBy(tesLoadControlPoints("thread const uint4* r = mgl_rec + j * " + ns + ";\n", std::to_string(OUTV) + "u", 1), 4);
    e += indentBy(tesLoadPatch("thread"), 4);
    e += indentBy(tesRun("mgl_corner[mgl_v % " + std::to_string(vpp) + "u]", "mgl_patch", std::to_string(OUTV) + "u"), 4);
    e += "    tes::Out v;\n" + indentBy(ro.vertexCopy, 4);
    // GL discards a patch with an outer level <= 0 or NaN: its vertices collapse to one point (a triangle without
    // area). The runtime only knows the levels when they are constant (Reflection::tesAffine draws at any levels).
    e += std::string("    if (!(lv[0] > 0.0f && lv[1] > 0.0f && lv[2] > 0.0f") + (quads ? " && lv[3] > 0.0f" : "") +
         ")) v.mgl_pos = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";
    e += "    return v;\n}\n\n";
    entries_ += e;
    fragInputsAvailable_ = ro.names;
    haveVsOutputs_ = true;
    out_.entryPoints.push_back({"mgl_vs", Stage::TessEval, EntryPoint::Vertex});
}

// VariantKey::tessMetal: the TES as the post-tessellation vertex function of Metal's tessellator. Patch mgl_gpatch of
// instance mgl_inst reads the mgl_tcs kernel's records; Metal's position_in_patch is gl_TessCoord (the factors follow
// GL's edge order, mgl_tess_metal_factors). Classic outputs: only the varyings the fragment shader reads.
void Emitter::emitTessEvalMetal(std::string& o) {
    const Reflection& R = RF(Stage::TessEval);
    bool quads = R.tesPrimitiveMode == gl::QUADS;
    prepareStage(Stage::TessEval);
    sharedSpace_ = "thread";
    filterOutputs_ = true;
    RasterOut ro = rasterOutput(Stage::TessEval, "g.", false, false);
    filterOutputs_ = false;
    emitBody(Stage::TessEval, o);
    o += "struct Out {\n" + ro.vertexStruct + "};\n}  // namespace tes\n\n";
    StageInfo& esi = si_[(int)Stage::TessEval];
    std::string e = std::string("[[patch(") + (quads ? "quad" : "triangle") + ")]] vertex tes::Out mgl_tes_vs(constant MGLArgs& A [[buffer(0)]], "
                    "constant MGLSys& sys [[buffer(1)]], constant MGLDrawInfo& D [[buffer(22)]], uint mgl_gpatch [[patch_id]], "
                    "uint mgl_inst [[instance_id]], " + (quads ? "float2" : "float3") + " mgl_pip [[position_in_patch]]) {\n";
    e += "    uint mgl_gp = mgl_inst * D.primitiveCount + mgl_gpatch;\n";
    e += "    uint mgl_patch = mgl_gpatch - D.subDraws[mgl_sd_find(D, mgl_gpatch)].firstPatch;\n";
    if (esi.hasShared) e += "    tes::MGLShared mgl_sh;\n    thread tes::MGLShared* S = &mgl_sh;\n";
    e += "    const uint mgl_tid = 0u;\n";
    e += indentBy(tesLoadControlPoints(tesDeviceRecord("mgl_gp", ts_.cps), ts_.cps, 1), 4);
    e += "    device const float* lv = (device const float*)(D.tcsPatchOut + mgl_gp * " + std::to_string(ts_.PB) + "u);\n";
    e += indentBy(tesLoadPatch("device"), 4);
    e += indentBy(tesRun(quads ? "float3(mgl_pip, 0.0f)" : "mgl_pip", "mgl_patch", ts_.cps), 4);
    e += "    tes::Out v;\n" + indentBy(ro.vertexCopy, 4) + "    return v;\n}\n\n";
    entries_ += e;
    fragInputsAvailable_ = ro.names;
    haveVsOutputs_ = true;
    out_.entryPoints.push_back({"mgl_tes_vs", Stage::TessEval, EntryPoint::Vertex});
}

// TES output written to records (one per generated domain point of each unit) plus a primitive
// list in GL order: mgl_tes_count sizes each patch (itemCounts = primitives, vertices, units),
// the runtime computes prefix sums (itemOffsets = first primitive, first vertex) and the largest
// unit count, then mgl_tes_gen runs one threadgroup per (patch, unit).
void Emitter::emitTessEvalRecords(std::string& o) {
    const int MAXV = 130, MAXP = 128, NT = 64;
    std::string sPB = std::to_string(ts_.PB) + "u";
    prepareStage(Stage::TessEval);
    StageInfo& esi = si_[(int)Stage::TessEval];
    emitBody(Stage::TessEval, o);
    o += "}  // namespace tes\n\n";
    tesRec_ = producerFields(Stage::TessEval);
    tesRB_ = 16 * std::max<int>(1, (int)tesRec_.size());
    std::string ipp = std::to_string(tesIpp_) + "u";
    std::string e = "kernel void mgl_tes_count(constant MGLDrawInfo& D [[buffer(22)]], uint mgl_t [[thread_position_in_grid]]) {\n";
    e += "    if (mgl_t >= D.itemCount) return;\n";
    e += "    device const float* lv = (device const float*)(D.tcsPatchOut + mgl_t * " + sPB + ");\n";
    e += "    mgl_tess T = " + ts_.setup + ";\n";
    e += "    uint nv = 0u, np = 0u;\n    for (uint u = 0; u < T.units; u++) {\n        uint2 sz = mgl_tess_unit_size(T, u);\n"
         "        nv += sz.x;\n        np += sz.y;\n    }\n";
    e += "    D.itemCounts[mgl_t] = uint4(np, nv, T.units, 0u);\n}\n\n";
    e += "kernel void mgl_tes_gen(constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], constant MGLDrawInfo& D [[buffer(22)]], "
         "uint3 mgl_tg [[threadgroup_position_in_grid]], uint mgl_tid [[thread_index_in_threadgroup]]) {\n";
    if (esi.hasShared) e += "    threadgroup tes::MGLShared mgl_sh;\n    threadgroup tes::MGLShared* S = &mgl_sh;\n";
    e += "    threadgroup float3 mgl_co[" + std::to_string(MAXV) + "];\n    threadgroup float mgl_tp[" + std::to_string(MAXV) + "];\n";
    e += "    threadgroup ushort mgl_idx[" + std::to_string(MAXP * 3) + "];\n    threadgroup uint mgl_cnt[4];\n";
    e += "    uint gp = mgl_tg.x, unit = mgl_tg.y;\n    if (gp >= D.itemCount) return;\n";
    e += "    device const float* lv = (device const float*)(D.tcsPatchOut + gp * " + sPB + ");\n";
    e += "    mgl_tess T = " + ts_.setup + ";\n    if (unit >= T.units) return;\n";
    e += "    uint cps = " + ts_.cps + ", patch = gp % D.primitiveCount;\n    patch -= D.subDraws[mgl_sd_find(D, patch)].firstPatch;\n";
    e += indentBy(tesLoadControlPoints(tesDeviceRecord("gp", "cps"), "cps", NT), 4);
    e += "    if (mgl_tid == 0u) {\n" + indentBy(tesLoadPatch(), 8);
    e += "        uint4 off = D.itemOffsets[gp];\n        uint vo = off.y, po = off.x;\n";
    e += "        for (uint u = 0; u < unit; u++) {\n            uint2 sz = mgl_tess_unit_size(T, u);\n            vo += sz.x;\n            po += sz.y;\n        }\n";
    e += "        uint nv, np;\n        mgl_tess_unit(T, unit, mgl_co, mgl_tp, mgl_idx, nv, np);\n";
    e += "        mgl_cnt[0] = nv;\n        mgl_cnt[1] = np;\n        mgl_cnt[2] = vo;\n        mgl_cnt[3] = po;\n    }\n";
    e += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    e += "    uint nv = mgl_cnt[0], np = mgl_cnt[1], vo = mgl_cnt[2], po = mgl_cnt[3];\n";
    e += "    for (uint k = mgl_tid; k < nv; k += " + std::to_string(NT) + "u) {\n";
    e += indentBy(tesRun("mgl_co[k]", "patch", "cps"), 8);
    e += "        device uint4* rec = (device uint4*)(D.tesVertexOut + (vo + k) * " + std::to_string(tesRB_) + "u);\n";
    useStage(Stage::TessEval);
    for (size_t i = 0; i < tesRec_.size(); i++) e += "        rec[" + std::to_string(i) + "] = " + pk(tesRec_[i], acc(tesRec_[i], "g.")) + ";\n";
    e += "    }\n";
    e += "    for (uint k = mgl_tid; k < np * " + ipp + "; k += " + std::to_string(NT) + "u) D.tesPrimOut[po * " + ipp + " + k] = vo + uint(mgl_idx[k]);\n}\n\n";
    entries_ += e;
    EntryPoint c{"mgl_tes_count", Stage::TessEval, EntryPoint::Kernel};
    c.threadsPerThreadgroup[0] = 64;
    out_.entryPoints.push_back(c);
    EntryPoint gk{"mgl_tes_gen", Stage::TessEval, EntryPoint::Kernel};
    gk.threadsPerThreadgroup[0] = NT;
    out_.entryPoints.push_back(gk);
}

// Transform feedback of TES output (no geometry shader): one thread per TES primitive.
void Emitter::emitTesXfb(std::string& o) {
    (void)o;
    const MultiPassInfo& mp = RF(lastPreRaster()).multipass;
    std::string ipp = std::to_string(tesIpp_) + "u";
    std::string e = "kernel void mgl_tes_xfb(constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], constant MGLDrawInfo& D [[buffer(22)]], "
                    "uint mgl_p [[thread_position_in_grid]]) {\n";
    e += "    if (mgl_p >= D.tesPrimCount || mgl_p >= D.xfbPrimLimit[0]) return;\n";
    e += "    for (uint k = 0; k < " + ipp + "; k++) {\n";
    e += "        device const uint4* r = (device const uint4*)(D.tesVertexOut + D.tesPrimOut[mgl_p * " + ipp + " + k] * " + std::to_string(tesRB_) + "u);\n";
    e += "        tes::G g = {};\n";
    useStage(Stage::TessEval);
    for (size_t i = 0; i < tesRec_.size(); i++) e += "        " + acc(tesRec_[i], "g.") + " = mgl_upk_" + mt(tesRec_[i].type) + "(r[" + std::to_string(i) + "]);\n";
    e += "        uint vtx = D.xfbStreamBase[0] + mgl_p * " + ipp + " + k;\n";
    std::vector<std::tuple<int, uint32_t, std::string>> words;
    captureWords(Stage::TessEval, "g.", words);
    for (auto& [b, off, w] : words)
        e += "        mgl_st_uint(D.xfbBuffer[" + std::to_string(b) + "], vtx * " + std::to_string(mp.xfbStride[b]) + "u + " + std::to_string(off) + "u, " + w + ");\n";
    e += "    }\n}\n\n";
    entries_ += e;
    EntryPoint k{"mgl_tes_xfb", Stage::TessEval, EntryPoint::Kernel};
    k.threadsPerThreadgroup[0] = 64;
    out_.entryPoints.push_back(k);
}

// ---------------------------------------------------------------------------
// Transform feedback capture: vertex shader as a kernel
// ---------------------------------------------------------------------------
void Emitter::captureWords(Stage st, const std::string& g, std::vector<std::tuple<int, uint32_t, std::string>>& out) {
    const Reflection& R = P->refl;
    prepareStage(st);
    useStage(st);
    StageInfo& si = si_[(int)st];
    for (auto& x : R.xfbVaryings) {
        if (!x.type) continue;  // gl_NextBuffer / gl_SkipComponents
        const std::string& name = x.name;
        size_t p = 0;
        while (p < name.size() && name[p] != '.' && name[p] != '[') p++;
        std::string base = name.substr(0, p);
        std::string a;
        Type t;
        bool found = false;
        for (auto* v : si.builtins)
            if (v->name == base && v->q.storage == Storage::Out) { a = g + varName(v); t = v->type; found = true; }
        if (!found && base == "gl_Position") { a = g + "bi_gl_Position"; t = Type::vector(BT::Float, 4); found = true; }
        if (!found)
            for (auto* v : sc_->globals) {
                if (v->q.storage != Storage::Out) continue;
                if (v->name == base && !v->anonBlock) { a = g + varName(v); t = v->type; found = true; break; }
                if (v->block && v->block->name == base) { a = g + varName(v); t = v->type; found = true; break; }
                if (v->anonBlock && v->block->findMember(base) >= 0) {
                    int mi = v->block->findMember(base);
                    a = g + varName(v) + ".m_" + base;
                    t = v->block->members[mi].type;
                    found = true;
                    break;
                }
            }
        if (!found) fail("transform feedback varying '" + name + "' not found");
        while (p < name.size()) {
            if (name[p] == '[') {
                size_t q = name.find(']', p);
                a += name.substr(p, q - p + 1);
                t = t.elem();
                p = q + 1;
            } else if (name[p] == '.') {
                size_t q = p + 1;
                while (q < name.size() && name[q] != '.' && name[q] != '[') q++;
                std::string mem = name.substr(p + 1, q - p - 1);
                if (t.base != BT::Struct || t.sdef->findMember(mem) < 0) fail("bad transform feedback member '" + name + "'");
                t = t.sdef->members[t.sdef->findMember(mem)].type;
                a += ".m_" + mem;
                p = q;
            } else break;
        }
        std::vector<std::pair<Type, std::string>> L;
        flatten(t, a, L);
        uint32_t off = (uint32_t)x.offset;
        for (auto& [lt, la] : L) {
            int n = lt.vec;
            for (int c = 0; c < n; c++) {
                std::string comp = n == 1 ? la : la + "." + kSwz[c];
                if (lt.is64()) {
                    out.push_back({x.buffer, off, "as_type<uint2>(" + comp + ").x"});
                    out.push_back({x.buffer, off + 4, "as_type<uint2>(" + comp + ").y"});
                    off += 8;
                } else {
                    out.push_back({x.buffer, off, lt.base == BT::Bool ? "uint(" + comp + ")" : "as_type<uint>(" + comp + ")"});
                    off += 4;
                }
            }
        }
    }
}

// Transform feedback capture of the vertex shader outputs in `g` for list position mgl_t
// (instance-major) of the decomposed primitive list described by D. Primitives past
// D.xfbPrimLimit[0] (the CPU-computed buffer capacity) are not recorded.
std::string Emitter::xfbVertexStores() {
    const MultiPassInfo& mp = RF(lastPreRaster()).multipass;
    std::string e = "    uint vpp = max(D.verticesPerPrimitive, 1u);\n    if (mgl_t / vpp < D.xfbPrimLimit[0]) {\n";
    e += "        uint vtx = D.xfbVertexBase + mgl_t;\n";
    std::vector<std::tuple<int, uint32_t, std::string>> words;
    captureWords(Stage::Vertex, "g.", words);
    for (auto& [b, off, w] : words)
        e += "        mgl_st_uint(D.xfbBuffer[" + std::to_string(b) + "], vtx * " + std::to_string(mp.xfbStride[b]) + "u + " + std::to_string(off) + "u, " + w + ");\n";
    e += "    }\n";
    return e;
}

void Emitter::emitXfb(std::string& o) {
    bool gs = SC(Stage::Geometry).main != nullptr;
    if (SC(Stage::TessEval).main) {
        emitTessControlPass(o);
        emitTessEvalRecords(o);
        if (gs) emitGeometryXfb(o, true);
        else emitTesXfb(o);
        return;
    }
    if (gs) {
        emitGeometryXfb(o, false);
        return;
    }
    emitBody(Stage::Vertex, o);
    o += "}  // namespace vs\n\n";
    useStage(Stage::Vertex);
    std::string e = "kernel void mgl_xfb(constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], constant MGLDrawInfo& D [[buffer(22)]], "
                    "uint mgl_t [[thread_position_in_grid]]) {\n";
    e += "    uint mgl_total = D.count * D.instanceCount;\n    if (mgl_t >= mgl_total) return;\n";
    e += "    uint mgl_pos = mgl_t % D.count, mgl_ii = mgl_t / D.count;\n";
    e += indentBy(runVS("g", "D.indexBuffer[mgl_pos] + uint(D.baseVertex)", "mgl_ii"), 4);
    e += xfbVertexStores();
    e += "}\n\n";
    entries_ += e;
    EntryPoint k{"mgl_xfb", Stage::Vertex, EntryPoint::Kernel};
    k.threadsPerThreadgroup[0] = 64;
    out_.entryPoints.push_back(k);
}

// Geometry shader output captured in GL order, in two passes over the work items (input
// primitive x GS invocation): mgl_gs_count runs the GS counting the primitives it emits per
// vertex stream (itemCounts), the runtime computes per-stream prefix sums (itemOffsets) and how
// many primitives fit (xfbPrimLimit), and mgl_gs_write runs it again writing the captured
// vertices of each completed primitive (strips decomposed into lists) at its final position.
void Emitter::emitGeometryXfb(std::string& o, bool fromTes) {
    const Reflection& R = RF(Stage::Geometry);
    const MultiPassInfo& mp = RF(lastPreRaster()).multipass;
    int NV = primVerts(R.gsInputPrimitive);
    if (!NV) fail("unsupported geometry shader input primitive");
    uint32_t outPrim = R.gsOutputPrimitive;
    int vpp = outPrim == gl::POINTS ? 1 : outPrim == gl::LINE_STRIP ? 2 : 3;
    std::string VPP = std::to_string(vpp) + "u";
    std::vector<Field> vf;
    if (!fromTes) {
        emitBody(Stage::Vertex, o);
        vf = producerFields(Stage::Vertex);
        o += "struct Rec { uint4 s[" + std::to_string(std::max<size_t>(1, vf.size())) + "]; };\n}  // namespace vs\n\n";
    } else {
        vf = tesRec_;
    }
    prepareStage(Stage::Geometry);
    useStage(Stage::Geometry);
    std::vector<std::tuple<int, uint32_t, std::string>> words;
    captureWords(Stage::Geometry, "", words);
    // captured words per vertex stream
    std::vector<size_t> sw[4];
    for (size_t i = 0; i < words.size(); i++) sw[mp.xfbBufferStream[std::get<0>(words[i]) & 3] & 3].push_back(i);
    std::string members = "    constant MGLDrawInfo* mgl_D;\n    uint mgl_mode, mgl_t;\n    uint mgl_cnt[4], mgl_strip[4], mgl_np[4];\n    uint4 mgl_off;\n"
                          "    int mgl_primIn;\n";
    // GL order of the vertices of the primitive completed by the last emitted vertex (strips decomposed)
    auto orderCode = [](int vpp, const std::string& pad) -> std::string {
        if (vpp == 1) return pad + "uint order[1] = {(e - 1u) % 3u};\n";
        if (vpp == 2) return pad + "uint order[2] = {(e - 2u) % 3u, (e - 1u) % 3u};\n";
        return pad + "uint a = (e - 3u) % 3u, b = (e - 2u) % 3u;\n" + pad + "if (((st - 3u) & 1u) != 0u) { uint t = a; a = b; b = t; }\n" + pad +
               "uint order[3] = {a, b, (e - 1u) % 3u};\n";
    };
    // primitives one item can emit per stream (max_vertices bounds them)
    const int maxPrimsRec = std::clamp(R.gsMaxVertices, 1, 256);
    for (int s = 0; s < 4; s++)
        if (!sw[s].empty()) members += "    uint mgl_ring" + std::to_string(s) + "[3][" + std::to_string(sw[s].size()) + "];\n";
    std::string m = "    void mgl_EmitVertex(int s) {\n        if (s < 0 || s > 3) return;\n        uint su = uint(s);\n";
    for (int s = 0; s < 4; s++) {
        if (sw[s].empty()) continue;
        std::string S = std::to_string(s);
        m += "        if (su == " + S + "u && (mgl_mode != 0u || mgl_D->gsRecord != nullptr)) {\n            uint slot = mgl_cnt[" + S + "] % 3u;\n";
        for (size_t i = 0; i < sw[s].size(); i++)
            m += "            mgl_ring" + S + "[slot][" + std::to_string(i) + "] = " + std::get<2>(words[sw[s][i]]) + ";\n";
        m += "        }\n";
    }
    m += "        mgl_cnt[su]++;\n        mgl_strip[su]++;\n        if (mgl_strip[su] < " + VPP + ") return;\n";
    // record layout per item: stream s area at recBase[s], local primitive p, vertex k, word i
    uint32_t recBase[4], recWords = 0;
    for (int s = 0; s < 4; s++) {
        recBase[s] = recWords;
        recWords += (uint32_t)(maxPrimsRec * vpp * sw[s].size());
    }
    m += "        uint pi = mgl_np[su]++;\n";
    m += "        if (mgl_mode == 0u) {\n            if (mgl_D->gsRecord == nullptr) return;\n";
    for (int s = 0; s < 4; s++) {
        if (sw[s].empty()) continue;
        std::string S = std::to_string(s);
        m += "            if (su == " + S + "u && pi < " + std::to_string(maxPrimsRec) + "u) {\n";
        m += "                uint e = mgl_cnt[" + S + "], st = mgl_strip[" + S + "];\n";
        m += orderCode(vpp, "                ");
        m += "                device uint* r = mgl_D->gsRecord + mgl_t * " + std::to_string(recWords) + "u + " + std::to_string(recBase[s]) +
             "u + pi * " + std::to_string(vpp * sw[s].size()) + "u;\n";
        m += "                for (uint k = 0; k < " + VPP + "; k++) {\n";
        for (size_t i = 0; i < sw[s].size(); i++)
            m += "                    r[k * " + std::to_string(sw[s].size()) + "u + " + std::to_string(i) + "u] = mgl_ring" + S + "[order[k]][" + std::to_string(i) + "];\n";
        m += "                }\n            }\n";
    }
    m += "            return;\n        }\n        pi += mgl_off[su];\n"
         "        if (pi >= mgl_D->xfbPrimLimit[su]) return;\n";
    for (int s = 0; s < 4; s++) {
        if (sw[s].empty()) continue;
        std::string S = std::to_string(s);
        m += "        if (su == " + S + "u) {\n            uint e = mgl_cnt[" + S + "], st = mgl_strip[" + S + "];\n";
        m += orderCode(vpp, "            ");
        m += "            for (uint k = 0; k < " + VPP + "; k++) {\n                uint vtx = mgl_D->xfbStreamBase[" + S + "] + pi * " + VPP + " + k;\n";
        for (size_t i = 0; i < sw[s].size(); i++) {
            auto& [b, off, w] = words[sw[s][i]];
            (void)w;
            m += "                mgl_st_uint(mgl_D->xfbBuffer[" + std::to_string(b) + "], vtx * " + std::to_string(mp.xfbStride[b]) + "u + " +
                 std::to_string(off) + "u, mgl_ring" + S + "[order[k]][" + std::to_string(i) + "]);\n";
        }
        m += "            }\n        }\n";
    }
    m += "    }\n    void mgl_EndPrimitive(int s) { if (s >= 0 && s < 4) mgl_strip[uint(s)] = 0u; }\n";
    emitBody(Stage::Geometry, o, "", members, m);
    o += "}  // namespace gs\n\n";
    StageInfo& gsi = si_[(int)Stage::Geometry];
    std::string N = std::to_string(NV);
    int INV = std::max(1, R.gsInvocations);
    std::string e = "static inline void mgl_gs_xfb_run(uint mgl_mode, uint mgl_t, constant MGLArgs& A, constant MGLSys& sys, constant MGLDrawInfo& D) {\n";
    e += "    uint mgl_invoc = mgl_t % " + std::to_string(INV) + "u, mgl_pi = mgl_t / " + std::to_string(INV) + "u;\n";
    std::string loop;
    if (!fromTes) {
        e += "    uint mgl_prim = mgl_pi % D.primitiveCount, mgl_inst = mgl_pi / D.primitiveCount;\n";
        e += "    vs::Rec mgl_vin[" + N + "];\n    for (uint mgl_j = 0; mgl_j < " + N + "u; mgl_j++) {\n";
        e += indentBy(runVS("vg", "D.indexBuffer[mgl_prim * " + N + "u + mgl_j] + uint(D.baseVertex)", "mgl_inst"), 8);
        useStage(Stage::Vertex);
        for (size_t i = 0; i < vf.size(); i++) e += "        mgl_vin[mgl_j].s[" + std::to_string(i) + "] = " + pk(vf[i], acc(vf[i], "vg.")) + ";\n";
        e += "    }\n";
        loop = "    for (uint j = 0; j < " + N + "u; j++) {\n" + indentBy(gsUnpack(vf, "mgl_vin[j].s[$I]", "g."), 8) + "    }\n";
    } else {
        e += "    uint mgl_prim = mgl_pi;\n";
        loop = "    for (uint j = 0; j < " + std::to_string(std::min(NV, tesIpp_)) + "u; j++) {\n";
        loop += "        device const uint4* r = (device const uint4*)(D.tesVertexOut + D.tesPrimOut[mgl_prim * " + std::to_string(tesIpp_) +
                "u + j] * " + std::to_string(tesRB_) + "u);\n";
        loop += indentBy(gsUnpack(vf, "r[$I]", "g."), 8) + "    }\n";
    }
    e += "    gs::G g = {};\n    g.A = " + argsOf(Stage::Geometry) + ";\n    g.sys = &sys;\n    g.mgl_D = &D;\n    g.mgl_mode = mgl_mode;\n    g.mgl_t = mgl_t;\n"
         "    for (int k = 0; k < 4; k++) { g.mgl_cnt[k] = 0u; g.mgl_strip[k] = 0u; g.mgl_np[k] = 0u; }\n"
         "    g.mgl_off = mgl_mode != 0u ? D.itemOffsets[mgl_t] : uint4(0u);\n    g.mgl_primIn = int(mgl_prim);\n";
    e += loop;
    useStage(Stage::Geometry);
    for (auto* v : gsi.builtins) {
        if (v->builtin == BuiltinVar::PrimitiveIDIn) e += "    g.bi_" + v->name + " = int(mgl_prim);\n";
        if (v->builtin == BuiltinVar::InvocationID) e += "    g.bi_" + v->name + " = int(mgl_invoc);\n";
    }
    e += "    g.mgl_init();\n    g." + gsi.mainName + "();\n";
    e += "    if (mgl_mode == 0u) D.itemCounts[mgl_t] = uint4(g.mgl_np[0], g.mgl_np[1], g.mgl_np[2], g.mgl_np[3]);\n}\n\n";
    // mgl_gs_copy: places the primitives recorded by mgl_gs_count (one GS execution in total, so
    // side effects such as atomic counters happen exactly once per invocation)
    {
        e += "kernel void mgl_gs_copy(constant MGLDrawInfo& D [[buffer(22)]], uint mgl_t [[thread_position_in_grid]]) {\n"
             "    if (mgl_t >= D.itemCount) return;\n    uint4 n = D.itemCounts[mgl_t], off = D.itemOffsets[mgl_t];\n";
        for (int s = 0; s < 4; s++) {
            if (sw[s].empty()) continue;
            std::string S = std::to_string(s), WS = std::to_string(sw[s].size());
            e += "    for (uint p = 0; p < min(n[" + S + "], " + std::to_string(maxPrimsRec) + "u); p++) {\n";
            e += "        uint pi = off[" + S + "] + p;\n        if (pi >= D.xfbPrimLimit[" + S + "]) break;\n";
            e += "        device const uint* r = D.gsRecord + mgl_t * " + std::to_string(recWords) + "u + " + std::to_string(recBase[s]) +
                 "u + p * " + std::to_string(vpp * sw[s].size()) + "u;\n";
            e += "        for (uint k = 0; k < " + VPP + "; k++) {\n            uint vtx = D.xfbStreamBase[" + S + "] + pi * " + VPP + " + k;\n";
            for (size_t i = 0; i < sw[s].size(); i++) {
                auto& [b, off, w] = words[sw[s][i]];
                (void)w;
                e += "            mgl_st_uint(D.xfbBuffer[" + std::to_string(b) + "], vtx * " + std::to_string(mp.xfbStride[b]) + "u + " +
                     std::to_string(off) + "u, r[k * " + WS + "u + " + std::to_string(i) + "u]);\n";
            }
            e += "        }\n    }\n";
        }
        e += "}\n\n";
        EntryPoint k{"mgl_gs_copy", Stage::Geometry, EntryPoint::Kernel};
        k.threadsPerThreadgroup[0] = 64;
        k.scratchWordsPerItem = recWords;
        out_.entryPoints.push_back(k);
    }
    for (const char* nm : {"mgl_gs_count", "mgl_gs_write"}) {
        e += std::string("kernel void ") + nm + "(constant MGLArgs& A [[buffer(0)]], constant MGLSys& sys [[buffer(1)]], constant MGLDrawInfo& D [[buffer(22)]], "
             "uint mgl_t [[thread_position_in_grid]]) {\n    if (mgl_t < D.itemCount) mgl_gs_xfb_run(" + (std::string(nm) == "mgl_gs_count" ? "0u" : "1u") +
             ", mgl_t, A, sys, D);\n}\n\n";
        EntryPoint k{nm, Stage::Geometry, EntryPoint::Kernel};
        k.threadsPerThreadgroup[0] = 64;
        out_.entryPoints.push_back(k);
    }
    entries_ += e;
}

MSLOutput Emitter::run() {
    try {
        uint32_t m = stageMask_;
        bool gs = m & (1u << (int)Stage::Geometry), tess = m & (1u << (int)Stage::TessEval);
        std::string o;
        if (!multi_) emitArgs(o);
        switch (K.kind) {
            case PipelineKind::Compute:
                if (!SC(Stage::Compute).main) fail("program has no compute shader");
                emitCS(o);
                break;
            case PipelineKind::Classic:
                if (gs || tess) fail("geometry/tessellation programs need PipelineKind::MeshGeometry/Tessellation");
                if (SC(Stage::Vertex).main) emitClassicVS(o);
                if (SC(Stage::Fragment).main) emitFS(o, false);
                break;
            case PipelineKind::MeshGeometry:
                if (tess) fail("tessellation programs need PipelineKind::Tessellation");
                if (gs) emitGeometry(o, false);
                else emitVertexMesh(o);  // vertex shader outputs past the classic interface limit
                if (SC(Stage::Fragment).main) emitFS(o, true);
                else emitNullFS();
                break;
            case PipelineKind::Tessellation:
                if (!tess) fail("program has no tessellation evaluation shader");
                if (K.tessFused) {
                    if (gs) fail("the tessellation fast path has no geometry shader stage");
                    emitTessFused(o);
                    if (SC(Stage::Fragment).main) emitFS(o, false);
                    break;
                }
                if (K.tessMetal) {
                    if (gs) fail("Metal's tessellator has no geometry shader stage");
                    emitTessControlPass(o);
                    emitTessEvalMetal(o);
                    if (SC(Stage::Fragment).main) emitFS(o, false);
                    break;
                }
                emitTessControlPass(o);
                if (gs) {
                    emitTessEvalRecords(o);
                    emitGeometry(o, true);
                } else {
                    emitTessEvalMesh(o);
                }
                if (SC(Stage::Fragment).main) emitFS(o, true);
                else emitNullFS();
                break;
            case PipelineKind::XfbCapture:
                emitXfb(o);
                break;
            case PipelineKind::Mesh:
                if (!SC(Stage::Mesh).main) fail("program has no mesh shader");
                emitMesh(o);
                if (SC(Stage::Fragment).main) emitFS(o, true);
                else emitNullFS();
                break;
        }
        if (multi_) {
            // one argument buffer per stage program; unused stages keep a placeholder
            o += "struct MGLArgs {\n";
            const uint32_t meshStages = (1u << (int)Stage::Task) | (1u << (int)Stage::Mesh);
            for (int i = 0; i < ((stageMask_ & meshStages) ? (int)Stage::Count : kClassicStageCount); i++)
                o += argsEmitted_[i] ? std::string(i == (int)Stage::Fragment && SC(Stage::Fragment).inLayout.interlock ?
                                                  "    device " : "    constant ") + kStageNs[i] + "::MGLArgs* " + kStageNs[i] + ";\n"
                                     : std::string("    ulong ") + kStageNs[i] + ";\n";
            o += "};\n\n";
        }
        o += entries_;
        out_.source = buildMSLPrelude(o) + "\n" + o;
    } catch (EmitError& e) {
        out_.error = e.msg;
        out_.source.clear();
        out_.entryPoints.clear();
    }
    return std::move(out_);
}

std::string Emitter::recordSizes(MultiPassInfo& mp) {
    try {
        if (!SC(Stage::TessEval).main) return "";
        bool hasTCS = SC(Stage::TessControl).main != nullptr;
        size_t nv, np;
        if (hasTCS) {
            nv = arrayedFields(Stage::TessControl, Storage::Out).size();
            np = patchFields(Stage::TessControl, Storage::Out).size();
            mp.tcsOutputVertices = (uint32_t)RF(Stage::TessControl).tcsOutputVertices;
        } else {
            nv = producerFields(Stage::Vertex).size();
            np = 0;
            mp.tcsOutputVertices = 0;
        }
        mp.tcsVertexOutBytes = (uint32_t)(16 * std::max<size_t>(1, nv));
        mp.tcsPatchOutBytes = (uint32_t)(32 + 16 * np);
        mp.tesVertexOutBytes = (uint32_t)(16 * std::max<size_t>(1, producerFields(Stage::TessEval).size()));
    } catch (EmitError& e) {
        return e.msg;
    }
    return "";
}

}  // namespace

std::string fillMultipassRecords(const LinkedProgram& prog, MultiPassInfo& mp) {
    static const VariantKey key;
    Emitter e(prog, key);
    return e.recordSizes(mp);
}

MSLOutput generateMSL(const LinkedProgram& program, const VariantKey& key) {
    Emitter e(program, key);
    return e.run();
}

}  // namespace glsl

namespace glsl {

MSLOutput generateMSL(const LinkedProgram* const stages[(int)Stage::Count], const VariantKey& key) {
    Emitter e(stages, key);
    return e.run();
}

MultiPassInfo multipassInfo(const LinkedProgram* const stages[(int)Stage::Count]) {
    static const VariantKey key;
    // transform feedback layout comes from the program of the last vertex-processing stage
    MultiPassInfo mp;
    for (Stage st : {Stage::Geometry, Stage::TessEval, Stage::Vertex}) {
        const LinkedProgram* p = stages[(int)st];
        if (p && (p->stageMask & (1u << (int)st))) {
            mp = p->refl.multipass;
            break;
        }
    }
    Emitter e(stages, key);
    e.recordSizes(mp);
    return mp;
}

}  // namespace glsl
