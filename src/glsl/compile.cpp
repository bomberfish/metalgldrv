#include "glsl/ast.h"
#include "glsl/glsl.h"
#include "glsl/parser.h"
#include "glsl/pp.h"

namespace glsl {

size_t shaderArenaBytes(const Shader& s) {
    return sizeof(Shader) + s.exprs.size() * sizeof(Expr) + s.stmts.size() * sizeof(Stmt) + s.vars.size() * sizeof(Variable) +
           s.funcs.size() * sizeof(Function) + s.sdefs.size() * sizeof(StructDef);
}

CompileResult compile(Stage stage, const std::vector<std::string>& sources, const CompileOptions& opts) {
    CompileResult r;
    PPResult pp = preprocess(sources, stage, opts);
    r.infoLog = pp.log;
    r.unsupportedExtensions = pp.unsupportedExtensions;
    if (!pp.ok) return r;
    auto sh = std::make_shared<Shader>();
    sh->stage = stage;
    std::string log;
    bool ok = parseShader(*sh, pp, opts, log);
    r.infoLog += log;
    if (!ok) return r;
    r.shader = sh;
    return r;
}

}  // namespace glsl
