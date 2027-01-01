#!/usr/bin/env python3
"""Generate the GL API surface for metalgldrv from the Khronos gl.xml registry.

Outputs (into OUTDIR):
  glapi.h        - types, enums, PFN typedefs and prototypes for every command
                   in desktop GL 1.0-4.6 (compatibility) plus the extensions we
                   advertise or that apps commonly probe.
  gl_stubs.cpp   - weak default definitions of every command. A strong
                   definition anywhere in the driver overrides the stub at link.
  gl_ext_dsa.inc - EXT direct state access adapters included by api_ext_dsa.mm.
  gl_procs.cpp   - sorted name->address table used by *GetProcAddress.
"""
import sys
import os
import re
import xml.etree.ElementTree as ET

# Extension prefixes whose commands we include in the API surface. Commands
# that we never implement simply fall through to the weak stub.
EXT_PREFIXES = ("GL_ARB_", "GL_KHR_", "GL_EXT_", "GL_NV_", "GL_AMD_", "GL_ATI_", "GL_APPLE_", "GL_INTEL_", "GL_MESA_", "GL_OVR_")


def text_of(elem):
    return "".join(elem.itertext())


def ext_dsa_wrappers(root, commands, seen, outdir):
    """EXT DSA predates core DSA. Reuse GL validation and storage through
    scoped bindings, or a named core command with the same signature."""
    ext = root.find("./extensions/extension[@name='GL_EXT_direct_state_access']")
    names = sorted({c.get("name") for c in ext.findall("require/command")})
    wrappers = ["// Generated EXT_direct_state_access forwarding definitions."]
    for name in names:
        ret, params = commands[name]
        args = [p[1] for p in params]
        base = name[:-3]
        target = base
        setup = []
        if args[:2] == ["texture", "target"] and "Texture" in base:
            target = base.replace("Texture", "Tex") if base != "glGenerateTextureMipmap" else "glGenerateMipmap"
            setup = ["ExtTexture binding(ctx, texture, target);", "if (!binding.valid) return;"]
            args = args[1:]
        elif args[:1] == ["texunit"] and "MultiTex" in base and base not in ("glMultiTexCoordPointer", "glBindMultiTexture"):
            target = base.replace("MultiTex", "Tex") if base != "glGenerateMultiTexMipmap" else "glGenerateMipmap"
            setup = ["ExtUnit binding(ctx, texunit);", "if (!binding.valid) return;"]
            args = args[1:]
        elif base.startswith("glMatrix"):
            op = base[len("glMatrix"):]
            if op in ("Push", "Pop"):
                op += "Matrix"
            elif re.fullmatch(r"(Load|Mult)(Transpose)?[fd]", op):
                op = op[:-1] + "Matrix" + op[-1]
            target = "gl" + op
            setup = ["ExtMatrix matrix(ctx, mode);", "if (!matrix.valid) return;"]
            args = args[1:]
        elif "NamedProgram" in base:
            suffix = "EXT" if base == "glNamedProgramLocalParameters4fv" else "ARB"
            target = base.replace("NamedProgram", "Program") + suffix
            setup = ["ExtProgram binding(ctx, target, program);", "if (!binding.valid) return;"]
            args = args[1:]
        elif base == "glNamedCopyBufferSubData":
            target = "glCopyNamedBufferSubData"
            setup = ["extBuffer(ctx, readBuffer);", "extBuffer(ctx, writeBuffer);"]
        elif "NamedBuffer" in base:
            setup = ["extBuffer(ctx, buffer);"]
        elif "NamedFramebuffer" in base or base.startswith(("glFramebufferDraw", "glFramebufferRead")):
            target = base.replace("glFramebuffer", "glNamedFramebuffer")
            setup = ["extFramebuffer(ctx, framebuffer);"]
        elif "NamedRenderbuffer" in base:
            setup = ["extRenderbuffer(ctx, renderbuffer);"]
        elif args[:1] == ["vaobj"] and "Offset" not in base:
            vao_calls = {
                "glVertexArrayBindVertexBuffer": "glBindVertexBuffer",
                "glVertexArrayVertexBindingDivisor": "glVertexBindingDivisor",
                "glEnableVertexArrayAttrib": "glEnableVertexAttribArray",
                "glDisableVertexArrayAttrib": "glDisableVertexAttribArray",
                "glGetVertexArrayIntegerv": "glGetIntegerv",
                "glGetVertexArrayPointerv": "glGetPointerv",
            }
            target = vao_calls.get(base, base.replace("glVertexArrayVertexAttrib", "glVertexAttrib"))
            if target == base:
                continue
            setup = ["ExtVao binding(ctx, vaobj);", "if (!binding.valid) return;"]
            args = args[1:]
        elif not base.startswith("glProgramUniform"):
            continue
        if target not in seen:
            continue
        other_ret, other_params = commands[target]
        types = [p[0] for p in params[len(params) - len(args):]]
        if ret != other_ret or types != [p[0] for p in other_params]:
            continue
        plist = ", ".join(p[2] for p in params)
        wrappers.append(f"API {ret} APIENTRY {name}({plist}) {{")
        if setup:
            wrappers.append("    MGL_CTX();" if ret == "void" else "    MGL_CTX_RET(0);")
            wrappers.append("    ListPause pause(ctx);")
            wrappers.extend("    " + line for line in setup)
        wrappers.append(f"    return {target}({', '.join(args)});")
        wrappers.append("}")
    with open(os.path.join(outdir, "gl_ext_dsa.inc"), "w") as f:
        f.write("\n".join(wrappers) + "\n")


def main():
    reg_path, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    root = ET.parse(reg_path).getroot()

    # --- collect commands ---------------------------------------------------
    commands = {}
    aliases = {}  # extension name -> core command it is identical to (gl.xml <alias>)
    for cmd in root.find("commands"):
        proto = cmd.find("proto")
        name = proto.find("name").text
        ret = (text_of(proto)[: -len(name)]).strip()
        params = []
        for p in cmd.findall("param"):
            pname = p.find("name").text
            ptype = text_of(p)
            ptype = ptype[: ptype.rfind(pname)].strip()
            # array suffix after name (rare in gl.xml) is kept in the decl text
            params.append((ptype, pname, text_of(p).strip()))
        commands[name] = (ret, params)
        al = cmd.find("alias")
        if al is not None:
            aliases[name] = al.get("name")

    wanted_cmds = []
    wanted_enums = set()
    seen = set()

    def add_require(req):
        for c in req.findall("command"):
            n = c.get("name")
            if n not in seen:
                seen.add(n)
                wanted_cmds.append(n)
        for e in req.findall("enum"):
            wanted_enums.add(e.get("name"))

    for feat in root.findall("feature"):
        if feat.get("api") != "gl":
            continue
        for req in feat.findall("require"):
            add_require(req)

    for ext in root.find("extensions"):
        name = ext.get("name")
        supported = ext.get("supported", "")
        # These ES extensions are also exposed by our desktop GL context.
        render_to_texture = name in ("GL_OVR_multiview_multisampled_render_to_texture", "GL_EXT_multisampled_render_to_texture")
        if not render_to_texture and "gl" not in supported.split("|") and "glcore" not in supported.split("|"):
            continue
        if not name.startswith(EXT_PREFIXES):
            continue
        for req in ext.findall("require"):
            api = req.get("api")
            if api and api != "gl":
                continue
            add_require(req)

    ext_dsa_wrappers(root, commands, seen, outdir)

    # --- enums --------------------------------------------------------------
    enum_vals = {}
    for group in root.findall("enums"):
        for e in group.findall("enum"):
            api = e.get("api")
            if api and api != "gl":
                continue
            enum_vals[e.get("name")] = e.get("value")

    # --- types --------------------------------------------------------------
    type_lines = []
    for t in root.find("types"):
        api = t.get("api")
        if api and api != "gl":
            continue
        name = t.get("name") or (t.find("name").text if t.find("name") is not None else None)
        if name in ("khrplatform", "GLhandleARB"):
            if name == "GLhandleARB":
                type_lines.append("#ifdef __APPLE__\ntypedef void *GLhandleARB;\n#else\ntypedef unsigned int GLhandleARB;\n#endif")
            continue
        s = text_of(t).strip()
        if s:
            type_lines.append(s)

    # --- glapi.h ------------------------------------------------------------
    h = []
    h.append("/* Generated by scripts/gen_glapi.py from registry/gl.xml. Do not edit. */")
    h.append("#ifndef MGL_GLAPI_H\n#define MGL_GLAPI_H")
    h.append("#define __gl_h_ 1\n#define __gl_glcorearb_h_ 1\n#define __glext_h_ 1\n#define __gl_glext_h_ 1")
    h.append("#include <KHR/khrplatform.h>")
    h.append("#ifndef APIENTRY\n#define APIENTRY\n#endif\n#ifndef APIENTRYP\n#define APIENTRYP APIENTRY *\n#endif")
    h.append("#ifndef GLAPI\n#define GLAPI extern __attribute__((visibility(\"default\")))\n#endif")
    h.append("#ifdef __cplusplus\nextern \"C\" {\n#endif")
    h.extend(type_lines)
    for n in sorted(wanted_enums):
        if n in enum_vals:
            h.append("#define %s %s" % (n, enum_vals[n]))
    for n in wanted_cmds:
        ret, params = commands[n]
        plist = ", ".join(p[2] for p in params) or "void"
        h.append("typedef %s (APIENTRYP PFN%sPROC)(%s);" % (ret, n.upper(), plist))
        h.append("GLAPI %s APIENTRY %s(%s);" % (ret, n, plist))
    h.append("#ifdef __cplusplus\n}\n#endif\n#endif")
    with open(os.path.join(outdir, "glapi.h"), "w") as f:
        f.write("\n".join(h) + "\n")

    # --- gl_stubs.cpp -------------------------------------------------------
    s = []
    s.append("/* Generated by scripts/gen_glapi.py. Do not edit. */")
    s.append('#include "glapi.h"')
    s.append('#include "gl/stub_report.h"')
    s.append('extern "C" {')
    for n in wanted_cmds:
        ret, params = commands[n]
        plist = ", ".join(p[2] for p in params) or "void"
        target = aliases.get(n)
        same_sig = target in commands and commands[target][0] == ret and \
            [pp[0] for pp in commands[target][1]] == [pp[0] for pp in params]
        if target in seen and target != n and same_sig:
            # Same entry point under an extension name: forward to the core command.
            call = "%s(%s);" % (target, ", ".join(pp[1] for pp in params))
            body = ("return " + call) if ret != "void" else call
        else:
            body = "mgl_report_unimplemented(\"%s\");" % n
            if ret != "void":
                body += " return (%s)0;" % ret
        s.append("__attribute__((weak, visibility(\"default\"))) %s APIENTRY %s(%s) { %s }" % (ret, n, plist, body))
    s.append("}")
    with open(os.path.join(outdir, "gl_stubs.cpp"), "w") as f:
        f.write("\n".join(s) + "\n")

    # --- gl_procs.cpp -------------------------------------------------------
    p = []
    p.append("/* Generated by scripts/gen_glapi.py. Do not edit. */")
    p.append('#include "glapi.h"')
    p.append('#include "gl/procs.h"')
    p.append("const mgl_proc_entry mgl_gl_procs[] = {")
    for n in sorted(wanted_cmds):
        p.append('  {"%s", (void (*)(void))&%s},' % (n, n))
    p.append("};")
    p.append("const unsigned mgl_gl_procs_count = %d;" % len(wanted_cmds))
    with open(os.path.join(outdir, "gl_procs.cpp"), "w") as f:
        f.write("\n".join(p) + "\n")


if __name__ == "__main__":
    main()
