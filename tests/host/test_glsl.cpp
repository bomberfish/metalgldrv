// GLSL front end and linker, checked through what the programs do.
#include <unistd.h>
#include <filesystem>
#include <chrono>
#include <thread>

#include "harness.h"

namespace {

GLuint shader(GLenum stage, const char* src) {
    GLuint s = glCreateShader(stage);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    return s;
}

// Links the shaders; 0 (with the log on stderr) if that fails.
GLuint link(std::initializer_list<std::pair<GLenum, const char*>> stages) {
    GLuint p = glCreateProgram();
    for (auto& [stage, src] : stages) {
        GLuint s = shader(stage, src);
        glAttachShader(p, s);
        glDeleteShader(s);
    }
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (ok) return p;
    char log[1024] = "";
    glGetProgramInfoLog(p, sizeof log, nullptr, log);
    fprintf(stderr, "%s\n", log);
    glDeleteProgram(p);
    return 0;
}

bool compiles(GLenum stage, const char* src) {
    GLuint s = shader(stage, src);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    glDeleteShader(s);
    return ok;
}

// Runs a compute shader's main() body with `float r[8]` as output.
std::vector<float> run(const std::string& globals, const std::string& body, const char* version = "#version 460\n") {
    std::string src = version + std::string("layout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer R { float r[8]; };\n") + globals +
                      "\nvoid main() {\n" + body + "\n}\n";
    std::vector<float> r(8, -1);
    GLuint p = link({{GL_COMPUTE_SHADER, src.c_str()}});
    CHECK(p != 0);
    if (!p) return r;
    GLuint b;
    glGenBuffers(1, &b);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 32, r.data(), GL_DYNAMIC_COPY);
    glUseProgram(p);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 32, r.data());
    glDeleteBuffers(1, &b);
    glDeleteProgram(p);
    CHECK_GL();
    return r;
}

const char* kFullscreen = "#version 330\nvoid main() { gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1); }\n";

}  // namespace

TEST(glsl_global_lookup_tables) {
    auto r = run(R"(
        vec2 offsets[2] = vec2[2](vec2(1, 2), vec2(3, 4));
        vec2 modified[2] = vec2[2](vec2(1, 2), vec2(3, 4));
        void update(inout vec2 v) { v.x += 10.0; }
        float lookup(vec2 values[2], int index) { return values[index].y; }
    )", R"(
        int i = int(gl_GlobalInvocationID.x) + 1;
        update(modified[i]);
        r[0] = offsets[i].x;
        r[1] = lookup(offsets, i);
        r[2] = modified[i].x;
        r[3] = modified[0].x;
    )");
    CHECK_EQ(r[0], 3);
    CHECK_EQ(r[1], 4);
    CHECK_EQ(r[2], 13);
    CHECK_EQ(r[3], 1);
}

TEST(glsl_loop_condition_declares_variable) {
    auto r = run("", R"(
    int i = 0, n = 0;
    while (bool more = i < 3) { if (more) n++; i++; }
    r[0] = n;
    for (int k = 0; bool more = k < 5; k++) { if (k == 1) continue; r[1] = more ? k : -5; }
    float more = 7;
    r[2] = more;)");
    CHECK_EQ(r[0], 3);
    CHECK_EQ(r[1], 4);
    CHECK_EQ(r[2], 7);
    CHECK(!compiles(GL_FRAGMENT_SHADER, "#version 330\nvoid main() { while (int i = 1) {} }"));
}

TEST(glsl_overloads_by_array_size_and_old_versions) {
    auto r = run("float f(float a[2]) { return 2; }\nfloat f(float a[3]) { return 3; }\n",
                 "float a[2] = float[2](1, 2), b[3] = float[3](1, 2, 3); r[0] = f(a); r[1] = f(b);");
    CHECK_EQ(r[0], 2);
    CHECK_EQ(r[1], 3);
    CHECK(!compiles(GL_FRAGMENT_SHADER, "#version 330\nvoid f(float a[2]) {}\nvoid main() { f(float[3](1, 2, 3)); }"));
    // before 4.00 an int converts to float only
    r = run("float g(uint a) { return 1; }\nfloat g(float a) { return 2; }\n", "r[0] = g(1);",
            "#version 330\n#extension GL_ARB_compute_shader : enable\n#extension GL_ARB_shader_storage_buffer_object : enable\n"
            "#extension GL_ARB_shading_language_420pack : enable\n");
    CHECK_EQ(r[0], 2);
}

TEST(glsl_attribute_used_in_two_shader_objects) {
    GLuint p = link({{GL_VERTEX_SHADER, "#version 120\nattribute vec4 extra; vec4 h(); void main() { gl_Position = gl_Vertex + h() + extra; }"},
                     {GL_VERTEX_SHADER, "#version 120\nattribute vec4 extra; vec4 h() { return gl_Vertex * 0.0 + extra; }"},
                     {GL_FRAGMENT_SHADER, "#version 120\nvoid main() { gl_FragColor = vec4(1); }"}});
    CHECK(p != 0);
    GLint n = 0;
    glGetProgramiv(p, GL_ACTIVE_ATTRIBUTES, &n);
    CHECK_EQ(n, 2);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(glsl_uniform_initializer_in_any_shader) {
    GLuint p = link({{GL_VERTEX_SHADER, "#version 330\nuniform float a, b; void main() { gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, "
                                        "gl_VertexID == 2 ? 3 : -1, 0, 1) * min(1.0, 1.0 + a + b); }"},
                     {GL_FRAGMENT_SHADER, "#version 330\nuniform float a = 1.0, b; out vec4 o; float g(); void main() { o = vec4(a, g(), 0, 1); }"},
                     {GL_FRAGMENT_SHADER, "#version 330\nuniform float b = 0.2; float g() { return b; }"}});
    CHECK(p != 0);
    float v = 0;
    glGetUniformfv(p, glGetUniformLocation(p, "a"), &v);
    CHECK(v == 1.0f);
    glGetUniformfv(p, glGetUniformLocation(p, "b"), &v);
    CHECK(v == 0.2f);
    glDeleteProgram(p);
    CHECK_GL();
}

// gl_FragData indexed with constants and variables has its full size, not that of the largest constant.
TEST(glsl_frag_data_dynamic_index) {
    GLuint p = link({{GL_VERTEX_SHADER, kFullscreen},
                     {GL_FRAGMENT_SHADER, "#version 120\nvoid main() { gl_FragData[0] = vec4(1, 0, 0, 1);\n"
                                          "for (int i = 1; i < 3; i++) gl_FragData[i] = vec4(0, float(i) / 2.0, 0, 1); }"}});
    CHECK(p != 0);
    GLuint fbo, tex[3];
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenTextures(3, tex);
    GLenum bufs[3];
    for (int i = 0; i < 3; i++) {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
        glFramebufferTexture2D(GL_FRAMEBUFFER, bufs[i] = GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, tex[i], 0);
    }
    glDrawBuffers(3, bufs);
    glViewport(0, 0, 4, 4);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    CHECK_PIXEL(1, 1, 255, 0, 0, 255);
    glReadBuffer(GL_COLOR_ATTACHMENT2);
    CHECK_PIXEL(1, 1, 0, 255, 0, 255);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(3, tex);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(glsl_per_vertex_redeclaration_sizes) {
    CHECK(compiles(GL_VERTEX_SHADER, "#version 460\nout gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[3]; };\n"
                                     "void main() { gl_Position = vec4(0); for (int i = 0; i < gl_ClipDistance.length(); i++) gl_ClipDistance[i] = 1.; }"));
    CHECK(!compiles(GL_VERTEX_SHADER, "#version 460\nout gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[3]; };\n"
                                      "void main() { gl_Position = vec4(0); gl_ClipDistance[4] = 1.; }"));
}

// Programs that hung or crashed the compiler: each must come back, with an error or without.
TEST(glsl_malformed_and_oversized_shaders_return) {
    CHECK(!compiles(GL_FRAGMENT_SHADER, "#version 460\nvoid main() { precision highp float"));
    CHECK(!compiles(GL_FRAGMENT_SHADER, "#version 460\nuniform float a[2000000000][2000000000]; void main() {}"));
    CHECK_EQ(link({{GL_VERTEX_SHADER, kFullscreen}, {GL_FRAGMENT_SHADER, "#version 460\nuniform float a[1000000000]; out vec4 o; void main() { o = vec4(a[5]); }"}}), 0);
    CHECK_EQ(link({{GL_VERTEX_SHADER, kFullscreen},
                   {GL_FRAGMENT_SHADER, "#version 460\nstruct S { float x, y; }; uniform S a[900000000]; out vec4 o; void main() { o = vec4(a[5].x); }"}}), 0);
    GLuint p = link({{GL_VERTEX_SHADER, kFullscreen}, {GL_FRAGMENT_SHADER, "#version 460\nuniform B { vec4 x; } b[]; out vec4 o; void main() { o = vec4(1); }"}});
    glDeleteProgram(p);
    p = link({{GL_VERTEX_SHADER, kFullscreen}, {GL_FRAGMENT_SHADER, "#version 460\nbuffer B { vec4 x; } b[]; out vec4 o; void main() { o = b[1].x; }"}});
    CHECK(p != 0);
    CHECK_EQ(glGetProgramResourceIndex(p, GL_SHADER_STORAGE_BLOCK, "B[1]"), 1);
    glDeleteProgram(p);
    while (glGetError()) {}
}

TEST(glsl_carriage_return_line_ends) {
    CHECK(compiles(GL_FRAGMENT_SHADER, "#version 330\r#define X 1.0\rout vec4 o; // comment\rvoid main() { o = vec4(X); }\r"));
    CHECK(!compiles(GL_FRAGMENT_SHADER, "#version 330\r// all of the rest is no comment\rint;x\r"));
}

// Tessellation evaluation shaders whose outputs aren't linear in gl_TessCoord, through an out argument, through a global
// initializer and through a buffer write.
TEST(glsl_tess_eval_nonlinear_outputs) {
    const char* vs = "#version 460\nvoid main() { gl_Position = vec4(0); }";
    const char* fs = "#version 460\nin float v; out vec4 o; void main() { o = vec4(v, 1, 0, 1); }";
    glPatchParameteri(GL_PATCH_VERTICES, 3);
    const float outer[4] = {8, 8, 8, 8}, inner[2] = {8, 8};
    glPatchParameterfv(GL_PATCH_DEFAULT_OUTER_LEVEL, outer);
    glPatchParameterfv(GL_PATCH_DEFAULT_INNER_LEVEL, inner);
    struct { const char* decl; const char* body; float at; } cases[] = {
        {"", "float ip; modf(gl_TessCoord.x * 2., ip); v = ip;", 0.0f},                // 0 but at the far corner's last ring
        {"float u = gl_TessCoord.x;", "v = u * u;", 0.25f * 0.25f},
    };
    for (auto& c : cases) {
        std::string tes = std::string("#version 460\nlayout(triangles) in; out float v;\n") + c.decl + "\nvoid main() { " + c.body +
                          " gl_Position = vec4(gl_TessCoord.x * 4. - 1., gl_TessCoord.y * 4. - 1., 0, 1); }";
        GLuint p = link({{GL_VERTEX_SHADER, vs}, {GL_TESS_EVALUATION_SHADER, tes.c_str()}, {GL_FRAGMENT_SHADER, fs}});
        CHECK(p != 0);
        glUseProgram(p);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_PATCHES, 0, 3);
        GLint vp[4];
        glGetIntegerv(GL_VIEWPORT, vp);
        // gl_TessCoord.x = 0.25 at the middle of the window
        uint8_t px[4];
        glReadPixels(vp[2] / 2, vp[3] / 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        CHECK_EQ(px[1], 255);
        CHECK(std::abs(px[0] - c.at * 255) < 5);
        glDeleteProgram(p);
    }
    CHECK_GL();
}

// Functions of the extensions that name the sampler type (EXT_gpu_shader4, ARB_shader_texture_lod, EXT_texture_array), and
// ARB_shader_atomic_counter_ops' own names.
TEST(glsl_extension_functions) {
    GLuint tex[2];
    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    const GLubyte red[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255}, blue[4] = {0, 0, 255, 255};
    glTexStorage2D(GL_TEXTURE_2D, 2, GL_RGBA8, 2, 2);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexSubImage2D(GL_TEXTURE_2D, 1, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, blue);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    const GLint seven[4] = {7, 0, 0, 0};
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32I, 1, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA_INTEGER, GL_INT, seven);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    GLuint p = link({{GL_VERTEX_SHADER, kFullscreen}, {GL_FRAGMENT_SHADER, R"(#version 120
#extension GL_EXT_gpu_shader4 : enable
#extension GL_ARB_shader_texture_lod : enable
uniform sampler2D s;
uniform isampler2D i;
uniform sampler2DRect r;
uniform sampler1DArray a;
void main() {
    unsigned int n = 1u;
    vec4 c = texture2DLodOffset(s, vec2(0.25), 0.0, ivec2(1, 0));             // (0, 1, 0, 1)
    c += texture2DGrad(s, vec2(0.25), vec2(4.0), vec2(4.0));                    // (0, 0, 1, 1)
    c.r = texture2D(i, vec2(0.5)).r == 7 && texelFetch2DOffset(s, ivec2(0), 0, ivec2(1)) == vec4(1) ? float(n) : 0.5;
    if (c.r == 0.25) c = texture2DRectProjGradARB(r, vec3(1), vec2(1), vec2(1)) + vec4(textureSize1DArray(a, 0), 0, 0);
    gl_FragColor = c;
})"}});
    CHECK(p != 0);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "i"), 1);
    glUniform1i(glGetUniformLocation(p, "r"), 2);
    glUniform1i(glGetUniformLocation(p, "a"), 3);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(10, 10, 255, 255, 255, 255);
    glDeleteProgram(p);
    glActiveTexture(GL_TEXTURE0);
    glDeleteTextures(2, tex);
    CHECK(compiles(GL_FRAGMENT_SHADER, "#version 430\n#extension GL_ARB_shader_atomic_counter_ops : enable\nlayout(binding = 0) uniform atomic_uint c;\n"
                                       "out vec4 o; void main() { o = vec4(atomicCounterAddARB(c, 2u) + atomicCounterCompSwapARB(c, 1u, 2u)); }"));
    CHECK_GL();
}

// layout(component): several fragment outputs fill one color.
TEST(glsl_fragment_output_components) {
    GLuint p = link({{GL_VERTEX_SHADER, kFullscreen}, {GL_FRAGMENT_SHADER, R"(#version 460
layout(location = 0, component = 3) out float a;
layout(location = 0, component = 1) out vec2 gb;
layout(location = 0, component = 0) out float r;
void main() { r = 1; gb = vec2(0, 1); a = 0.5; })"}});
    CHECK(p != 0);
    glUseProgram(p);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(10, 10, 255, 0, 255, 128);
    glDeleteProgram(p);
    CHECK_EQ(link({{GL_VERTEX_SHADER, kFullscreen}, {GL_FRAGMENT_SHADER, "#version 460\nlayout(location = 0) out vec2 a; layout(location = 0, component = 1) out "
                                                                        "float b; void main() { a = vec2(1); b = 1; }"}}), 0);
    CHECK_GL();
}

// Builtin functions of constants are constant expressions, usable as array sizes.
TEST(glsl_constant_builtins) {
    const char* exprs[][2] = {
        {"int(determinant(mat3(2, 0, 0, 0, 3, 0, 1, 1, 4)))", "24"},
        {"int((mat2(1, 2, 3, 4) * vec2(5, 6)).y)", "34"},
        {"int((vec2(5, 6) * mat2(1, 2, 3, 4)).y)", "39"},
        {"int((mat2(1, 2, 3, 4) * mat2(5, 6, 7, 8))[1][0])", "31"},
        {"int(transpose(mat3x2(1, 2, 3, 4, 5, 6))[1][2])", "6"},
        {"int(outerProduct(vec2(1, 2), vec3(3, 4, 5))[2][1])", "10"},
        {"int(round(4.0 * inverse(mat2(2, 0, 0, 4))[1][1]))", "1"},
        {"int(cross(vec3(1, 2, 3), vec3(3, 4, 6)).y)", "3"},
        {"int(distance(vec2(1), vec2(4, 5)))", "5"},
        {"int(reflect(vec2(1, -3), vec2(0, 1)).y)", "3"},
        {"int(faceforward(vec2(3), vec2(1), vec2(-1)).x)", "3"},
        {"(all(lessThan(ivec2(1, 2), ivec2(2, 3))) && any(notEqual(uvec2(1), uvec2(1, 2))) && !any(not(bvec2(true))) ? 7 : 1)", "7"},
        {"bitCount(0xff0u)", "8"},
        {"findMSB(-256)", "7"},
        {"findLSB(16)", "4"},
        {"int(fma(2.0, 3.0, 4.0))", "10"},
        {"int(cosh(0.0) + atan(0.0) + 1.0)", "2"},
    };
    for (auto& [e, want] : exprs) {
        auto r = run("const int n = " + std::string(e) + ";\nint a[n];\n",
                     "    a[0] = 1;\n    r[0] = float(a.length());\n    r[1] = float(a[0]);");
        if (r[0] != (float)atoi(want)) fprintf(stderr, "%s = %g, expected %s\n", e, r[0], want);
        CHECK(r[0] == (float)atoi(want));
    }
}

// Metal's compiler nests 256 brackets at most; long operator chains and else-if ladders don't need them.
TEST(glsl_long_chains) {
    std::string sum = "r[0]", ladder = "    int k = int(r[1]) + 300;\n";
    for (int i = 0; i < 600; i++) sum += " + 1.0 * r[1]";
    for (int i = 0; i < 500; i++) ladder += (i ? "    else if (k == " : "    if (k == ") + std::to_string(i) + ") r[2] = " + std::to_string(i) + ".0;\n";
    auto r = run("", ladder + "    r[1] = 1; r[0] = 0;\n    r[0] = " + sum + ";\n");
    CHECK(r[0] == 600);
    CHECK(r[2] == 299);  // r[1] is -1 at first
}

// Source that would overflow the stack, or never finish, is an error.
TEST(glsl_excessive_nesting_is_an_error) {
    const std::string head = "#version 460\nout vec4 c;\n";
    CHECK(!compiles(GL_FRAGMENT_SHADER, (head + "void main() { c = vec4(" + std::string(50000, '(') + "1" + std::string(50000, ')') + "); }").c_str()));
    CHECK(!compiles(GL_FRAGMENT_SHADER, (head + "#if " + std::string(50000, '(') + "1" + std::string(50000, ')') + "\n#endif\nvoid main() {}").c_str()));
    std::string bomb = head + "#define A0 1.0\n";
    for (int i = 1; i < 40; i++) bomb += "#define A" + std::to_string(i) + " A" + std::to_string(i - 1) + " + A" + std::to_string(i - 1) + "\n";
    CHECK(!compiles(GL_FRAGMENT_SHADER, (bomb + "void main() { c = vec4(A39); }").c_str()));
    CHECK(!compiles(GL_VERTEX_SHADER, "#version 460\nlayout(location = 0) out float a[1000000000];\nvoid main() { gl_Position = vec4(0); }"));
}

TEST(glsl_preprocessor_expressions) {
    auto r = run("#define DECL(a, b) float a##b\n#line 10 + 5\nconst int line = __LINE__;\n", R"(
    DECL(, foo) = 1.0;
    DECL(bar, ) = 2.0;
    r[0] = foo; r[1] = bar; r[2] = float(line);)");
    CHECK(r[0] == 1 && r[1] == 2 && r[2] == 15);
}

TEST(glsl_shader_source_identity) {
    // Same bytes, two different __FILE__ values. Change the partition and then
    // recreate the original shader after deleting the first GL object.
    const char* parts[] = {"#version 460\n", "#if __FILE__ != 1\n#error wrong file\n#endif\nvoid main() {}"};
    std::string single = std::string(parts[0]) + parts[1];
    for (int i = 0; i < 2; i++) {
        GLuint s = glCreateShader(GL_VERTEX_SHADER);
        glShaderSource(s, 2, parts, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        CHECK(ok);
        glDeleteShader(s);
        CHECK(!compiles(GL_VERTEX_SHADER, single.c_str()));
    }
    // Compiling identical source for another stage has to validate its built-ins.
    CHECK(compiles(GL_VERTEX_SHADER, kFullscreen));
    CHECK(!compiles(GL_FRAGMENT_SHADER, kFullscreen));
    CHECK_GL();
}

// Recreating the same stages can reuse their link and library, but each program gets
// its own uniform state, and changing the link inputs must change the executable.
TEST(glsl_reloaded_program_state) {
    const char* vs = R"(#version 430
        in vec4 color;
        out vec4 v;
        void main() {
            v = color;
            gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1);
        })";
    const char* fs = R"(#version 430
        in vec4 v;
        out vec4 c;
        uniform float scale = 1.0;
        void main() { c = vec4(v.rgb * scale, 1); })";
    auto make = [&] {
        GLuint p = glCreateProgram();
        for (GLuint s : {shader(GL_VERTEX_SHADER, vs), shader(GL_FRAGMENT_SHADER, fs)}) {
            glAttachShader(p, s);
            glDeleteShader(s);
        }
        glBindAttribLocation(p, 2, "color");
        glLinkProgram(p);
        return p;
    };
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glVertexAttrib4f(2, 1, 0, 0, 1);
    glVertexAttrib4f(3, 0, 1, 0, 1);
    GLuint a = make();
    glUseProgram(a);
    glUniform1f(glGetUniformLocation(a, "scale"), 0.5f);
    GLuint b = make();
    glUseProgram(b);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(10, 10, 255, 0, 0, 255);
    glUseProgram(a);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(10, 10, 128, 0, 0, 255);
    glLinkProgram(a);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(10, 10, 255, 0, 0, 255);
    glBindAttribLocation(a, 3, "color");
    glLinkProgram(a);
    CHECK_EQ(glGetAttribLocation(a, "color"), 3);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(10, 10, 0, 255, 0, 255);
    glBindFragDataLocation(a, 1, "c");
    glLinkProgram(a);
    CHECK_EQ(glGetFragDataLocation(a, "c"), 1);
    CHECK_EQ(glGetFragDataLocation(b, "c"), 0);
    glUseProgram(0);
    glDeleteProgram(a);
    glDeleteProgram(b);
    glDeleteVertexArrays(1, &vao);
    CHECK_GL();
}

// Name and resource queries answer for the last link and the current bindings; so do the subroutines of the current program.
TEST(program_queries_follow_relinks) {
    auto source = [](const char* uniform, const char* functions) {
        return "#version 430\nout vec4 c; uniform vec4 " + std::string(uniform) + "[3]; layout(std140) uniform B { vec4 b; };\n"
               "subroutine vec4 S(); subroutine uniform S s;\n" + functions + "void main() { c = s() + 0.0 * (" + uniform + "[0] + " + uniform + "[2] + b); }";
    };
    std::string f1 = source("first", "subroutine(S) vec4 red() { return vec4(1, 0, 0, 1); }\n");
    std::string f2 = source("second", "vec4 unused() { return vec4(0); }\nsubroutine(S) vec4 green() { return vec4(0, 1, 0, 1); }\n");
    GLuint p = glCreateProgram(), vs = shader(GL_VERTEX_SHADER, kFullscreen), a = shader(GL_FRAGMENT_SHADER, f1.c_str()), b = shader(GL_FRAGMENT_SHADER, f2.c_str());
    glAttachShader(p, vs);
    glAttachShader(p, a);
    glLinkProgram(p);
    glUseProgram(p);
    GLint l = glGetUniformLocation(p, "first");
    CHECK(l >= 0);
    CHECK_EQ(glGetUniformLocation(p, "first[0]"), l);
    CHECK_EQ(glGetUniformLocation(p, "first[2]"), l + 2);
    CHECK_EQ(glGetUniformLocation(p, "first[3]"), -1);
    CHECK_EQ(glGetUniformLocation(p, "first["), -1);
    CHECK_EQ(glGetUniformLocation(p, "b"), -1);
    CHECK(glGetProgramResourceIndex(p, GL_UNIFORM, "first") != GL_INVALID_INDEX);
    const GLenum prop = GL_BUFFER_BINDING;
    GLint binding = -1;
    for (GLuint want : {3u, 5u}) {
        glUniformBlockBinding(p, 0, want);
        glGetProgramResourceiv(p, GL_UNIFORM_BLOCK, 0, 1, &prop, 1, nullptr, &binding);
        CHECK_EQ(binding, want);
    }
    glDetachShader(p, a);
    glAttachShader(p, b);
    glLinkProgram(p);
    CHECK_EQ(glGetUniformLocation(p, "first"), -1);
    CHECK(glGetUniformLocation(p, "second[1]") >= 0);
    CHECK_EQ(glGetProgramResourceIndex(p, GL_UNIFORM, "first"), GL_INVALID_INDEX);
    CHECK(glGetProgramResourceIndex(p, GL_UNIFORM, "second") != GL_INVALID_INDEX);
    GLuint ub;
    glGenBuffers(1, &ub);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ub);
    glBufferData(GL_UNIFORM_BUFFER, 16, nullptr, GL_STATIC_DRAW);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(10, 10, 0, 255, 0, 255);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &ub);
    for (GLuint s : {vs, a, b}) glDeleteShader(s);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(glsl_patch_empty_pattern) {
    const char* key = "METALGLDRV_GLSL_PATCH";
    const char* previous = getenv(key);
    std::string saved = previous ? previous : "";
    bool restore = previous != nullptr;
    setenv(key, "=>bad;;old=>new;;erase=>", 1);
    GLuint s = glCreateShader(GL_VERTEX_SHADER);
    const char* source = "old eraseold";
    glShaderSource(s, 1, &source, nullptr);
    if (restore) setenv(key, saved.c_str(), 1);
    else unsetenv(key);
    char out[32] = {};
    glGetShaderSource(s, sizeof out, nullptr, out);
    CHECK(std::string(out) == "new new");
    glDeleteShader(s);
    CHECK_GL();
}

// A backend compile error during glLinkProgram must leave the current
// executable and its uniform values available until glUseProgram changes it.
TEST(glsl_failed_backend_relink) {
    if (getenv("METALGLDRV_LAZY_COMPILE") || getenv("METALGLDRV_MSL_OVERRIDE")) return;
    GLuint p = link({{GL_VERTEX_SHADER, kFullscreen},
                     {GL_FRAGMENT_SHADER, "#version 330\nuniform vec4 color; out vec4 c; void main(){ c=color; }"}});
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform4f(glGetUniformLocation(p, "color"), 0, 1, 0, 1);

    std::string path = (std::filesystem::temp_directory_path() / "mgl-relink-XXXXXX").string();
    int fd = mkstemp(path.data());
    CHECK(fd >= 0);
    if (fd < 0) return;
    const char rule[] = "using namespace metal;\n----\nusing namespace metal;\n#error relink test\n";
    CHECK_EQ(write(fd, rule, sizeof(rule) - 1), sizeof(rule) - 1);
    close(fd);
    bool suppressDump = !getenv("METALGLDRV_DUMP_FAILED_MSL");
    if (suppressDump) setenv("METALGLDRV_DUMP_FAILED_MSL", "0", 1);
    setenv("METALGLDRV_MSL_OVERRIDE", path.c_str(), 1);
    glLinkProgram(p);
    unsetenv("METALGLDRV_MSL_OVERRIDE");
    if (suppressDump) unsetenv("METALGLDRV_DUMP_FAILED_MSL");
    unlink(path.c_str());
    GLint linked;
    glGetProgramiv(p, GL_LINK_STATUS, &linked);
    CHECK_EQ(linked, GL_FALSE);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(8, 8, 0, 255, 0, 255);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &linked);
    CHECK_EQ(linked, GL_TRUE);
    glUniform4f(glGetUniformLocation(p, "color"), 1, 0, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(8, 8, 255, 0, 0, 255);
    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    CHECK_GL();
}
