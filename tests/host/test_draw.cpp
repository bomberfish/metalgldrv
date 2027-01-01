// End-to-end draw tests (GLSL -> MSL -> Metal 4).
#include "harness.h"
#include <cmath>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static const char* kVS = R"(#version 330 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec4 aColor;
out vec4 vColor;
void main() { vColor = aColor; gl_Position = vec4(aPos, 0.0, 1.0); }
)";
static const char* kFS = R"(#version 330 core
in vec4 vColor;
out vec4 fragColor;
void main() { fragColor = vColor; }
)";

struct Vtx {
    float x, y;
    float r, g, b, a;
};

static GLuint makeVao(const Vtx* v, int n, GLuint* vboOut) {
    GLuint vao, vbo;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(Vtx) * n, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(Vtx), (void*)0);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Vtx), (void*)8);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    if (vboOut) *vboOut = vbo;
    return vao;
}

TEST(draw_triangle) {
    GLuint p = compileProgram(kVS, kFS);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK(ok);
    // bottom-left half of the viewport: triangle (-1,-1) (1,-1) (-1,1)
    Vtx v[3] = {{-1, -1, 1, 0, 0, 1}, {1, -1, 1, 0, 0, 1}, {-1, 1, 1, 0, 0, 1}};
    GLuint vbo, vao = makeVao(v, 3, &vbo);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(2, 2, 255, 0, 0, 255);      // bottom-left in GL coordinates
    CHECK_PIXEL(61, 61, 0, 0, 255, 255);    // top-right untouched
    CHECK_PIXEL(2, 60, 255, 0, 0, 255);     // near top-left corner (inside)
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(draw_interpolation_and_viewport) {
    GLuint p = compileProgram(kVS, kFS);
    Vtx v[4] = {{-1, -1, 1, 0, 0, 1}, {1, -1, 0, 1, 0, 1}, {-1, 1, 0, 0, 1, 1}, {1, 1, 1, 1, 1, 1}};
    GLuint vbo, vao = makeVao(v, 4, &vbo);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);
    glViewport(32, 0, 32, 32);  // bottom-right quadrant
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glViewport(0, 0, 64, 64);
    uint8_t px[4];
    readPixel(33, 1, px);
    CHECK(px[0] > 200 && px[1] < 40 && px[2] < 40);  // near red corner
    readPixel(62, 1, px);
    CHECK(px[1] > 200 && px[0] < 40);                // near green corner
    readPixel(33, 30, px);
    CHECK(px[2] > 200 && px[0] < 40);                // near blue corner
    CHECK_PIXEL(10, 10, 0, 0, 0, 255);               // outside viewport
    CHECK_PIXEL(40, 40, 0, 0, 0, 255);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(draw_uniforms_and_ubo) {
    const char* vs = R"(#version 330 core
layout(location = 0) in vec2 aPos;
uniform vec2 uOffset;
uniform mat2 uRot;
void main() { gl_Position = vec4(uRot * aPos + uOffset, 0.0, 1.0); }
)";
    const char* fs = R"(#version 330 core
layout(std140) uniform Colors { vec4 tint; float scale; };
uniform vec4 uColor;
out vec4 o;
void main() { o = uColor * tint * scale; }
)";
    GLuint p = compileProgram(vs, fs);
    glUseProgram(p);
    GLint lo = glGetUniformLocation(p, "uOffset"), lr = glGetUniformLocation(p, "uRot"), lc = glGetUniformLocation(p, "uColor");
    CHECK(lo >= 0 && lr >= 0 && lc >= 0);
    glUniform2f(lo, 0.5f, 0.5f);
    float rot[4] = {1, 0, 0, 1};
    glUniformMatrix2fv(lr, 1, GL_FALSE, rot);
    glUniform4f(lc, 1, 1, 1, 1);
    GLuint bi = glGetUniformBlockIndex(p, "Colors");
    CHECK(bi != GL_INVALID_INDEX);
    GLint bsize = 0;
    glGetActiveUniformBlockiv(p, bi, GL_UNIFORM_BLOCK_DATA_SIZE, &bsize);
    CHECK_EQ(bsize, 32);
    glUniformBlockBinding(p, bi, 3);
    float data[8] = {0, 1, 0, 1, 0.5f, 0, 0, 0};
    GLuint ubo;
    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof data, data, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, ubo);
    Vtx v[3] = {{-0.5f, -0.5f}, {0.5f, -0.5f}, {-0.5f, 0.5f}};
    GLuint vbo, vao = makeVao(v, 3, &vbo);
    glDisableVertexAttribArray(1);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    // triangle moved to the upper-right quadrant: (0,0)-(1,0)-(0,1) NDC
    CHECK_PIXEL(36, 36, 0, 128, 0, 128);
    CHECK_PIXEL(20, 20, 0, 0, 0, 0);
    // Update the UBO between draws: the earlier draw must keep the old contents.
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    float data2[8] = {1, 0, 0, 1, 1, 0, 0, 0};
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof data2, data2);
    glUniform2f(lo, -0.5f, -0.5f);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(36, 36, 0, 128, 0, 128);
    CHECK_PIXEL(4, 4, 255, 0, 0, 255);
    glDeleteBuffers(1, &ubo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(draw_texture_sampling) {
    const char* vs = R"(#version 330 core
layout(location = 0) in vec2 aPos;
out vec2 uv;
void main() { uv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }
)";
    const char* fs = R"(#version 330 core
in vec2 uv;
uniform sampler2D tex;
out vec4 o;
void main() { o = texture(tex, uv); }
)";
    GLuint p = compileProgram(vs, fs);
    // 2x2 texture: bottom row red/green, top row blue/white (GL row 0 = bottom)
    uint32_t px[4] = {0xff0000ffu, 0xff00ff00u, 0xffff0000u, 0xffffffffu};
    GLuint t;
    glGenTextures(1, &t);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "tex"), 2);
    Vtx v[4] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
    GLuint vbo, vao = makeVao(v, 4, &vbo);
    glDisableVertexAttribArray(1);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    CHECK_PIXEL(8, 8, 255, 0, 0, 255);
    CHECK_PIXEL(56, 8, 0, 255, 0, 255);
    CHECK_PIXEL(8, 56, 0, 0, 255, 255);
    CHECK_PIXEL(56, 56, 255, 255, 255, 255);
    // incomplete texture (mipmapped min filter, no mips) samples (0,0,0,1)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    CHECK_PIXEL(8, 8, 0, 0, 0, 255);
    glActiveTexture(GL_TEXTURE0);
    glDeleteTextures(1, &t);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(draw_depth_and_blend) {
    const char* vs = R"(#version 330 core
layout(location = 0) in vec2 aPos;
uniform float uZ;
void main() { gl_Position = vec4(aPos, uZ, 1.0); }
)";
    const char* fs = R"(#version 330 core
uniform vec4 uColor;
out vec4 o;
void main() { o = uColor; }
)";
    GLuint p = compileProgram(vs, fs);
    glUseProgram(p);
    GLint lz = glGetUniformLocation(p, "uZ"), lc = glGetUniformLocation(p, "uColor");
    Vtx v[4] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
    GLuint vbo, vao = makeVao(v, 4, &vbo);
    glDisableVertexAttribArray(1);
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glUniform1f(lz, 0.5f);
    glUniform4f(lc, 1, 0, 0, 1);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glUniform1f(lz, 0.8f);  // behind -> rejected
    glUniform4f(lc, 0, 1, 0, 1);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    CHECK_PIXEL(10, 10, 255, 0, 0, 255);
    float d = 0;
    glReadPixels(10, 10, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    CHECK(fabsf(d - 0.75f) < 1e-4f);  // GL window z = (0.5 + 1) / 2
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUniform4f(lc, 0, 0, 1, 0.5f);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisable(GL_BLEND);
    CHECK_PIXEL(10, 10, 128, 0, 128, 191);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(draw_elements_instanced_fan) {
    const char* vs = R"(#version 330 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec4 aColor;
out vec4 vColor;
void main() {
    vColor = aColor;
    gl_Position = vec4(aPos * 0.2 + vec2(-0.75 + 0.5 * float(gl_InstanceID), 0.0), 0.0, 1.0);
}
)";
    GLuint p = compileProgram(vs, kFS);
    glUseProgram(p);
    Vtx v[4] = {{-1, -1, 1, 1, 0, 1}, {1, -1, 1, 1, 0, 1}, {1, 1, 1, 1, 0, 1}, {-1, 1, 1, 1, 0, 1}};
    GLuint vbo, vao = makeVao(v, 4, &vbo);
    GLuint ebo;
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, nullptr, 4);
    // instances at x centers -0.75,-0.25,0.25,0.75 (pixels 8,24,40,56), y center 32
    CHECK_PIXEL(8, 32, 255, 255, 0, 255);
    CHECK_PIXEL(24, 32, 255, 255, 0, 255);
    CHECK_PIXEL(56, 32, 255, 255, 0, 255);
    CHECK_PIXEL(16, 32, 0, 0, 0, 255);
    CHECK_PIXEL(8, 50, 0, 0, 0, 255);
    // triangle fan (CPU-expanded) + ubyte indices
    glClear(GL_COLOR_BUFFER_BIT);
    uint8_t idx8[4] = {0, 1, 2, 3};
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx8, idx8, GL_STATIC_DRAW);
    glDrawElements(GL_TRIANGLE_FAN, 4, GL_UNSIGNED_BYTE, nullptr);
    CHECK_PIXEL(8, 32, 255, 255, 0, 255);
    CHECK_PIXEL(24, 32, 0, 0, 0, 255);
    glDeleteBuffers(1, &ebo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(draw_fbo_mrt_and_cull) {
    const char* fs = R"(#version 330 core
layout(location = 0) out vec4 o0;
layout(location = 1) out uvec4 o1;
void main() { o0 = vec4(0.0, 1.0, 0.0, 1.0); o1 = uvec4(gl_FragCoord.xy, 42u, 7u); }
)";
    GLuint p = compileProgram(kVS, fs);
    GLuint tex[2], fb;
    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32UI, 16, 16);
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, tex[1], 0);
    GLenum bufs[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers(2, bufs);
    glViewport(0, 0, 16, 16);
    float zero[4] = {0, 0, 0, 0};
    GLuint uzero[4] = {0, 0, 0, 0};
    glClearBufferfv(GL_COLOR, 0, zero);
    glClearBufferuiv(GL_COLOR, 1, uzero);
    glUseProgram(p);
    // CCW full-screen quad; then cull back faces with a CW triangle that must vanish
    Vtx v[4] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
    GLuint vbo, vao = makeVao(v, 4, &vbo);
    glDisableVertexAttribArray(1);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glDrawArrays(GL_TRIANGLES, 0, 3);  // (-1,-1),(1,-1),(-1,1): CCW -> drawn
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    CHECK_PIXEL(1, 1, 0, 255, 0, 255);
    CHECK_PIXEL(14, 14, 0, 0, 0, 0);
    glDrawArrays(GL_TRIANGLES, 1, 3);  // (1,-1),(-1,1),(1,1): CW -> culled
    CHECK_PIXEL(14, 14, 0, 0, 0, 0);
    glDisable(GL_CULL_FACE);
    glReadBuffer(GL_COLOR_ATTACHMENT1);
    GLuint u[4] = {};
    glReadPixels(3, 2, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, u);
    CHECK_EQ(u[0], 3u);  // gl_FragCoord.x = 3.5
    CHECK_EQ(u[1], 2u);  // gl_FragCoord.y = 2.5 (GL convention, bottom-up)
    CHECK_EQ(u[2], 42u);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 64, 64);
    glDeleteFramebuffers(1, &fb);
    glDeleteTextures(2, tex);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(compute_ssbo) {
    const char* cs = R"(#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 1) buffer Data { uint values[]; };
uniform uint uMul;
void main() { uint i = gl_GlobalInvocationID.x; if (i < values.length()) values[i] = i * uMul; }
)";
    GLuint s = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(s, 1, &cs, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    CHECK(ok);
    GLuint p = glCreateProgram();
    glAttachShader(p, s);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK(ok);
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 1000 * 4, nullptr, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, b);
    glUseProgram(p);
    glUniform1ui(glGetUniformLocation(p, "uMul"), 3);
    glDispatchCompute(16, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    std::vector<uint32_t> out(1000);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 4000, out.data());
    CHECK_EQ(out[0], 0u);
    CHECK_EQ(out[999], 2997u);
    CHECK_EQ(out[500], 1500u);
    glDeleteBuffers(1, &b);
    glDeleteShader(s);
    glDeleteProgram(p);
    CHECK_GL();
}

// ARB_gpu_shader_int64 uniforms and buffers; KHR_shader_subgroup queries.
TEST(compute_int64_uniforms_and_subgroup_queries) {
    const char* cs = R"(#version 450 core
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
layout(local_size_x = 32) in;
layout(std430, binding = 1) buffer Data { int64_t s; u64vec2 v; uint64_t lanes[32]; };
uniform int64_t uS;
uniform u64vec2 uV;
void main() {
    if (gl_LocalInvocationIndex == 0u) { s = uS * 2l; v = uV + 1ul; }
    lanes[gl_LocalInvocationIndex] = uint64_t(gl_SubgroupInvocationID) << 40;
}
)";
    GLuint s = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(s, 1, &cs, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    CHECK(ok);
    GLuint p = glCreateProgram();
    glAttachShader(p, s);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK(ok);
    GLint locS = glGetUniformLocation(p, "uS"), locV = glGetUniformLocation(p, "uV");
    GLint size = 0;
    GLenum type = 0;
    char name[16];
    GLint nu = 0;
    glGetProgramiv(p, GL_ACTIVE_UNIFORMS, &nu);
    bool sawV = false;
    for (GLint i = 0; i < nu; i++) {
        glGetActiveUniform(p, (GLuint)i, sizeof name, nullptr, &size, &type, name);
        if (!strcmp(name, "uV")) sawV = type == GL_UNSIGNED_INT64_VEC2_ARB;
    }
    CHECK(sawV);
    glUseProgram(p);
    glUniform1i64ARB(locS, -0x123456789ll);
    const GLuint64 v2[2] = {0xFFFFFFFF00000000ull, 41};
    glProgramUniform2ui64vARB(p, locV, 1, v2);
    GLint64 gs = 0;
    glGetUniformi64vARB(p, locS, &gs);
    CHECK_EQ(gs, (GLint64)-0x123456789ll);
    glUniform1i(locS, 1);  // type mismatch
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_OPERATION);
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 32 + 8 * 32, nullptr, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, b);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    std::vector<uint64_t> out(4 + 32);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 8 * out.size(), out.data());
    CHECK_EQ((int64_t)out[0], (int64_t)-0x2468ACF12ll);
    CHECK_EQ(out[2], 0xFFFFFFFF00000001ull);  // v at offset 16
    CHECK_EQ(out[3], 42ull);
    CHECK_EQ(out[4 + 5], 5ull << 40);
    GLint sgSize = 0, stages = 0, features = 0;
    glGetIntegerv(GL_SUBGROUP_SIZE_KHR, &sgSize);
    glGetIntegerv(GL_SUBGROUP_SUPPORTED_STAGES_KHR, &stages);
    glGetIntegerv(GL_SUBGROUP_SUPPORTED_FEATURES_KHR, &features);
    CHECK_EQ(sgSize, 32);
    CHECK_EQ(stages, 0x3F);
    CHECK_EQ(features, 0x1FF);
    glDeleteBuffers(1, &b);
    glDeleteShader(s);
    glDeleteProgram(p);
    CHECK_GL();
}

// gl_LocalInvocationIndex / gl_LocalInvocationID for multi-dimensional work groups
// (compute_shader.one-work-group).
static GLuint computeProgram(const std::string& src) {
    const char* c = src.c_str();
    GLuint s = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(s, 1, &c, nullptr);
    glCompileShader(s);
    GLuint p = glCreateProgram();
    glAttachShader(p, s);
    glDeleteShader(s);
    glLinkProgram(p);
    return p;
}
TEST(compute_local_ids_respecified_buffer) {
    GLuint b = 0, ib = 0;
    glGenBuffers(1, &b);
    glGenBuffers(1, &ib);
    struct It { int x, y, z, binding; bool indirect; } its[] = {{16, 1, 1, 0, true}, {8, 8, 1, 1, false}, {4, 4, 4, 2, true}, {1, 2, 3, 3, false}, {32, 1, 32, 7, true}};
    for (const It& it : its) {
        char src[1024];
        snprintf(src, sizeof src,
                 "#version 430 core\nlayout(local_size_x = %d, local_size_y = %d, local_size_z = %d) in;\n"
                 "layout(std430, binding = %d) buffer Output { uvec4 local_id[]; } g_out;\n"
                 "void main() {\n  if (gl_WorkGroupSize == uvec3(%d, %d, %d) && gl_WorkGroupID == uvec3(0) &&\n"
                 "      gl_GlobalInvocationID == gl_LocalInvocationID) {\n"
                 "    g_out.local_id[gl_LocalInvocationIndex] = uvec4(gl_LocalInvocationID, 0);\n"
                 "  } else {\n    g_out.local_id[gl_LocalInvocationIndex] = uvec4(0xffff);\n  }\n}\n",
                 it.x, it.y, it.z, it.binding, it.x, it.y, it.z);
        GLuint p = computeProgram(src);
        int n = it.x * it.y * it.z;
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, it.binding, b);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 16 * n, nullptr, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        glUseProgram(p);
        if (it.indirect) {
            const GLuint groups[3] = {1, 1, 1};
            glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, ib);
            glBufferData(GL_DISPATCH_INDIRECT_BUFFER, sizeof groups, groups, GL_STATIC_DRAW);
            glDispatchComputeIndirect(0);
        } else {
            glDispatchCompute(1, 1, 1);
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        const GLuint* d = (const GLuint*)glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, 16 * n, GL_MAP_READ_BIT);
        CHECK(d != nullptr);
        if (d) {
            int bad = 0;
            for (int i = 0; i < n; i++) {
                int x = i % it.x, y = (i / it.x) % it.y, z = i / (it.x * it.y);
                if (d[4 * i] != (GLuint)x || d[4 * i + 1] != (GLuint)y || d[4 * i + 2] != (GLuint)z) bad++;
            }
            CHECK_EQ(bad, 0);
        }
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        glUseProgram(0);
        glDeleteProgram(p);
    }
    glDeleteBuffers(1, &b);
    glDeleteBuffers(1, &ib);
    CHECK_GL();
}

// Clearing a layered multisample array attachment clears every layer (compute_shader.resource-texture).
TEST(layered_clear_ms_array) {
    GLuint tex, tex2d, fbo, buf;
    glGenTextures(1, &tex2d);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex2d);
    glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA32F, 4, 4, GL_FALSE);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, tex);
    glTexImage3DMultisample(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 4, GL_RGBA32F, 4, 4, 3, GL_FALSE);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    const float v[4] = {123, 123, 123, 123};
    // A clear of another attachment first leaves a pass open on this framebuffer.
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex2d, 0);
    glClearBufferfv(GL_COLOR, 0, v);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex, 0);
    glClearBufferfv(GL_COLOR, 0, v);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    GLuint p = computeProgram(
        "#version 430 core\nlayout(local_size_x = 1) in;\nuniform sampler2DMSArray s;\n"
        "layout(std430, binding = 0) buffer O { vec4 o[3]; };\n"
        "void main() { for (int l = 0; l < 3; l++) o[l] = texelFetch(s, ivec3(1, 2, l), 2); }\n");
    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 48, nullptr, GL_DYNAMIC_READ);
    glUseProgram(p);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    float out[12] = {};
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
    for (int l = 0; l < 3; l++) CHECK_EQ((int)out[4 * l], 123);
    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    glDeleteTextures(1, &tex2d);
    CHECK_GL();
}

// 124 varying components into the fragment shader (Metal's limit; GL 4.6 asks for 128).
static int kNV = getenv("NV") ? atoi(getenv("NV")) : 31;  // TODO: GL needs 32 (128 comps); Metal stops at 124
TEST(varyings_124_components) {
    std::string vs = "#version 460 core\nlayout(location=0) in vec2 p;\n", fs = "#version 460 core\nout vec4 o;\n";
    std::string vb = "void main(){ gl_Position = vec4(p,0,1);\n", fb = "void main(){ vec4 s = vec4(0);\n";
    for (int i = 0; i < kNV; i++) {
        vs += "out vec4 v" + std::to_string(i) + ";\n";
        fs += "in vec4 v" + std::to_string(i) + ";\n";
        vb += " v" + std::to_string(i) + " = vec4(" + std::to_string(i) + ".0/1024.0);\n";
        fb += " s += v" + std::to_string(i) + ";\n";
    }
    vs += vb + "}\n";
    fs += fb + " o = s; }\n";
    std::string log;
    GLuint p = compileProgram(vs.c_str(), fs.c_str(), &log);
    if (!p) fprintf(stderr, "  %s\n", log.c_str());
    CHECK(p != 0);
    GLuint vao, vb2;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    float q[] = {-1, -1, 1, -1, -1, 1, 1, 1};
    glGenBuffers(1, &vb2);
    glBindBuffer(GL_ARRAY_BUFFER, vb2);
    glBufferData(GL_ARRAY_BUFFER, sizeof q, q, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray(0);
    glUseProgram(p);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    // sum of i/1024 for i<31 = 465/1024 -> 116
    CHECK_PIXEL(8, 8, 116, 116, 116, 116);
    glDeleteProgram(p);
    glDeleteBuffers(1, &vb2);
    glDeleteVertexArrays(1, &vao);
    CHECK_GL();
}

// Unigine declares several outputs, writes one and binds them all to location 0: only active
// outputs may share a location, so the link succeeds and the written one lands in color 0.
TEST(frag_data_location_inactive_overlap) {
    const char* vs = R"(#version 150
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0, 0, 1); })";
    const char* fs = R"(#version 150
out vec4 s_frag_color; out vec4 s_frag_data_0; out vec4 s_frag_data_1;
void main() { s_frag_color = vec4(0, 1, 0, 1); })";
    auto build = [&](const char* f) {
        GLuint p = glCreateProgram();
        const char* srcs[2] = {vs, f};
        GLenum types[2] = {GL_VERTEX_SHADER, GL_FRAGMENT_SHADER};
        for (int i = 0; i < 2; i++) {
            GLuint s = glCreateShader(types[i]);
            glShaderSource(s, 1, &srcs[i], nullptr);
            glCompileShader(s);
            glAttachShader(p, s);
            glDeleteShader(s);
        }
        glBindFragDataLocation(p, 0, "s_frag_color");
        glBindFragDataLocation(p, 0, "s_frag_data_0");
        glBindFragDataLocation(p, 1, "s_frag_data_1");
        glLinkProgram(p);
        return p;
    };
    GLuint p = build(fs);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK_EQ(ok, 1);
    CHECK_EQ(glGetFragDataLocation(p, "s_frag_color"), 0);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(p);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    CHECK_PIXEL(32, 32, 0, 255, 0, 255);
    // two written outputs at one location still fail
    GLuint q = build(R"(#version 150
out vec4 s_frag_color; out vec4 s_frag_data_0; out vec4 s_frag_data_1;
void main() { s_frag_color = vec4(1); s_frag_data_0 = vec4(1); })");
    glGetProgramiv(q, GL_LINK_STATUS, &ok);
    CHECK_EQ(ok, 0);
    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteProgram(q);
    glDeleteVertexArrays(1, &vao);
    CHECK_GL();
}

// SRC1 blend factors with a shader that has no index-1 output: undefined in GL but must still draw
// (Metal rejects the pipeline); the second source reads as zero.
TEST(blend_src1_without_output) {
    GLuint p = compileProgram(R"(#version 330 core
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0, 0, 1); })",
                              R"(#version 330 core
out vec4 o; void main() { o = vec4(0, 1, 0, 1); })");
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(p);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_SRC1_COLOR);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisable(GL_BLEND);
    CHECK_PIXEL(32, 32, 0, 255, 0, 255);
    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    CHECK_GL();
}

// A declared output the shader never writes is inactive: its attachment keeps its contents
// (Unigine's lighting passes declare the G-buffer outputs but write only color 0).
TEST(unwritten_output_keeps_attachment) {
    GLuint tex[2], fbo, vao;
    glGenTextures(2, tex);
    for (GLuint t : tex) {
        glBindTexture(GL_TEXTURE_2D, t);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    }
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, tex[1], 0);
    GLenum bufs[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers(2, bufs);
    const GLfloat blue[4] = {0, 0, 1, 1};
    glClearBufferfv(GL_COLOR, 0, blue);
    glClearBufferfv(GL_COLOR, 1, blue);
    GLuint p = compileProgram(R"(#version 330 core
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0, 0, 1); })",
                              R"(#version 330 core
layout(location = 0) out vec4 color; layout(location = 1) out vec4 gbuffer;
void main() { color = vec4(0, 1, 0, 1); })");
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glViewport(0, 0, 16, 16);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    uint8_t px[4] = {};
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_EQ(px[1], 255);
    glReadBuffer(GL_COLOR_ATTACHMENT1);
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_EQ(px[1], 0);
    CHECK_EQ(px[2], 255);
    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 64, 64);
    glDeleteProgram(p);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);
    glDeleteVertexArrays(1, &vao);
    CHECK_GL();
}
// SRC1 blend factors with outputs bound to locations 0 and 1 and no index-1 output: location 1 is the second
// source, as in Direct3D (Unigine Heaven's scattering pass: ONE, SRC1_COLOR with the transmittance in output 1).
TEST(blend_src1_from_location1) {
    GLuint tex[2], fb, vao;
    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 16, 16, 0, GL_RGBA, GL_HALF_FLOAT, nullptr);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, tex[1], 0);
    glDrawBuffer(GL_COLOR_ATTACHMENT0);
    glViewport(0, 0, 16, 16);
    glClearColor(1, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    GLuint p = glCreateProgram();
    const char* srcs[2] = {R"(#version 150
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0, 0, 1); })",
                           R"(#version 150
out vec4 s_frag_data_0; out vec4 s_frag_data_1;
void main() { s_frag_data_0 = vec4(0, 0.5, 0, 1); s_frag_data_1 = vec4(0.25, 0.25, 0.25, 1); })"};
    GLenum types[2] = {GL_VERTEX_SHADER, GL_FRAGMENT_SHADER};
    for (int i = 0; i < 2; i++) {
        GLuint s = glCreateShader(types[i]);
        glShaderSource(s, 1, &srcs[i], nullptr);
        glCompileShader(s);
        glAttachShader(p, s);
        glDeleteShader(s);
    }
    glBindFragDataLocation(p, 0, "s_frag_data_0");
    glBindFragDataLocation(p, 1, "s_frag_data_1");
    glLinkProgram(p);
    glUseProgram(p);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_SRC1_COLOR);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisable(GL_BLEND);
    float px[4] = {};
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_FLOAT, px);
    CHECK(fabsf(px[0] - 0.25f) < 0.01f && fabsf(px[1] - 0.5f) < 0.01f && fabsf(px[2] - 0.25f) < 0.01f);
    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 64, 64);
    glDeleteProgram(p);
    glDeleteFramebuffers(1, &fb);
    glDeleteTextures(2, tex);
    glDeleteVertexArrays(1, &vao);
    CHECK_GL();
}

// x + width beyond INT_MAX: the scissor box reaches past the framebuffer instead of clipping everything.
TEST(scissor_box_overflow) {
    GLuint p = compileProgram(kVS, kFS);
    Vtx v[3] = {{-1, -1, 1, 0, 0, 1}, {3, -1, 1, 0, 0, 1}, {-1, 3, 1, 0, 0, 1}};
    GLuint vbo, vao = makeVao(v, 3, &vbo);
    glDisable(GL_SCISSOR_TEST);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(10, 10, 0x7fffffff, 0x7fffffff);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(30, 30, 255, 0, 0, 255);
    CHECK_PIXEL(5, 30, 0, 0, 0, 255);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK_PIXEL(30, 30, 0, 255, 0, 255);
    CHECK_PIXEL(5, 30, 0, 0, 0, 255);
    glDisable(GL_SCISSOR_TEST);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

// GL 4.6 §17.3.3: the stencil reference value is clamped to [0, 2^s - 1], not masked.
TEST(stencil_reference_clamped) {
    GLuint p = compileProgram(kVS, kFS);
    Vtx v[3] = {{-1, -1, 1, 0, 0, 1}, {3, -1, 1, 0, 0, 1}, {-1, 3, 1, 0, 0, 1}};
    GLuint vbo, vao = makeVao(v, 3, &vbo);
    glUseProgram(p);
    glEnable(GL_STENCIL_TEST);
    glClearColor(0, 0, 0, 1);
    glClearStencil(255);
    glClear(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glStencilFunc(GL_EQUAL, 300, ~0u);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(30, 30, 255, 0, 0, 255);
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glStencilFunc(GL_EQUAL, -1, ~0u);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(30, 30, 255, 0, 0, 255);
    glDisable(GL_STENCIL_TEST);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

// The last vertex of a client-side array may end right at the end of the application's memory.
TEST(client_array_end_of_memory) {
    if (getenv("MGLTEST_CORE")) return;  // client arrays: compatibility profile
    size_t page = (size_t)getpagesize();
    uint8_t* mem = (uint8_t*)mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    mprotect(mem + page, page, PROT_NONE);
    GLuint p = compileProgram("#version 330\nlayout(location=0) in vec2 p; void main() { gl_Position = vec4(p, 0, 1); }",
                              "#version 330\nout vec4 c; void main() { c = vec4(0, 1, 0, 1); }");
    glUseProgram(p);
    glEnableVertexAttribArray(0);
    const float pos[3][2] = {{-1, -1}, {3, -1}, {-1, 3}};
    for (int stride : {32, 30}) {  // 30: repacked (Metal needs aligned strides)
        uint8_t* base = mem + page - (2 * stride + 8);
        for (int i = 0; i < 3; i++) memcpy(base + i * stride, pos[i], 8);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, base);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        CHECK_PIXEL(30, 30, 0, 255, 0, 255);
    }
    glDisableVertexAttribArray(0);
    glDeleteProgram(p);
    munmap(mem, 2 * page);
    CHECK_GL();
}

// GL_DOUBLE and GL_FIXED arrays of float attributes (glVertexAttribPointer, not the L variant).
TEST(vertex_formats_double_fixed) {
    GLuint p = compileProgram(kVS, kFS);
    glUseProgram(p);
    GLuint vao, vbo[2];
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, vbo);
    const double pos[6] = {-1, -1, 3, -1, -1, 3};
    const GLfixed col[12] = {0x8000, 0x10000, 0, 0x10000, 0x8000, 0x10000, 0, 0x10000, 0x8000, 0x10000, 0, 0x10000};
    glBindBuffer(GL_ARRAY_BUFFER, vbo[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof pos, pos, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_DOUBLE, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof col, col, GL_STATIC_DRAW);
    glVertexAttribPointer(1, 4, GL_FIXED, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(30, 30, 128, 255, 0, 255);
    glDeleteBuffers(2, vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

// GL_BGRA with the packed 2_10_10_10 types swaps red and blue as well.
TEST(vertex_format_packed_bgra) {
    GLuint p = compileProgram(kVS, kFS);
    glUseProgram(p);
    GLuint vao, vbo[2];
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, vbo);
    const float pos[6] = {-1, -1, 3, -1, -1, 3};
    const uint32_t v = 3u << 30 | 1023u;  // x = 1, w = 1: blue
    const uint32_t col[3] = {v, v, v};
    glBindBuffer(GL_ARRAY_BUFFER, vbo[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof pos, pos, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof col, col, GL_STATIC_DRAW);
    glVertexAttribPointer(1, GL_BGRA, GL_UNSIGNED_INT_2_10_10_10_REV, GL_TRUE, 0, nullptr);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(30, 30, 0, 0, 255, 255);
    glDeleteBuffers(2, vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

// A region multi-draw has empty sections, base vertices, and offsets into a shared quad index buffer.
// The flat value must come from the *last* vertex of each triangle, with the original draw ordinal.
TEST(multidraw_indexed_sections) {
    GLuint p = compileProgram(R"(#version 460
        layout(location=0) in vec2 pos;
        flat out ivec3 v;
        void main() {
            gl_Position = vec4(pos, 0, 1);
            v = ivec3(gl_DrawID, gl_BaseVertex, gl_VertexID);
        })", R"(#version 460
        flat in ivec3 v;
        out vec4 c;
        void main() {
            c = v == ivec3(1,0,2) ? vec4(1,0,0,1) :
                v == ivec3(3,3,4) ? vec4(0,1,0,1) : vec4(0,0,1,1);
        })");
    glUseProgram(p);
    const float xy[] = {-1,-1, 0,-1, -1,1,  0,-1, 1,-1, 0,1};
    const uint32_t idx[] = {0, 1, 2,  2, 0, 1};
    GLuint vao, b[2];
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof xy, xy, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    const GLsizei counts[] = {0, 3, 0, 3};
    const GLint bases[] = {0, 0, 0, 3};
    const void* offsets[] = {nullptr, nullptr, nullptr, (void*)(3 * sizeof(uint32_t))};
    glClear(GL_COLOR_BUFFER_BIT);
    glMultiDrawElementsBaseVertex(GL_TRIANGLES, counts, GL_UNSIGNED_INT, offsets, 4, bases);
    CHECK_PIXEL(5, 5, 255, 0, 0, 255);
    CHECK_PIXEL(37, 5, 0, 255, 0, 255);
    glDeleteBuffers(2, b);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

// RenderPearl leaves the shared quad index buffer mapped. Draws in one batch may
// share a prefix or use disconnected ranges. The next call can see different bytes
// without any GL buffer update, flush or unmap in between.
TEST(multidraw_persistent_flat_indices) {
    GLuint p = compileProgram(R"(#version 460
        flat out int id;
        void main() {
            id = gl_VertexID;
            float x = -1.0 + 0.5 * (gl_DrawID - 1);
            gl_Position = vec4(x + (id % 3 == 1 ? 0.5 : 0.0), id % 3 == 2 ? 1 : -1, 0, 1);
        })", R"(#version 460
        flat in int id;
        out vec4 c;
        void main() { c = id % 3 == 2 ? vec4(1,0,0,1) : vec4(0,1,0,1); })");
    glUseProgram(p);
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    auto check = [&](auto element, GLenum type) {
        using T = decltype(element);
        GLuint b;
        glGenBuffers(1, &b);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b);
        constexpr GLbitfield flags = GL_MAP_PERSISTENT_BIT | GL_MAP_WRITE_BIT | GL_MAP_COHERENT_BIT;
        const T first[] = {0,1,2, 5,3,4, 0,0,0, 0,0,0, 8,6,7};
        const T next[]  = {2,0,1, 3,4,5, 0,0,0, 0,0,0, 6,7,8};
        glBufferStorage(GL_ELEMENT_ARRAY_BUFFER, sizeof first, nullptr, flags);
        void* data = glMapBufferRange(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof first, flags);
        CHECK(data != nullptr);
        const GLsizei counts[] = {0, 3, 6, 3, 3};
        const GLint bases[] = {0, 3, 0, 3, 0};
        const void* offsets[] = {nullptr, nullptr, nullptr, (void*)(3 * sizeof(T)), (void*)(12 * sizeof(T))};
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(data, pass ? next : first, sizeof first);
            glClear(GL_COLOR_BUFFER_BIT);
            glMultiDrawElementsBaseVertex(GL_TRIANGLES, counts, type, offsets, 5, bases);
            for (int col = 0; col < 4; ++col) {
                bool red = (col == 0) != (pass != 0);
                CHECK_PIXEL(16 * col + 3, 5, red ? 255 : 0, red ? 0 : 255, 0, 255);
            }
        }
        glUnmapBuffer(GL_ELEMENT_ARRAY_BUFFER);
        glDeleteBuffers(1, &b);
    };
    check(uint16_t{}, GL_UNSIGNED_SHORT);
    check(uint32_t{}, GL_UNSIGNED_INT);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

// Cross a rotation page boundary at nonzero phase. The final partial page ends
// at the end of the buffer. Change just one primitive with the first draw pending.
TEST(flat_index_pages) {
    GLuint p = compileProgram(R"(#version 330
        flat out int id;
        void main() {
            id = gl_VertexID;
            gl_Position = vec4(id % 3 == 1 ? 3 : -1, id % 3 == 2 ? 3 : -1, 0, 1);
        })", R"(#version 330
        flat in int id;
        out vec4 c;
        void main() { c = id == 5 ? vec4(1,0,0,1) : id == 4 ? vec4(0,1,0,1) : vec4(0,0,1,1); })");
    glUseProgram(p);
    GLuint vao, b;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &b);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b);
    const size_t first = 1 + 1023 * 3;
    const uint16_t idx[] = {0, 1, 2, 3, 4, 5}, replacement[] = {5, 3, 4};
    const size_t off = first * sizeof(uint16_t);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, off + sizeof idx, nullptr, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, off, sizeof idx, idx);
    glViewport(0, 0, 32, 64);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (void*)off);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, off + 6, sizeof replacement, replacement);
    glViewport(32, 0, 32, 64);
    glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, (void*)(off + 6));
    CHECK_PIXEL(5, 5, 255, 0, 0, 255);
    CHECK_PIXEL(37, 5, 0, 255, 0, 255);
    glDeleteBuffers(1, &b);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

// Flat shading reorders indices (GL's provoking vertex is the last one) and caches the result: draws that differ
// only in base vertex, in the kind of primitive restart or in the buffer object must not share an entry.
TEST(flat_shading_index_cache_key) {
    GLuint p = compileProgram("#version 330\nlayout(location=0) in vec2 p; layout(location=1) in vec3 c; flat out vec3 v;"
                              "void main() { v = c; gl_Position = vec4(p, 0, 1); }",
                              "#version 330\nflat in vec3 v; out vec4 c; void main() { c = vec4(v, 1); }");
    glUseProgram(p);
    struct __attribute__((packed)) V { float x, y; uint8_t c[4]; };
    std::vector<V> v(70000, V{0, 0, {0, 0, 0, 0}});
    const float pos[3][2] = {{-1, -1}, {3, -1}, {-1, 3}};
    for (int i = 0; i < 3; i++) {
        v[i] = {pos[i][0], pos[i][1], {255, 0, 0, 0}};
        v[3000 + i] = {pos[i][0], pos[i][1], {0, 255, 0, 0}};
    }
    GLuint vao, bo[2];
    glGenVertexArrays(1, &vao);
    glGenBuffers(2, bo);
    glClearColor(0, 0, 0, 1);
    const uint16_t idx[3] = {0, 1, 2}, idx2[3] = {3000, 3001, 3002};
    if (!getenv("MGLTEST_CORE")) {
        // client arrays: the driver copies just the vertices in the drawn range
        glBindVertexArray(0);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, bo[1]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(V), v.data());
        glVertexAttribPointer(1, 3, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(V), v.data()->c);
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, nullptr);
        CHECK_PIXEL(30, 30, 255, 0, 0, 255);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawElementsBaseVertex(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, nullptr, 3000);
        CHECK_PIXEL(30, 30, 0, 255, 0, 255);
        glDisableVertexAttribArray(0);
        glDisableVertexAttribArray(1);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    }
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, bo[0]);
    glBufferData(GL_ARRAY_BUFFER, v.size() * sizeof(V), v.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(V), nullptr);
    glVertexAttribPointer(1, 3, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(V), (void*)8);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    // An index buffer deleted and another one created, likely at the same address.
    for (int i = 0; i < 20; i++) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
        glDeleteBuffers(1, &bo[1]);
        glGenBuffers(1, &bo[1]);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, bo[1]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, i & 1 ? idx2 : idx, GL_STATIC_DRAW);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawElements(GL_TRIANGLE_STRIP, 3, GL_UNSIGNED_SHORT, nullptr);
        CHECK_PIXEL(30, 30, i & 1 ? 0 : 255, i & 1 ? 255 : 0, 0, 255);
    }
    // Restart index 3 set by the application, then the fixed one with 3 still set.
    const uint16_t idx3[4] = {3, 0, 1, 2};
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx3, idx3, GL_STATIC_DRAW);
    glPrimitiveRestartIndex(3);
    glEnable(GL_PRIMITIVE_RESTART);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElements(GL_TRIANGLES, 4, GL_UNSIGNED_SHORT, nullptr);
    CHECK_PIXEL(30, 30, 255, 0, 0, 255);
    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElements(GL_TRIANGLES, 4, GL_UNSIGNED_SHORT, nullptr);  // 3, 0, 1 and an incomplete one
    CHECK_PIXEL(60, 60, 0, 0, 0, 255);
    glDisable(GL_PRIMITIVE_RESTART);
    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glDeleteBuffers(2, bo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

// A program pipeline with its fragment stage in another program honors the sample mask and sample shading too.
TEST(pipeline_fragment_program_sample_state) {
    const char* vs = "#version 430\nout gl_PerVertex { vec4 gl_Position; };"
                     "void main() { gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1); }";
    const char* fs = "#version 430\nlayout(location=0) out vec4 c; layout(binding=0) uniform atomic_uint n;"
                     "void main() { atomicCounterIncrement(n); c = vec4(1); }";
    GLuint sv = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &vs), sf = glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &fs);
    GLuint pp, vao, tex, fbo, cnt;
    glGenProgramPipelines(1, &pp);
    glUseProgramStages(pp, GL_VERTEX_SHADER_BIT, sv);
    glUseProgramStages(pp, GL_FRAGMENT_SHADER_BIT, sf);
    glUseProgram(0);
    glBindProgramPipeline(pp);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex);
    glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 8, 8, GL_TRUE);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, tex, 0);
    glGenBuffers(1, &cnt);
    GLuint zero = 0;
    glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER, 0, cnt);
    glBufferData(GL_ATOMIC_COUNTER_BUFFER, 4, &zero, GL_DYNAMIC_DRAW);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SAMPLE_MASK);
    glSampleMaski(0, 0x3);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_SAMPLE_MASK);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    CHECK_PIXEL(4, 4, 128, 128, 128, 128);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glBufferData(GL_ATOMIC_COUNTER_BUFFER, 4, &zero, GL_DYNAMIC_DRAW);
    glEnable(GL_SAMPLE_SHADING);
    glMinSampleShading(1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_SAMPLE_SHADING);
    GLuint n = 0;
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_ATOMIC_COUNTER_BUFFER, 0, 4, &n);
    CHECK_EQ(n, 8u * 8 * 4);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pp);
    glDeleteProgram(sv);
    glDeleteProgram(sf);
    glDeleteBuffers(1, &cnt);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    CHECK_GL();
}

// Errors of the multi-draw commands are found before anything is drawn.
TEST(multi_draw_errors_draw_nothing) {
    GLuint p = compileProgram(kVS, kFS);
    Vtx v[3] = {{-1, -1, 1, 0, 0, 1}, {3, -1, 1, 0, 0, 1}, {-1, 3, 1, 0, 0, 1}};
    GLuint vbo, vao = makeVao(v, 3, &vbo);
    glUseProgram(p);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    const GLint first[2] = {0, 0};
    const GLsizei count[2] = {3, -1};
    glMultiDrawArrays(GL_TRIANGLES, first, count, 2);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    const uint16_t idx[3] = {0, 1, 2};
    GLuint bo[2];
    glGenBuffers(2, bo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, bo[0]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    const void* off[2] = {};
    glMultiDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, off, 2);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    CHECK_PIXEL(30, 30, 0, 0, 0, 255);
    const GLuint cmd[8] = {3, 1, 0, 0, 3, 1, 0, 0};
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, bo[1]);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmd, cmd, GL_STATIC_DRAW);
    glMultiDrawArraysIndirect(GL_TRIANGLES, (void*)16, 2, -16);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    glBindBuffer(GL_PARAMETER_BUFFER, bo[1]);
    glMultiDrawArraysIndirectCount(GL_TRIANGLES, nullptr, 4, -1, 0);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    glMultiDrawArraysIndirectCount(GL_TRIANGLES, nullptr, -4, 1, 0);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    glDeleteBuffers(2, bo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}
