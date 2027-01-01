// Optional extensions: ARB_shader_viewport_layer_array, ...
#include <cmath>
#include "harness.h"

namespace {
bool hasExtension(const char* name) {
    GLint n = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &n);
    for (GLint i = 0; i < n; i++)
        if (!strcmp((const char*)glGetStringi(GL_EXTENSIONS, i), name)) return true;
    return false;
}

void drawQuad(GLuint prog) {
    static const float pos[] = {-1, -1, 1, -1, -1, 1, 1, 1};
    GLuint vao, vbo;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof pos, pos, GL_STATIC_DRAW);
    GLint loc = glGetAttribLocation(prog, "pos");
    glVertexAttribPointer(loc, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray(loc);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
}
}  // namespace

// gl_ViewportIndex written by the vertex shader selects the viewport.
TEST(viewport_index_from_vertex_shader) {
    if (!hasExtension("GL_ARB_shader_viewport_layer_array")) return;
    const char* vs = "#version 450 core\n#extension GL_ARB_shader_viewport_layer_array : require\n"
                     "in vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); gl_ViewportIndex = 2; }";
    const char* fs = "#version 450 core\nout vec4 c;\nvoid main() { c = vec4(1, 0, 0, 1); }";
    GLuint p = compileProgram(vs, fs);
    glUseProgram(p);
    glViewportIndexedf(0, 0, 0, 16, 16);
    glViewportIndexedf(1, 16, 0, 16, 16);
    glViewportIndexedf(2, 32, 0, 16, 16);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    drawQuad(p);
    CHECK_PIXEL(8, 8, 0, 0, 0, 255);
    CHECK_PIXEL(40, 8, 255, 0, 0, 255);
    CHECK_GL();
}

// gl_Layer written by the vertex shader selects the layer of a layered framebuffer.
TEST(layer_from_vertex_shader) {
    if (!hasExtension("GL_ARB_shader_viewport_layer_array")) return;
    const char* vs = "#version 450 core\n#extension GL_ARB_shader_viewport_layer_array : require\n"
                     "in vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); gl_Layer = 2; }";
    const char* fs = "#version 450 core\nout vec4 c;\nvoid main() { c = vec4(0, 1, 0, 1); }";
    GLuint p = compileProgram(vs, fs);
    GLuint tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 16, 16, 4);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex, 0);
    glViewport(0, 0, 16, 16);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);
    drawQuad(p);
    for (int l = 0; l < 4; l++) {
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex, 0, l);
        CHECK_PIXEL(8, 8, 0, l == 2 ? 255 : 0, 0, 255);
    }
    CHECK_GL();
}

// Mirror of KHR-GL46.shader_viewport_layer_array.ShaderLayerFramebufferNonLayeredTestCase:
// gl_Layer from VS and from VS+tess into a non-layered 2D attachment.
TEST(layer_written_nonlayered_fbo) {
    if (!hasExtension("GL_ARB_shader_viewport_layer_array")) return;
    const char* vs = "#version 450 core\n#extension GL_ARB_shader_viewport_layer_array: require\n"
                     "in highp vec2 inPosition;\nin int inLayer;\nin highp vec4 inColor;\nout int vsLayer;\n"
                     "out highp vec3 vsPosition;\nout highp vec4 vsColor;\nvoid main()\n{\n"
                     "    gl_Position = vec4(inPosition, 0.0, 1.0);\n    gl_Layer = (inLayer + 0) % 1;\n"
                     "    vsLayer = inLayer;\n    vsPosition = vec3(inPosition, 0.0);\n    vsColor = inColor;\n}\n";
    const char* tcs = "#version 450 core\nlayout(vertices = 3) out;\nin highp vec3 vsPosition[];\nin highp vec4 vsColor[];\n"
                      "in int vsLayer[];\nout highp vec3 tcsPosition[];\nout highp vec4 tcsColor[];\nout int tcsLayer[];\n"
                      "void main()\n{\n    tcsPosition[gl_InvocationID] = vsPosition[gl_InvocationID];\n"
                      "    tcsColor[gl_InvocationID] = vsColor[gl_InvocationID];\n    tcsLayer[gl_InvocationID] = vsLayer[gl_InvocationID];\n"
                      "    gl_TessLevelInner[0] = 3;\n    gl_TessLevelOuter[0] = 3;\n    gl_TessLevelOuter[1] = 3;\n    gl_TessLevelOuter[2] = 3;\n}\n";
    const char* tes = "#version 450 core\n#extension GL_ARB_shader_viewport_layer_array: require\n"
                      "layout(triangles, equal_spacing, cw) in;\nin highp vec3 tcsPosition[];\nin highp vec4 tcsColor[];\n"
                      "in int tcsLayer[];\nout highp vec4 tesColor;\nout highp int tesLayer;\nvoid main()\n{\n"
                      "    vec3 p0 = gl_TessCoord.x * tcsPosition[0];\n    vec3 p1 = gl_TessCoord.y * tcsPosition[1];\n"
                      "    vec3 p2 = gl_TessCoord.z * tcsPosition[2];\n    tesColor = tcsColor[0];\n    tesLayer = tcsLayer[0];\n"
                      "    gl_Layer = (tcsLayer[0] + 1) % 1;\n    gl_Position = vec4(normalize(p0 + p1 + p2), 1.0);\n}\n";
    const char* fsv = "#version 450 core\nin highp vec4 vsColor;\nout vec4 finalOutColor;\nvoid main() { finalOutColor = vsColor; }\n";
    const char* fst = "#version 450 core\nin highp vec4 tesColor;\nout vec4 finalOutColor;\nvoid main() { finalOutColor = tesColor; }\n";
    GLuint tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 64, 0, GL_RGBA, GL_FLOAT, nullptr);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glViewport(0, 0, 64, 64);
    for (int tess = 0; tess < 2; tess++) {
        const char* srcs[4] = {vs, tess ? tcs : nullptr, tess ? tes : nullptr, tess ? fst : fsv};
        GLenum types[4] = {GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER, GL_FRAGMENT_SHADER};
        GLuint p = glCreateProgram();
        for (int i = 0; i < 4; i++) {
            if (!srcs[i]) continue;
            GLuint s = glCreateShader(types[i]);
            glShaderSource(s, 1, &srcs[i], nullptr);
            glCompileShader(s);
            glAttachShader(p, s);
        }
        glLinkProgram(p);
        GLint ok = 0;
        glGetProgramiv(p, GL_LINK_STATUS, &ok);
        CHECK(ok);
        glUseProgram(p);
        static const float pos[] = {-1, -1, -1, 1, 1, -1, 1, 1};
        static const int layer[] = {0, 0, 0, 0};
        static const float col[] = {1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1};
        static const uint16_t idx[] = {0, 1, 2, 2, 1, 3};
        GLuint vao, vb[4];
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glGenBuffers(4, vb);
        glBindBuffer(GL_ARRAY_BUFFER, vb[0]);
        glBufferData(GL_ARRAY_BUFFER, sizeof pos, pos, GL_STATIC_DRAW);
        GLint l = glGetAttribLocation(p, "inPosition");
        glVertexAttribPointer(l, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray(l);
        glBindBuffer(GL_ARRAY_BUFFER, vb[1]);
        glBufferData(GL_ARRAY_BUFFER, sizeof layer, layer, GL_STATIC_DRAW);
        l = glGetAttribLocation(p, "inLayer");
        glVertexAttribIPointer(l, 1, GL_INT, 0, nullptr);
        glEnableVertexAttribArray(l);
        glBindBuffer(GL_ARRAY_BUFFER, vb[2]);
        glBufferData(GL_ARRAY_BUFFER, sizeof col, col, GL_STATIC_DRAW);
        l = glGetAttribLocation(p, "inColor");
        glVertexAttribPointer(l, 4, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray(l);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, vb[3]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        if (tess) glPatchParameteri(GL_PATCH_VERTICES, 3);
        glDrawElements(tess ? GL_PATCHES : GL_TRIANGLE_STRIP, 6, GL_UNSIGNED_SHORT, nullptr);
        CHECK_PIXEL(32, 32, 255, 0, 0, 255);
        CHECK_GL();
    }
}

// ARB_texture_filter_minmax: a 2x2 R8 texture {0, 255, 255, 255} sampled at its center with
// GL_LINEAR gives the average, the minimum or the maximum of the four texels.
TEST(texture_filter_minmax) {
    if (!hasExtension("GL_ARB_texture_filter_minmax")) return;
    const char* vs = "#version 330 core\nin vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); }";
    const char* fs = "#version 330 core\nuniform sampler2D s;\nout vec4 c;\nvoid main() { c = texture(s, vec2(0.5)); }";
    GLuint p = compileProgram(vs, fs);
    glUseProgram(p);
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    static const uint8_t texels[] = {0, 255, 255, 255};
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, 2, 2, 0, GL_RED, GL_UNSIGNED_BYTE, texels);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    const GLenum modes[] = {GL_WEIGHTED_AVERAGE_ARB, GL_MIN, GL_MAX};
    const int expect[] = {191, 0, 255};
    for (int m = 0; m < 3; m++) {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_REDUCTION_MODE_ARB, modes[m]);
        GLint q = 0;
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_REDUCTION_MODE_ARB, &q);
        CHECK_EQ(q, (GLint)modes[m]);
        drawQuad(p);
        uint8_t px[4];
        readPixel(8, 8, px);
        if (abs(px[0] - expect[m]) > 2) {
            testFail(__FILE__, __LINE__, "reduction 0x" + std::to_string(modes[m]) + ": got " + std::to_string(px[0]) +
                                             " expected " + std::to_string(expect[m]));
        }
    }
    CHECK_GL();
}

// KHR_blend_equation_advanced: GL_MULTIPLY_KHR and GL_SCREEN_KHR into a single-sample and a 4x
// multisample framebuffer (the shader reads the destination per sample), then resolved.
TEST(blend_equation_advanced_msaa) {
    if (!hasExtension("GL_KHR_blend_equation_advanced")) return;
    const char* vs = "#version 430 core\nin vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); }";
    const char* fs = "#version 430 core\n#extension GL_KHR_blend_equation_advanced : require\n"
                     "layout(blend_support_multiply, blend_support_screen) out;\nlayout(location = 0) out vec4 c;\n"
                     "uniform vec4 col;\nvoid main() { c = col; }";
    GLuint p = compileProgram(vs, fs);
    glUseProgram(p);
    GLuint rbs[2], fbos[2];
    glGenRenderbuffers(2, rbs);
    glGenFramebuffers(2, fbos);
    for (int i = 0; i < 2; i++) {
        glBindRenderbuffer(GL_RENDERBUFFER, rbs[i]);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, i ? 4 : 0, GL_RGBA8, 16, 16);
        glBindFramebuffer(GL_FRAMEBUFFER, fbos[i]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbs[i]);
    }
    for (int ms = 1; ms >= 0; ms--) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbos[ms]);
        glViewport(0, 0, 16, 16);
        glDisable(GL_BLEND);
        glClearColor(0.5f, 1.0f, 0.25f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_BLEND);
        glBlendEquation(GL_MULTIPLY_KHR);
        glUniform4f(glGetUniformLocation(p, "col"), 0.5f, 0.5f, 1.0f, 1.0f);
        drawQuad(p);  // (0.25, 0.5, 0.25)
        glBlendEquation(GL_SCREEN_KHR);
        glUniform4f(glGetUniformLocation(p, "col"), 0.5f, 0.0f, 0.0f, 1.0f);
        drawQuad(p);  // (0.625, 0.5, 0.25)
        glDisable(GL_BLEND);
        if (ms) {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fbos[1]);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[0]);
            glBlitFramebuffer(0, 0, 16, 16, 0, 0, 16, 16, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, fbos[0]);
        CHECK_PIXEL(8, 8, 159, 128, 64, 255);
    }
    // An advanced equation needs a matching blend_support qualifier.
    glEnable(GL_BLEND);
    glBlendEquation(GL_DARKEN_KHR);
    drawQuad(p);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_OPERATION);
    glBlendEquation(GL_FUNC_ADD);
    glDisable(GL_BLEND);
    CHECK_GL();
}

// GL_RGB9_E5 is color-renderable (and blendable): HDR values survive a draw with additive blending.
TEST(rgb9e5_renderbuffer) {
    const char* vs = "#version 330 core\nin vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); }";
    const char* fs = "#version 330 core\nout vec4 c;\nvoid main() { c = vec4(0.25, 0.5, 2.0, 1.0); }";
    GLuint p = compileProgram(vs, fs);
    GLuint rb, fbo;
    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGB9_E5, 16, 16);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    CHECK_EQ(glCheckFramebufferStatus(GL_FRAMEBUFFER), (GLenum)GL_FRAMEBUFFER_COMPLETE);
    glViewport(0, 0, 16, 16);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glUseProgram(p);
    drawQuad(p);
    glDisable(GL_BLEND);
    float px[3] = {};
    glReadPixels(8, 8, 1, 1, GL_RGB, GL_FLOAT, px);
    CHECK(fabsf(px[0] - 1.25f) < 0.01f && fabsf(px[1] - 1.5f) < 0.01f && fabsf(px[2] - 3.0f) < 0.02f);
    CHECK_GL();
}

// GL_APPLE_vertex_array_object: binding a name that wasn't generated creates the object.
TEST(apple_vertex_array_object) {
    CHECK(hasExtension("GL_APPLE_vertex_array_object"));
    auto bind = (void (*)(GLuint))eglGetProcAddress("glBindVertexArrayAPPLE");
    auto isVao = (GLboolean(*)(GLuint))eglGetProcAddress("glIsVertexArrayAPPLE");
    CHECK(bind && isVao);
    if (!bind || !isVao) return;
    bind(4242);
    CHECK_GL();
    CHECK(isVao(4242));
    GLint b = 0;
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &b);
    CHECK_EQ(b, 4242);
    glEnableVertexAttribArray(3);
    bind(0);
    GLint en = 1;
    glGetVertexAttribiv(3, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &en);
    CHECK_EQ(en, 0);  // state stayed with VAO 4242
    bind(4242);
    glGetVertexAttribiv(3, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &en);
    CHECK_EQ(en, 1);
    bind(0);
    GLuint name = 4242;
    glDeleteVertexArrays(1, &name);
    CHECK(!isVao(4242));
    CHECK_GL();
}

// GL_APPLE_fence: fences and object tests complete once the GPU has run the commands before them.
TEST(apple_fence) {
    CHECK(hasExtension("GL_APPLE_fence"));
    auto gen = (void (*)(GLsizei, GLuint*))eglGetProcAddress("glGenFencesAPPLE");
    auto del = (void (*)(GLsizei, const GLuint*))eglGetProcAddress("glDeleteFencesAPPLE");
    auto set = (void (*)(GLuint))eglGetProcAddress("glSetFenceAPPLE");
    auto isFence = (GLboolean(*)(GLuint))eglGetProcAddress("glIsFenceAPPLE");
    auto test = (GLboolean(*)(GLuint))eglGetProcAddress("glTestFenceAPPLE");
    auto finish = (void (*)(GLuint))eglGetProcAddress("glFinishFenceAPPLE");
    auto testObject = (GLboolean(*)(GLenum, GLuint))eglGetProcAddress("glTestObjectAPPLE");
    auto finishObject = (void (*)(GLenum, GLint))eglGetProcAddress("glFinishObjectAPPLE");
    GLuint f = 0;
    gen(1, &f);
    CHECK(f != 0);
    CHECK(!isFence(f));  // not set yet
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    set(f);
    CHECK(isFence(f));
    finish(f);
    CHECK(test(f));
    CHECK(testObject(0x8A0B /* GL_FENCE_APPLE */, f));
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    uint32_t px[16] = {};
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    finishObject(GL_TEXTURE, (GLint)tex);
    CHECK(testObject(GL_TEXTURE, tex));
    CHECK_GL();
    testObject(GL_TEXTURE, 999999);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_OPERATION);
    del(1, &f);
    CHECK(!isFence(f));
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_APPLE_flush_buffer_range: with BUFFER_FLUSHING_UNMAP_APPLE off, glMapBuffer writes only the flushed ranges.
TEST(apple_flush_buffer_range) {
    CHECK(hasExtension("GL_APPLE_flush_buffer_range"));
    auto param = (void (*)(GLenum, GLenum, GLint))eglGetProcAddress("glBufferParameteriAPPLE");
    auto flush = (void (*)(GLenum, GLintptr, GLsizeiptr))eglGetProcAddress("glFlushMappedBufferRangeAPPLE");
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    uint8_t init[16] = {};
    glBufferData(GL_ARRAY_BUFFER, 16, init, GL_DYNAMIC_DRAW);
    param(GL_ARRAY_BUFFER, 0x8A13 /* GL_BUFFER_FLUSHING_UNMAP_APPLE */, GL_FALSE);
    param(GL_ARRAY_BUFFER, 0x8A12 /* GL_BUFFER_SERIALIZED_MODIFY_APPLE */, GL_FALSE);
    GLint v = 1;
    glGetBufferParameteriv(GL_ARRAY_BUFFER, 0x8A13, &v);
    CHECK_EQ(v, 0);
    auto* p = (uint8_t*)glMapBuffer(GL_ARRAY_BUFFER, GL_WRITE_ONLY);
    CHECK(p != nullptr);
    if (!p) return;
    for (int i = 0; i < 16; i++) p[i] = 0x40 + i;
    flush(GL_ARRAY_BUFFER, 4, 4);
    CHECK(glUnmapBuffer(GL_ARRAY_BUFFER));
    uint8_t out[16];
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, 16, out);
    CHECK_EQ(out[4], 0x44);
    CHECK_EQ(out[7], 0x47);
    CHECK_GL();
    // Defaults: the whole mapping is written at unmap.
    param(GL_ARRAY_BUFFER, 0x8A13, GL_TRUE);
    p = (uint8_t*)glMapBuffer(GL_ARRAY_BUFFER, GL_WRITE_ONLY);
    p[15] = 0x99;
    flush(GL_ARRAY_BUFFER, 0, 4);  // allowed, nothing to do
    glUnmapBuffer(GL_ARRAY_BUFFER);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, 16, out);
    CHECK_EQ(out[15], 0x99);
    glDeleteBuffers(1, &b);
    CHECK_GL();
}

// GL_APPLE_packed_pixels (the GL 1.2 packed pixel types): BGRA UNSIGNED_INT_8_8_8_8_REV in, 5_6_5 and 8_8_8_8 out.
TEST(apple_packed_pixels) {
    CHECK(hasExtension("GL_APPLE_packed_pixels"));
    GLuint tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    uint32_t px = 0x80FF0000;  // ARGB in a uint: alpha 0x80, red 0xFF
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, &px);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    uint16_t rgb565 = 0;
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, 1, 1, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, &rgb565);
    CHECK_EQ(rgb565, 0xF800);
    uint32_t rgba = 0;
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_INT_8_8_8_8, &rgba);
    CHECK_EQ(rgba, 0xFF000080u);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_APPLE_row_bytes: row strides in bytes for uploads and readbacks, overriding row length and alignment.
TEST(apple_row_bytes) {
    CHECK(hasExtension("GL_APPLE_row_bytes"));
    const GLenum UNPACK_ROW_BYTES = 0x8A16, PACK_ROW_BYTES = 0x8A15;
    // 2x2 RGBA8 with a 12-byte stride (4 bytes of padding per row)
    uint8_t src[24] = {1, 2, 3, 4, 5, 6, 7, 8, 0xEE, 0xEE, 0xEE, 0xEE, 9, 10, 11, 12, 13, 14, 15, 16, 0xEE, 0xEE, 0xEE, 0xEE};
    GLuint tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 7);  // ignored while ROW_BYTES is set
    glPixelStorei(UNPACK_ROW_BYTES, 12);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glPixelStorei(UNPACK_ROW_BYTES, 0);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    GLint v = -1;
    glGetIntegerv(UNPACK_ROW_BYTES, &v);
    CHECK_EQ(v, 0);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    uint8_t out[32];
    memset(out, 0xAA, sizeof out);
    glPixelStorei(PACK_ROW_BYTES, 16);
    glReadPixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, out);
    glPixelStorei(PACK_ROW_BYTES, 0);
    CHECK_EQ(out[0], 1);
    CHECK_EQ(out[7], 8);
    CHECK_EQ(out[8], 0xAA);  // padding untouched
    CHECK_EQ(out[16], 9);
    CHECK_EQ(out[23], 16);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_APPLE_flush_render: the entry points resolve and submit work.
TEST(apple_flush_render) {
    CHECK(hasExtension("GL_APPLE_flush_render"));
    auto flushRender = (void (*)())eglGetProcAddress("glFlushRenderAPPLE");
    auto finishRender = (void (*)())eglGetProcAddress("glFinishRenderAPPLE");
    auto swap = (void (*)())eglGetProcAddress("glSwapAPPLE");
    CHECK(flushRender && finishRender && swap);
    if (!flushRender || !finishRender || !swap) return;
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    flushRender();
    finishRender();
    swap();  // a pbuffer: just a flush
    CHECK_PIXEL(4, 4, 0, 255, 0, 255);
    CHECK_GL();
}

// GL_APPLE_object_purgeable: volatile objects keep their contents unless the system reclaims them; released
// ones come back undefined.
TEST(apple_object_purgeable) {
    CHECK(hasExtension("GL_APPLE_object_purgeable"));
    auto purgeable = (GLenum(*)(GLenum, GLuint, GLenum))eglGetProcAddress("glObjectPurgeableAPPLE");
    auto unpurgeable = (GLenum(*)(GLenum, GLuint, GLenum))eglGetProcAddress("glObjectUnpurgeableAPPLE");
    auto getParam = (void (*)(GLenum, GLuint, GLenum, GLint*))eglGetProcAddress("glGetObjectParameterivAPPLE");
    const GLenum BUFFER_OBJECT = 0x85B3, VOLATILE = 0x8A1A, RELEASED = 0x8A19, RETAINED = 0x8A1B, UNDEFINED = 0x8A1C,
                 PURGEABLE = 0x8A1D;
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    uint32_t data[256];
    for (int i = 0; i < 256; i++) data[i] = i;
    glBufferData(GL_ARRAY_BUFFER, sizeof data, data, GL_STATIC_DRAW);
    CHECK_EQ(purgeable(BUFFER_OBJECT, b, VOLATILE), VOLATILE);
    GLint p = 0;
    getParam(BUFFER_OBJECT, b, PURGEABLE, &p);
    CHECK_EQ(p, GL_TRUE);
    purgeable(BUFFER_OBJECT, b, VOLATILE);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_OPERATION);  // already purgeable
    GLenum r = unpurgeable(BUFFER_OBJECT, b, RETAINED);
    CHECK(r == RETAINED || r == UNDEFINED);
    if (r == RETAINED) {
        uint32_t out[4];
        glGetBufferSubData(GL_ARRAY_BUFFER, 4 * 100, sizeof out, out);
        CHECK_EQ(out[0], 100u);
    }
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
    CHECK_EQ(purgeable(GL_TEXTURE, tex, RELEASED), RELEASED);
    CHECK_EQ(unpurgeable(GL_TEXTURE, tex, UNDEFINED), UNDEFINED);
    getParam(GL_TEXTURE, tex, PURGEABLE, &p);
    CHECK_EQ(p, GL_FALSE);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &b);
    CHECK_GL();
}

// GL_APPLE_client_storage: the pixel store flag is accepted and uploads behave as usual.
TEST(apple_client_storage) {
    CHECK(hasExtension("GL_APPLE_client_storage"));
    const GLenum UNPACK_CLIENT_STORAGE = 0x85B2;
    glPixelStorei(UNPACK_CLIENT_STORAGE, GL_TRUE);
    GLboolean on = GL_FALSE;
    glGetBooleanv(UNPACK_CLIENT_STORAGE, &on);
    CHECK(on);
    uint32_t px[4] = {0xFF0000FF, 0xFF0000FF, 0xFF0000FF, 0xFF0000FF};
    GLuint tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    memset(px, 0, sizeof px);  // the app may not do this with client storage, but a copy doesn't mind
    glPixelStorei(UNPACK_CLIENT_STORAGE, GL_FALSE);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    CHECK_PIXEL(1, 1, 255, 0, 0, 255);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_APPLE_texture_range: the range and the storage hint are recorded per texture.
TEST(apple_texture_range) {
    CHECK(hasExtension("GL_APPLE_texture_range"));
    auto range = (void (*)(GLenum, GLsizei, const void*))eglGetProcAddress("glTextureRangeAPPLE");
    auto getPtr = (void (*)(GLenum, GLenum, void**))eglGetProcAddress("glGetTexParameterPointervAPPLE");
    const GLenum RANGE_LENGTH = 0x85B7, RANGE_POINTER = 0x85B8, STORAGE_HINT = 0x85BC, STORAGE_CACHED = 0x85BE;
    static uint8_t mem[4096];
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    range(GL_TEXTURE_2D, sizeof mem, mem);
    glTexParameteri(GL_TEXTURE_2D, STORAGE_HINT, STORAGE_CACHED);
    GLint v = 0;
    glGetTexParameteriv(GL_TEXTURE_2D, RANGE_LENGTH, &v);
    CHECK_EQ(v, (GLint)sizeof mem);
    glGetTexParameteriv(GL_TEXTURE_2D, STORAGE_HINT, &v);
    CHECK_EQ(v, (GLint)STORAGE_CACHED);
    void* p = nullptr;
    getPtr(GL_TEXTURE_2D, RANGE_POINTER, &p);
    CHECK(p == mem);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, mem);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_APPLE_transform_hint: a glHint target, DONT_CARE by default.
TEST(apple_transform_hint) {
    CHECK(hasExtension("GL_APPLE_transform_hint"));
    const GLenum TRANSFORM_HINT = 0x85B1;
    GLint v = 0;
    glGetIntegerv(TRANSFORM_HINT, &v);
    CHECK_EQ(v, GL_DONT_CARE);
    glHint(TRANSFORM_HINT, GL_FASTEST);
    glGetIntegerv(TRANSFORM_HINT, &v);
    CHECK_EQ(v, GL_FASTEST);
    CHECK_GL();
}

// GL_APPLE_aux_depth_stencil: queryable (no aux buffers, so FALSE).
TEST(apple_aux_depth_stencil) {
    CHECK(hasExtension("GL_APPLE_aux_depth_stencil"));
    GLboolean b = GL_TRUE;
    glGetBooleanv(0x8A14 /* GL_AUX_DEPTH_STENCIL_APPLE */, &b);
    CHECK(!b);
    CHECK_GL();
}

// GL_APPLE_pixel_buffer: the minimum pbuffer viewport query.
TEST(apple_pixel_buffer) {
    CHECK(hasExtension("GL_APPLE_pixel_buffer"));
    GLint d[2] = {0, 0};
    glGetIntegerv(0x8A10 /* GL_MIN_PBUFFER_VIEWPORT_DIMS_APPLE */, d);
    CHECK(d[0] == 1 && d[1] == 1);
    CHECK_GL();
}

// GL_APPLE_rgb_422: 4:2:2 data, sampled unconverted (Cr, Y', Cb as R, G, B) with the chroma shared by a pair.
TEST(apple_rgb_422) {
    CHECK(hasExtension("GL_APPLE_rgb_422"));
    const GLenum RGB_422 = 0x8A1F, RGB_RAW_422 = 0x8A51, SHORT_8_8 = 0x85BA, SHORT_8_8_REV = 0x85BB;
    uint8_t twovuy[8] = {0x40, 0x80, 0xC0, 0x20, 0x10, 0xFF, 0xF0, 0x00};  // Cb Y0 Cr Y1, two pairs
    GLuint tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, RGB_RAW_422, 4, 1, 0, RGB_422, SHORT_8_8, twovuy);
    CHECK_GL();
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    CHECK_PIXEL(0, 0, 0xC0, 0x80, 0x40, 255);
    CHECK_PIXEL(1, 0, 0xC0, 0x20, 0x40, 255);
    CHECK_PIXEL(3, 0, 0xF0, 0x00, 0x10, 255);
    uint8_t yuvs[8] = {};
    glGetTexImage(GL_TEXTURE_2D, 0, RGB_422, SHORT_8_8_REV, yuvs);  // Y0 Cb Y1 Cr
    CHECK(yuvs[0] == 0x80 && yuvs[1] == 0x40 && yuvs[2] == 0x20 && yuvs[3] == 0xC0);
    glTexImage2D(GL_TEXTURE_2D, 0, RGB_RAW_422, 4, 1, 0, GL_RGB, SHORT_8_8, twovuy);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_OPERATION);  // 4:2:2 types need the 4:2:2 format
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_APPLE_ycbcr_422: 4:2:2 Y'CbCr converted to RGB (BT.601, video range) when uploaded.
TEST(apple_ycbcr_422) {
    CHECK(hasExtension("GL_APPLE_ycbcr_422"));
    const GLenum YCBCR_422 = 0x85B9, SHORT_8_8_REV = 0x85BB;
    // yuvs (Y0 Cb Y1 Cr): white (235,128,128) then black (16,128,128); then pure red (81,90,240) twice
    uint8_t yuvs[8] = {235, 128, 16, 128, 81, 90, 81, 240};
    GLuint tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, 4, 1, 0, YCBCR_422, SHORT_8_8_REV, yuvs);
    CHECK_GL();
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    CHECK_PIXEL(0, 0, 255, 255, 255, 255);
    CHECK_PIXEL(1, 0, 0, 0, 0, 255);
    uint8_t p[4];
    readPixel(2, 0, p);
    CHECK(p[0] >= 250 && p[1] <= 4 && p[2] <= 4);
    uint8_t back[8] = {};
    glGetTexImage(GL_TEXTURE_2D, 0, YCBCR_422, SHORT_8_8_REV, back);
    CHECK(abs(back[0] - 235) <= 1 && abs(back[2] - 16) <= 1 && abs(back[1] - 128) <= 1);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_NV_fence
TEST(nv_fence) {
    CHECK(hasExtension("GL_NV_fence"));
    auto gen = (void (*)(GLsizei, GLuint*))eglGetProcAddress("glGenFencesNV");
    auto set = (void (*)(GLuint, GLenum))eglGetProcAddress("glSetFenceNV");
    auto isFence = (GLboolean(*)(GLuint))eglGetProcAddress("glIsFenceNV");
    auto finish = (void (*)(GLuint))eglGetProcAddress("glFinishFenceNV");
    auto test = (GLboolean(*)(GLuint))eglGetProcAddress("glTestFenceNV");
    auto getiv = (void (*)(GLuint, GLenum, GLint*))eglGetProcAddress("glGetFenceivNV");
    auto del = (void (*)(GLsizei, const GLuint*))eglGetProcAddress("glDeleteFencesNV");
    GLuint f = 0;
    gen(1, &f);
    CHECK(!isFence(f));
    test(f);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_OPERATION);  // not set yet
    glClear(GL_COLOR_BUFFER_BIT);
    set(f, 0x84F2 /* GL_ALL_COMPLETED_NV */);
    CHECK(isFence(f));
    finish(f);
    CHECK(test(f));
    GLint v = 0;
    getiv(f, 0x84F3 /* GL_FENCE_STATUS_NV */, &v);
    CHECK_EQ(v, 1);
    getiv(f, 0x84F4 /* GL_FENCE_CONDITION_NV */, &v);
    CHECK_EQ(v, 0x84F2);
    del(1, &f);
    CHECK_GL();
}

// GL_NV_occlusion_query
TEST(nv_occlusion_query) {
    CHECK(hasExtension("GL_NV_occlusion_query"));
    auto gen = (void (*)(GLsizei, GLuint*))eglGetProcAddress("glGenOcclusionQueriesNV");
    auto begin = (void (*)(GLuint))eglGetProcAddress("glBeginOcclusionQueryNV");
    auto end = (void (*)())eglGetProcAddress("glEndOcclusionQueryNV");
    auto get = (void (*)(GLuint, GLenum, GLuint*))eglGetProcAddress("glGetOcclusionQueryuivNV");
    const char* vs = "#version 450 core\nin vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); }";
    const char* fs = "#version 450 core\nout vec4 c;\nvoid main() { c = vec4(1); }";
    GLuint prog = compileProgram(vs, fs);
    glUseProgram(prog);
    GLuint q = 0;
    gen(1, &q);
    begin(q);
    GLint cur = 0;
    glGetIntegerv(0x8865 /* GL_CURRENT_OCCLUSION_QUERY_ID_NV */, &cur);
    CHECK_EQ(cur, (GLint)q);
    drawQuad(prog);  // the whole 64x64 surface
    end();
    GLuint count = 0, avail = 0;
    get(q, 0x8866 /* GL_PIXEL_COUNT_NV */, &count);
    get(q, 0x8867 /* GL_PIXEL_COUNT_AVAILABLE_NV */, &avail);
    CHECK_EQ(count, 64u * 64u);
    CHECK_EQ(avail, 1u);
    glUseProgram(0);
    glDeleteProgram(prog);
    CHECK_GL();
}

// GL_ATI_separate_stencil
TEST(ati_separate_stencil) {
    CHECK(hasExtension("GL_ATI_separate_stencil"));
    auto funcSep = (void (*)(GLenum, GLenum, GLint, GLuint))eglGetProcAddress("glStencilFuncSeparateATI");
    auto opSep = (void (*)(GLenum, GLenum, GLenum, GLenum))eglGetProcAddress("glStencilOpSeparateATI");
    funcSep(GL_LESS, GL_GREATER, 3, 0x7f);
    opSep(GL_BACK, GL_KEEP, GL_INCR, GL_DECR);
    GLint v = 0;
    glGetIntegerv(GL_STENCIL_FUNC, &v);
    CHECK_EQ(v, GL_LESS);
    glGetIntegerv(GL_STENCIL_BACK_FUNC, &v);
    CHECK_EQ(v, GL_GREATER);
    glGetIntegerv(GL_STENCIL_BACK_REF, &v);
    CHECK_EQ(v, 3);
    glGetIntegerv(GL_STENCIL_BACK_PASS_DEPTH_PASS, &v);
    CHECK_EQ(v, GL_DECR);
    CHECK_GL();
}

// GL_ATI_draw_buffers: glDrawBuffersATI is glDrawBuffers.
TEST(ati_draw_buffers) {
    CHECK(hasExtension("GL_ATI_draw_buffers"));
    auto drawBuffers = (void (*)(GLsizei, const GLenum*))eglGetProcAddress("glDrawBuffersATI");
    GLuint fbo, tex[2];
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenTextures(2, tex);
    for (int i = 0; i < 2; i++) {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, tex[i], 0);
    }
    GLenum bufs[2] = {GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT0};
    drawBuffers(2, bufs);
    GLint v = 0;
    glGetIntegerv(GL_DRAW_BUFFER0, &v);
    CHECK_EQ(v, GL_COLOR_ATTACHMENT1);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);
    CHECK_GL();
}

// GL_NV_texture_rectangle: TEXTURE_RECTANGLE_NV is TEXTURE_RECTANGLE.
TEST(nv_texture_rectangle) {
    CHECK(hasExtension("GL_NV_texture_rectangle"));
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(0x84F5 /* GL_TEXTURE_RECTANGLE_NV */, tex);
    glTexImage2D(0x84F5, 0, GL_RGBA8, 3, 5, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    GLint w = 0;
    glGetTexLevelParameteriv(0x84F5, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ(w, 3);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_NV_packed_depth_stencil: DEPTH_STENCIL_NV / UNSIGNED_INT_24_8_NV are the EXT / core values.
TEST(nv_packed_depth_stencil) {
    CHECK(hasExtension("GL_NV_packed_depth_stencil"));
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    uint32_t d[4] = {0xFFFFFF01, 0xFFFFFF01, 0xFFFFFF01, 0xFFFFFF01};
    glTexImage2D(GL_TEXTURE_2D, 0, 0x84F9 /* GL_DEPTH_STENCIL_NV */, 2, 2, 0, 0x84F9, 0x84FA /* GL_UNSIGNED_INT_24_8_NV */, d);
    GLint f = 0;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_STENCIL_SIZE, &f);
    CHECK_EQ(f, 8);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_EXT_texture_cube_map: the ARB / core cube map enums.
TEST(ext_texture_cube_map) {
    CHECK(hasExtension("GL_EXT_texture_cube_map"));
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(0x8513 /* GL_TEXTURE_CUBE_MAP_EXT */, tex);
    for (int f = 0; f < 6; f++) glTexImage2D(0x8515 /* POSITIVE_X_EXT */ + f, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    GLint b = 0;
    glGetIntegerv(0x8514 /* GL_TEXTURE_BINDING_CUBE_MAP_EXT */, &b);
    CHECK_EQ(b, (GLint)tex);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_EXT_texture_object
TEST(ext_texture_object) {
    CHECK(hasExtension("GL_EXT_texture_object"));
    auto gen = (void (*)(GLsizei, GLuint*))eglGetProcAddress("glGenTexturesEXT");
    auto bind = (void (*)(GLenum, GLuint))eglGetProcAddress("glBindTextureEXT");
    auto isTex = (GLboolean(*)(GLuint))eglGetProcAddress("glIsTextureEXT");
    auto del = (void (*)(GLsizei, const GLuint*))eglGetProcAddress("glDeleteTexturesEXT");
    GLuint t = 0;
    gen(1, &t);
    bind(GL_TEXTURE_2D, t);
    CHECK(isTex(t));
    del(1, &t);
    CHECK(!isTex(t));
    CHECK_GL();
}

// GL_EXT_polygon_offset: bias in depth units.
TEST(ext_polygon_offset) {
    CHECK(hasExtension("GL_EXT_polygon_offset"));
    auto offsetEXT = (void (*)(GLfloat, GLfloat))eglGetProcAddress("glPolygonOffsetEXT");
    offsetEXT(1.5f, 0.001f);
    GLfloat f = 0, units = 0, bias = 0;
    glGetFloatv(GL_POLYGON_OFFSET_FACTOR, &f);
    glGetFloatv(GL_POLYGON_OFFSET_UNITS, &units);
    glGetFloatv(0x8039 /* GL_POLYGON_OFFSET_BIAS_EXT */, &bias);
    CHECK(f == 1.5f);
    CHECK(fabsf(units - 16777.216f) < 0.01f);
    CHECK(fabsf(bias - 0.001f) < 1e-6f);
    glPolygonOffset(0, 0);
    CHECK_GL();
}

// GL_SGIS_texture_edge_clamp / GL_SGIS_texture_border_clamp / GL_SGIS_texture_lod: core enums under SGI's names.
TEST(sgis_texture_params) {
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, 0x812F /* GL_CLAMP_TO_EDGE_SGIS */);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, 0x812D /* GL_CLAMP_TO_BORDER_SGIS */);
    glTexParameterf(GL_TEXTURE_2D, 0x813A /* GL_TEXTURE_MIN_LOD_SGIS */, 1);
    glTexParameteri(GL_TEXTURE_2D, 0x813D /* GL_TEXTURE_MAX_LEVEL_SGIS */, 3);
    GLint v = 0;
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, &v);
    CHECK_EQ(v, GL_CLAMP_TO_BORDER);
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, &v);
    CHECK_EQ(v, 3);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// GL_EXT_clip_volume_hint
TEST(ext_clip_volume_hint) {
    CHECK(hasExtension("GL_EXT_clip_volume_hint"));
    glHint(0x80F0 /* GL_CLIP_VOLUME_CLIPPING_HINT_EXT */, GL_FASTEST);
    GLint v = 0;
    glGetIntegerv(0x80F0, &v);
    CHECK_EQ(v, GL_FASTEST);
    CHECK_GL();
}

// GL_EXT_framebuffer_multisample_blit_scaled: resolve a multisample framebuffer into a larger one.
TEST(ext_framebuffer_multisample_blit_scaled) {
    CHECK(hasExtension("GL_EXT_framebuffer_multisample_blit_scaled"));
    GLuint rb, msFbo, tex, fbo;
    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, 8, 8);
    glGenFramebuffers(1, &msFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, msFbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 32, 32);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, msFbo);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 32, 32, GL_COLOR_BUFFER_BIT, 0x90BB /* GL_SCALED_RESOLVE_NICEST_EXT */);
    CHECK_GL();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    CHECK_PIXEL(30, 30, 0, 0, 255, 255);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteFramebuffers(1, &msFbo);
    glDeleteTextures(1, &tex);
    glDeleteRenderbuffers(1, &rb);
    CHECK_GL();
}

// GL_EXT_debug_label
TEST(ext_debug_label) {
    CHECK(hasExtension("GL_EXT_debug_label"));
    auto label = (void (*)(GLenum, GLuint, GLsizei, const char*))eglGetProcAddress("glLabelObjectEXT");
    auto get = (void (*)(GLenum, GLuint, GLsizei, GLsizei*, char*))eglGetProcAddress("glGetObjectLabelEXT");
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    label(0x9151 /* GL_BUFFER_OBJECT_EXT */, b, 0, "vertices");
    char out[32] = {};
    GLsizei n = 0;
    get(0x9151, b, sizeof out, &n, out);
    CHECK(!strcmp(out, "vertices") && n == 8);
    glDeleteBuffers(1, &b);
    CHECK_GL();
}

// GL_EXT_debug_marker
TEST(ext_debug_marker) {
    CHECK(hasExtension("GL_EXT_debug_marker"));
    auto insert = (void (*)(GLsizei, const char*))eglGetProcAddress("glInsertEventMarkerEXT");
    auto push = (void (*)(GLsizei, const char*))eglGetProcAddress("glPushGroupMarkerEXT");
    auto pop = (void (*)())eglGetProcAddress("glPopGroupMarkerEXT");
    push(0, "frame");
    insert(0, "draw");
    GLint depth = 0;
    glGetIntegerv(GL_DEBUG_GROUP_STACK_DEPTH, &depth);
    CHECK_EQ(depth, 2);
    pop();
    pop();  // ignored
    CHECK_GL();
}

// GL_HP_occlusion_test
TEST(hp_occlusion_test) {
    CHECK(hasExtension("GL_HP_occlusion_test"));
    const char* vs = "#version 450 core\nin vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); }";
    const char* fs = "#version 450 core\nout vec4 c;\nvoid main() { c = vec4(1); }";
    GLuint prog = compileProgram(vs, fs);
    glUseProgram(prog);
    glEnable(0x8165);
    drawQuad(prog);
    glDisable(0x8165);
    GLboolean r = GL_FALSE;
    glGetBooleanv(0x8166, &r);
    CHECK(r);
    glGetBooleanv(0x8166, &r);  // reset by the read
    CHECK(!r);
    glEnable(0x8165);
    glEnable(GL_RASTERIZER_DISCARD);
    drawQuad(prog);
    glDisable(GL_RASTERIZER_DISCARD);
    glGetBooleanv(0x8166, &r);
    CHECK(!r);
    glDisable(0x8165);
    glUseProgram(0);
    glDeleteProgram(prog);
    CHECK_GL();
}

// GL_EXT_texture_compression_latc: an LATC2 (BC5) block sampled as luminance-alpha.
TEST(ext_texture_compression_latc) {
    CHECK(hasExtension("GL_EXT_texture_compression_latc"));
    // two BC4 blocks, every texel at its endpoint 0: luminance 0xC0, alpha 0x40
    uint8_t block[16] = {0xC0, 0xC0, 0, 0, 0, 0, 0, 0, 0x40, 0x40, 0, 0, 0, 0, 0, 0};
    GLuint tex, fbo, rt;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, 0x8C72 /* GL_COMPRESSED_LUMINANCE_ALPHA_LATC2_EXT */, 4, 4, 0, 16, block);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    CHECK_GL();
    const char* vs = "#version 450 core\nin vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); }";
    const char* fs = "#version 450 core\nuniform sampler2D t;\nout vec4 c;\nvoid main() { c = texture(t, vec2(0.5)); }";
    GLuint prog = compileProgram(vs, fs);
    glGenTextures(1, &rt);
    glBindTexture(GL_TEXTURE_2D, rt);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rt, 0);
    glViewport(0, 0, 4, 4);
    glUseProgram(prog);
    glBindTexture(GL_TEXTURE_2D, tex);
    drawQuad(prog);
    CHECK_PIXEL(1, 1, 0xC0, 0xC0, 0xC0, 0x40);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &rt);
    glDeleteTextures(1, &tex);
    glUseProgram(0);
    glDeleteProgram(prog);
    CHECK_GL();
}

// GL_ATI_texture_compression_3dc: the same blocks under ATI's format.
TEST(ati_texture_compression_3dc) {
    CHECK(hasExtension("GL_ATI_texture_compression_3dc"));
    // two BC4 blocks, every texel at its endpoint 0: luminance 0xC0, alpha 0x40
    uint8_t block[16] = {0xC0, 0xC0, 0, 0, 0, 0, 0, 0, 0x40, 0x40, 0, 0, 0, 0, 0, 0};
    GLuint tex, fbo, rt;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, 0x8837 /* GL_COMPRESSED_LUMINANCE_ALPHA_3DC_ATI */, 4, 4, 0, 16, block);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    CHECK_GL();
    const char* vs = "#version 450 core\nin vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); }";
    const char* fs = "#version 450 core\nuniform sampler2D t;\nout vec4 c;\nvoid main() { c = texture(t, vec2(0.5)); }";
    GLuint prog = compileProgram(vs, fs);
    glGenTextures(1, &rt);
    glBindTexture(GL_TEXTURE_2D, rt);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rt, 0);
    glViewport(0, 0, 4, 4);
    glUseProgram(prog);
    glBindTexture(GL_TEXTURE_2D, tex);
    drawQuad(prog);
    CHECK_PIXEL(1, 1, 0xC0, 0xC0, 0xC0, 0x40);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &rt);
    glDeleteTextures(1, &tex);
    glUseProgram(0);
    glDeleteProgram(prog);
    CHECK_GL();
}

// GL_ARB_geometry_shader4 / GL_EXT_geometry_shader4: program-parameter geometry shaders (GLSL 1.20 style).
TEST(arb_geometry_shader4_program_parameters) {
    const char* vs = "#version 120\nattribute vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0.0, 1.0); }";
    const char* gs = "#version 120\n#extension GL_EXT_geometry_shader4 : require\nvarying out vec4 color;\n"
                     "void main() { for (int i = 0; i < gl_VerticesIn; i++) { gl_Position = gl_PositionIn[i]; color = vec4(0.0, 1.0, 0.0, 1.0);"
                     " EmitVertex(); } EndPrimitive(); }";
    const char* fs = "#version 120\nvarying vec4 color;\nvoid main() { gl_FragColor = color; }";
    GLuint p = glCreateProgram();
    const char* src[3] = {vs, gs, fs};
    GLenum types[3] = {GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER};
    for (int i = 0; i < 3; i++) {
        GLuint s = glCreateShader(types[i]);
        glShaderSource(s, 1, &src[i], nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[1024] = {};
            glGetShaderInfoLog(s, sizeof log, nullptr, log);
            fprintf(stderr, "  compile %d: %s\n", i, log);
        }
        CHECK(ok);
        glAttachShader(p, s);
    }
    glProgramParameteri(p, GL_GEOMETRY_INPUT_TYPE_ARB, GL_TRIANGLES);
    glProgramParameteri(p, GL_GEOMETRY_OUTPUT_TYPE_ARB, GL_TRIANGLE_STRIP);
    glProgramParameteri(p, GL_GEOMETRY_VERTICES_OUT_ARB, 3);
    GLint v = 0;
    glGetProgramiv(p, GL_GEOMETRY_VERTICES_OUT_ARB, &v);
    CHECK_EQ(v, 3);
    glBindAttribLocation(p, 0, "pos");
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024] = {};
        glGetProgramInfoLog(p, sizeof log, nullptr, log);
        fprintf(stderr, "  link: %s\n", log);
    }
    CHECK(ok);
    glUseProgram(p);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    float tri[] = {-1, -1, 3, -1, -1, 3};
    GLuint vao, vbo;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray(0);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(32, 32, 0, 255, 0, 255);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
}

// GL_SGIX_depth_texture: the depth formats under SGI's names.
TEST(sgix_depth_texture) {
    CHECK(hasExtension("GL_SGIX_depth_texture"));
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, 0x81A6 /* GL_DEPTH_COMPONENT24_SGIX */, 4, 4, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
    GLint d = 0;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_DEPTH_SIZE, &d);
    CHECK(d >= 24);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

TEST(bindless_residency) {
    GLuint t, s;
    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glGenSamplers(1, &s);
    CHECK_EQ(glGetTextureHandleARB(t), 0u);
    CHECK_EQ(glGetError(), GL_INVALID_OPERATION);
    glTextureStorage2D(t, 1, GL_RGBA8, 2, 2);
    auto a = glGetTextureHandleARB(t);
    auto b = glGetTextureSamplerHandleARB(t, s);
    auto c = glGetImageHandleARB(t, 0, GL_FALSE, 0, GL_RGBA8);
    CHECK(a && b && c && a != b && a != c);
    CHECK_EQ(glGetTextureHandleARB(t), a);
    CHECK_EQ(glGetTextureSamplerHandleARB(t, s), b);
    CHECK(!glIsTextureHandleResidentARB(a));
    glMakeTextureHandleResidentARB(a);
    glMakeImageHandleResidentARB(c, GL_READ_WRITE);
    CHECK(glIsImageHandleResidentARB(c));
    CHECK(glIsTextureHandleResidentARB(a));
    CHECK_GL();
    glMakeTextureHandleResidentARB(a);
    CHECK_EQ(glGetError(), GL_INVALID_OPERATION);
    glMakeTextureHandleResidentARB(c);
    CHECK_EQ(glGetError(), GL_INVALID_OPERATION);
    glTextureParameteri(t, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    CHECK_EQ(glGetError(), GL_INVALID_OPERATION);
    glSamplerParameteri(s, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    CHECK_EQ(glGetError(), GL_INVALID_OPERATION);
    const GLuint white = ~0u;
    glTextureSubImage2D(t, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &white);
    glMakeImageHandleNonResidentARB(c);
    glMakeTextureHandleNonResidentARB(a);
    CHECK(!glIsImageHandleResidentARB(c));
    glDeleteSamplers(1, &s);
    CHECK_GL();
    glMakeTextureHandleResidentARB(b);
    CHECK_EQ(glGetError(), GL_INVALID_OPERATION);
    glDeleteTextures(1, &t);
    CHECK_GL();
}

TEST(bindless_shader) {
    if (!hasExtension("GL_ARB_bindless_texture")) return;
    const char* vs = "#version 450 core\nin vec2 pos; void main(){gl_Position=vec4(pos,0,1);}";
    const char* fs = R"(#version 450 core
        #extension GL_ARB_bindless_texture : require
        layout(bindless_sampler) uniform sampler2D s;
        layout(std430, binding=0) readonly buffer Handles { sampler2D handles[]; };
        layout(std140, binding=1) uniform Block { uvec2 bits; };
        out vec4 c;
        void main(){
            sampler2D local = sampler2D(bits);
            c = vec4(texture(s,vec2(0.5)).r, texture(handles[1],vec2(0.5)).g,
                     texture(local,vec2(0.5)).b, 1);
        })";
    GLuint t[3], b[2];
    GLuint64 h[3];
    glCreateTextures(GL_TEXTURE_2D, 3, t);
    for (int i = 0; i < 3; i++) {
        GLuint rgba = 0xff000000u | (255u << (i * 8));
        glTextureStorage2D(t[i], 1, GL_RGBA8, 1, 1);
        glTextureSubImage2D(t[i], 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &rgba);
        glTextureParameteri(t[i], GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        h[i] = glGetTextureHandleARB(t[i]);
        glMakeTextureHandleResidentARB(h[i]);
    }
    glCreateBuffers(2, b);
    glNamedBufferData(b[0], sizeof h, h, GL_STATIC_DRAW);
    glNamedBufferData(b[1], 8, &h[2], GL_STATIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b[0]);
    glBindBufferBase(GL_UNIFORM_BUFFER, 1, b[1]);
    GLuint p = compileProgram(vs, fs);
    glUseProgram(p);
    GLint loc = glGetUniformLocation(p, "s");
    glProgramUniformHandleui64ARB(p, loc, h[0]);
    GLuint64 actual = 0;
    glGetUniformui64vARB(p, loc, &actual);
    CHECK_EQ(actual, h[0]);
    glViewport(0, 0, 8, 8);
    drawQuad(p);
    // Change just the uniform in the same pass, then invalidate the table
    // by evicting and re-adding a handle. Earlier draws keep their uploads.
    glUniformHandleui64ARB(loc, h[1]);
    glViewport(8, 0, 8, 8);
    drawQuad(p);
    glMakeTextureHandleNonResidentARB(h[0]);
    glMakeTextureHandleResidentARB(h[0]);
    glUniformHandleui64ARB(loc, h[0]);
    glViewport(16, 0, 8, 8);
    drawQuad(p);
    CHECK_PIXEL(4, 4, 255, 255, 255, 255);
    CHECK_PIXEL(12, 4, 0, 255, 255, 255);
    CHECK_PIXEL(20, 4, 255, 255, 255, 255);
    glViewport(0, 0, 8, 8);
    glUniform1i(loc, 2);
    glBindTextureUnit(2, t[1]);
    drawQuad(p);
    CHECK_PIXEL(4, 4, 0, 255, 255, 255);
    glDeleteTextures(3, t);
    glDeleteBuffers(2, b);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(bindless_image_and_vertex) {
    if (!hasExtension("GL_ARB_bindless_texture")) return;
    const char* vs = R"(#version 450 core
        #extension GL_ARB_bindless_texture : require
        in vec2 pos;
        layout(location=6) in sampler2D src;
        out vec4 v;
        void main(){ gl_Position=vec4(pos,0,1); v=textureLod(src,vec2(0.5),0); })";
    const char* fs = R"(#version 450 core
        #extension GL_ARB_bindless_texture : require
        layout(bindless_image) uniform;
        layout(rgba8) uniform writeonly image2D dst;
        in vec4 v; out vec4 c;
        void main(){ if(all(lessThan(gl_FragCoord.xy,vec2(1)))) imageStore(dst,ivec2(0),v); c=v; })";
    GLuint t[2];
    glCreateTextures(GL_TEXTURE_2D, 2, t);
    for (GLuint i : t) glTextureStorage2D(i, 1, GL_RGBA8, 1, 1);
    GLuint red = 0xff0000ffu, pixel = 0;
    glTextureSubImage2D(t[0], 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &red);
    auto a = glGetTextureHandleARB(t[0]);
    auto b = glGetImageHandleARB(t[1], 0, GL_FALSE, 0, GL_RGBA8);
    glMakeTextureHandleResidentARB(a);
    glMakeImageHandleResidentARB(b, GL_WRITE_ONLY);
    GLuint p = compileProgram(vs, fs);
    glUseProgram(p);
    glUniformHandleui64ARB(glGetUniformLocation(p, "dst"), b);
    glVertexAttribL1ui64ARB(6, a);
    GLuint64EXT got;
    glGetVertexAttribLui64vARB(6, GL_CURRENT_VERTEX_ATTRIB, &got);
    CHECK_EQ(got, a);
    drawQuad(p);
    CHECK_PIXEL(4, 4, 255, 0, 0, 255);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetTextureImage(t[1], 0, GL_RGBA, GL_UNSIGNED_BYTE, sizeof pixel, &pixel);
    CHECK_EQ(pixel, red);
    glDeleteTextures(2, t);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(fragment_interlock_order) {
    if (!hasExtension("GL_ARB_fragment_shader_interlock")) return;
    const char* vs = R"(#version 450 core
        flat out uint n;
        void main() {
            n = uint(gl_InstanceID);
            gl_Position = vec4((gl_VertexID == 1 ? 3 : -1), (gl_VertexID == 2 ? 3 : -1), 0, 1);
        })";
    const char* fs = R"(#version 450 core
        #extension GL_ARB_fragment_shader_interlock : require
        layout(pixel_interlock_ordered) in;
        layout(std430, binding=0) coherent buffer Results { uint seq[]; };
        layout(binding=0, r32ui) coherent uniform uimage2D counts;
        flat in uint n;
        out vec4 color;
        void main() {
            ivec2 xy = ivec2(gl_FragCoord.xy);
            int i = xy.y*16 + xy.x;
            beginInvocationInterlockARB();
            uint a = seq[i], b = imageLoad(counts, xy).x;
            seq[i] = a == n ? n+1u : 999u;
            imageStore(counts, xy, uvec4(b == n ? n+1u : 999u));
            endInvocationInterlockARB();
            color = vec4(1);
        })";
    GLuint p = compileProgram(vs, fs), vao, t, buf;
    glUseProgram(p);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    GLuint zero[256] = {}, a[256] = {}, b[256] = {};
    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glTextureStorage2D(t, 1, GL_R32UI, 16, 16);
    glTextureSubImage2D(t, 0, 0, 0, 16, 16, GL_RED_INTEGER, GL_UNSIGNED_INT, zero);
    glBindImageTexture(0, t, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glCreateBuffers(1, &buf);
    glNamedBufferData(buf, sizeof zero, zero, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glViewport(0, 0, 16, 16);
    glDrawArraysInstanced(GL_TRIANGLES, 0, 3, 64);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetNamedBufferSubData(buf, 0, sizeof a, a);
    glGetTextureImage(t, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, sizeof b, b);
    for (int i = 0; i < 256; i++) {
        CHECK_EQ(a[i], 64u);
        CHECK_EQ(b[i], 64u);
        if (a[i] != 64 || b[i] != 64) break;
    }
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &t);
    glDeleteVertexArrays(1, &vao);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(fragment_interlock_validation) {
    if (!hasExtension("GL_ARB_fragment_shader_interlock")) return;
    auto valid = [](const char* body, GLenum stage = GL_FRAGMENT_SHADER) {
        const char* src[] = {"#version 450 core\n#extension GL_ARB_fragment_shader_interlock : require\n", body};
        GLuint s = glCreateShader(stage);
        glShaderSource(s, 2, src, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        glDeleteShader(s);
        return ok;
    };
    const char* pair = "void main() { { beginInvocationInterlockARB(); endInvocationInterlockARB(); } }";
    CHECK(valid(pair));
    CHECK(!valid(pair, GL_VERTEX_SHADER));
    CHECK(valid("layout(sample_interlock_unordered) in; void main() { beginInvocationInterlockARB(); endInvocationInterlockARB(); }"));
    CHECK(!valid("layout(pixel_interlock_ordered, pixel_interlock_unordered) in; void main() {}"));
    CHECK(!valid("void main() { beginInvocationInterlockARB(); }"));
    CHECK(!valid("void main() { endInvocationInterlockARB(); beginInvocationInterlockARB(); }"));
    CHECK(!valid("void main() { if (true) { beginInvocationInterlockARB(); endInvocationInterlockARB(); } }"));
    CHECK(!valid("void main() { return; beginInvocationInterlockARB(); endInvocationInterlockARB(); }"));
    CHECK(!valid("void f() { beginInvocationInterlockARB(); endInvocationInterlockARB(); } void main() {}"));
    CHECK_GL();
}

TEST(depth_bounds_stored_depth) {
    if (!hasExtension("GL_EXT_depth_bounds_test")) return;
    const char* vs = "#version 450 core\nin vec2 pos; void main() { gl_Position = vec4(pos, 0, 1); }";
    const char* fs = "#version 450 core\nout vec4 c; void main() { c = vec4(1, 0, 0, 1); }";
    GLuint p = compileProgram(vs, fs);
    glUseProgram(p);
    glViewport(0, 0, 16, 16);
    GLdouble range[2] = {};
    glGetDoublev(GL_DEPTH_BOUNDS_EXT, range);
    CHECK(range[0] == 0 && range[1] == 1);
    CHECK(!glIsEnabled(GL_DEPTH_BOUNDS_TEST_EXT));
    glDepthBoundsEXT(0.8, 0.2);
    CHECK_EQ(glGetError(), GL_INVALID_VALUE);
    glDepthBoundsEXT(-1, 0.25);
    glGetDoublev(GL_DEPTH_BOUNDS_EXT, range);
    CHECK(range[0] == 0 && range[1] == 0.25);
    glClearColor(0, 0, 0, 1);
    glClearDepth(0.75);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 8, 16);
    glClearDepth(0.25);
    glClear(GL_DEPTH_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glEnable(GL_DEPTH_BOUNDS_TEST_EXT);
    CHECK(glIsEnabled(GL_DEPTH_BOUNDS_TEST_EXT));
    drawQuad(p);
    CHECK_PIXEL(4, 4, 255, 0, 0, 255);
    CHECK_PIXEL(12, 4, 0, 0, 0, 255);
    glDepthBoundsEXT(0.75, 1.5);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    drawQuad(p);
    CHECK_PIXEL(4, 4, 0, 0, 0, 255);
    CHECK_PIXEL(12, 4, 255, 0, 0, 255);
    glDisable(GL_DEPTH_BOUNDS_TEST_EXT);
    drawQuad(p);
    CHECK_PIXEL(4, 4, 255, 0, 0, 255);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(depth_bounds_msaa) {
    if (!hasExtension("GL_EXT_depth_bounds_test")) return;
    GLuint fb, rb[2];
    glCreateFramebuffers(1, &fb);
    glCreateRenderbuffers(2, rb);
    glNamedRenderbufferStorageMultisample(rb[0], 4, GL_RGBA8, 16, 16);
    glNamedRenderbufferStorageMultisample(rb[1], 4, GL_DEPTH_COMPONENT32F, 16, 16);
    glNamedFramebufferRenderbuffer(fb, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb[0]);
    glNamedFramebufferRenderbuffer(fb, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb[1]);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    GLuint p = compileProgram("#version 450 core\nin vec2 pos; void main(){ gl_Position = vec4(pos,0,1); }",
                              "#version 450 core\nout vec4 c; void main(){ c = vec4(1); }");
    glUseProgram(p);
    glViewport(0, 0, 16, 16);
    glClearColor(0, 0, 0, 1);
    glClearDepth(0.75);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_BOUNDS_TEST_EXT);
    glDepthBoundsEXT(0, 0.5);
    drawQuad(p);
    glDepthBoundsEXT(0.5, 1);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 8, 16);
    drawQuad(p);
    glDisable(GL_SCISSOR_TEST);
    glBlitNamedFramebuffer(fb, 0, 0, 0, 16, 16, 0, 0, 16, 16, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    CHECK_PIXEL(4, 4, 255, 255, 255, 255);
    CHECK_PIXEL(12, 4, 0, 0, 0, 255);
    glDeleteFramebuffers(1, &fb);
    glDeleteRenderbuffers(2, rb);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(texture_filter_minmax_mips) {
    if (!hasExtension("GL_ARB_texture_filter_minmax")) return;
    GLuint p = compileProgram("#version 450 core\nin vec2 pos; void main(){ gl_Position = vec4(pos,0,1); }", R"(#version 450 core
        uniform sampler2D tex;
        out vec4 color;
        float sampleLevel(sampler2D s, float l) { return textureLod(s, vec2(0.5), l).r; }
        void main() {
            color = vec4(sampleLevel(tex, 0.5), sampleLevel(tex, 1.0),
                         textureGrad(tex, vec2(0.25), vec2(0), vec2(0)).r, 1);
        })");
    glUseProgram(p);
    GLuint t, s;
    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glTextureStorage2D(t, 2, GL_R8, 2, 2);
    const GLubyte data[] = {128, 64, 224, 64}, mip = 32;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTextureSubImage2D(t, 0, 0, 0, 2, 2, GL_RED, GL_UNSIGNED_BYTE, data);
    glTextureSubImage2D(t, 1, 0, 0, 1, 1, GL_RED, GL_UNSIGNED_BYTE, &mip);
    glBindTextureUnit(0, t);
    glCreateSamplers(1, &s);
    glSamplerParameteri(s, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glSamplerParameteri(s, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glBindSampler(0, s);
    glSamplerParameteri(s, GL_TEXTURE_REDUCTION_MODE_ARB, GL_MIN);
    drawQuad(p);
    CHECK_PIXEL(8, 8, 32, 32, 128, 255);
    glSamplerParameteri(s, GL_TEXTURE_REDUCTION_MODE_ARB, GL_MAX);
    drawQuad(p);
    CHECK_PIXEL(8, 8, 224, 32, 128, 255);
    glDeleteSamplers(1, &s);
    glDeleteTextures(1, &t);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(texture_filter_minmax_shapes) {
    if (!hasExtension("GL_ARB_texture_filter_minmax")) return;
    GLuint p = compileProgram("#version 450 core\nin vec2 pos; void main(){ gl_Position = vec4(pos,0,1); }", R"(#version 450 core
        layout(binding=0) uniform sampler2DArray a;
        layout(binding=1) uniform sampler3D b;
        layout(binding=2) uniform samplerCube c;
        out vec4 color;
        void main() {
            color = vec4(texture(a, vec3(0.5,0.5,1)).r, texture(b, vec3(0.5)).r,
                         texture(c, vec3(1,0,0)).r, 1);
        })");
    glUseProgram(p);
    GLuint t[3];
    const GLenum shapes[] = {GL_TEXTURE_2D_ARRAY, GL_TEXTURE_3D, GL_TEXTURE_CUBE_MAP};
    const GLubyte data[] = {16, 64, 80, 92, 144, 160, 224, 192};
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    for (int i = 0; i < 3; i++) {
        glCreateTextures(shapes[i], 1, &t[i]);
        if (i == 2) glTextureStorage2D(t[i], 1, GL_R8, 2, 2);
        else glTextureStorage3D(t[i], 1, GL_R8, 2, 2, 2);
        glTextureSubImage3D(t[i], 0, 0, 0, 0, 2, 2, 2, GL_RED, GL_UNSIGNED_BYTE, data);
        glTextureParameteri(t[i], GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTextureParameteri(t[i], GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTextureParameteri(t[i], GL_TEXTURE_REDUCTION_MODE_ARB, i ? GL_MAX : GL_MIN);
        glBindTextureUnit(i, t[i]);
    }
    drawQuad(p);
    CHECK_PIXEL(8, 8, 144, 224, 92, 255);
    glDeleteTextures(3, t);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(multiview_stereo) {
    if (!hasExtension("GL_OVR_multiview2")) return;
    GLuint f, t;
    glCreateFramebuffers(1, &f);
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &t);
    glTextureStorage3D(t, 1, GL_RGBA8, 16, 16, 4);
    GLubyte blue[] = {0, 0, 255, 255};
    glClearTexImage(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, blue);
    glNamedFramebufferTextureMultiviewOVR(f, GL_COLOR_ATTACHMENT0, t, 0, 1, 2);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    CHECK_EQ(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    GLint v;
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_BASE_VIEW_INDEX_OVR, &v);
    CHECK_EQ(v, 1);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_NUM_VIEWS_OVR, &v);
    CHECK_EQ(v, 2);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, t, 0, 0);
    CHECK_EQ(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_INCOMPLETE_VIEW_TARGETS_OVR);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, 0, 0, 0);
    glFramebufferTextureMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, 3, 2);
    CHECK_EQ(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
    glFramebufferTextureMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, 1, 2);
    glFramebufferTextureMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, -1, 2);
    CHECK_EQ(glGetError(), GL_INVALID_VALUE);
    glFramebufferTextureMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, 1, 3);
    CHECK_EQ(glGetError(), GL_INVALID_VALUE);
    GLuint p = compileProgram(R"(#version 450 core
        #extension GL_OVR_multiview2 : require
        layout(num_views=2) in;
        in vec2 pos;
        void main() { gl_Position = vec4(0.5*pos.x + float(gl_ViewID_OVR) - 0.5, pos.y, 0, 1); })",
        R"(#version 450 core
        #extension GL_OVR_multiview2 : require
        out vec4 color;
        void main() { color = gl_ViewID_OVR == 0u ? vec4(1,0,0,1) : vec4(0,1,0,1); })");
    glUseProgram(p);
    glViewport(0, 0, 16, 16);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    drawQuad(p);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 16, 2);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    GLubyte px[4];
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_EQ(glGetError(), GL_INVALID_FRAMEBUFFER_OPERATION);
    for (int i = 0; i < 4; ++i) {
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, i);
        if (i == 0) {
            drawQuad(p);
            CHECK_EQ(glGetError(), GL_INVALID_OPERATION);
        }
        if (i == 1 || i == 2) {
            CHECK_PIXEL(4, 0, 255, 255, 255, 255);
            CHECK_PIXEL(4, 8, i == 1 ? 255 : 0, 0, 0, 255);
            CHECK_PIXEL(12, 8, 0, i == 2 ? 255 : 0, 0, 255);
        } else CHECK_PIXEL(4, 8, 0, 0, 255, 255);
    }
    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteFramebuffers(1, &f);
    glDeleteTextures(1, &t);
    CHECK_GL();
}

TEST(legacy_dsa_bindings) {
    GLuint names[3], old, f;
    glGenTextures(3, names);
    glGenFramebuffers(1, &f);
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D, names[0]);
    const GLubyte green[] = {0, 255, 0, 255};
    glTextureImage2DEXT(names[1], GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, green);
    glTextureParameteriEXT(names[1], GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteriEXT(names[1], GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    CHECK_EQ(glGetError(), GL_INVALID_OPERATION);
    GLint v;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &v);
    CHECK_EQ(v, (int)names[0]);
    glBindMultiTextureEXT(GL_TEXTURE1, GL_TEXTURE_2D, names[1]);
    glGetMultiTexParameterivEXT(GL_TEXTURE1, GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &v);
    CHECK_EQ(v, GL_NEAREST);
    glTextureStorage2DEXT(names[2], GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
    glTextureSubImage2DEXT(names[2], GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, green);
    GLubyte pixels[4] = {};
    glGetTextureImageEXT(names[2], GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    CHECK(!memcmp(pixels, green, sizeof green));
    glGetIntegerv(GL_ACTIVE_TEXTURE, &v);
    CHECK_EQ(v, GL_TEXTURE3);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &v);
    CHECK_EQ(v, (int)names[0]);
    glNamedFramebufferTextureEXT(f, GL_COLOR_ATTACHMENT0, names[1], 0);
    CHECK_EQ(glCheckNamedFramebufferStatusEXT(f, GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glFramebufferDrawBufferEXT(f, GL_COLOR_ATTACHMENT0);
    glGetFramebufferParameterivEXT(f, GL_DRAW_BUFFER0, &v);
    CHECK_EQ(v, GL_COLOR_ATTACHMENT0);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &v);
    CHECK_EQ(v, 0);
    glGenBuffers(1, &old);
    glBindBuffer(GL_ARRAY_BUFFER, old);
    GLuint b;
    glGenBuffers(1, &b);
    glNamedBufferDataEXT(b, sizeof green, green, GL_DYNAMIC_DRAW);
    auto* mapped = (GLubyte*)glMapNamedBufferRangeEXT(b, 0, 4, GL_MAP_READ_BIT);
    CHECK(mapped && !memcmp(mapped, green, sizeof green));
    CHECK(glUnmapNamedBufferEXT(b));
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &v);
    CHECK_EQ(v, (int)old);
    glDeleteBuffers(1, &b);
    glDeleteBuffers(1, &old);
    glDeleteFramebuffers(1, &f);
    glDeleteTextures(3, names);
    CHECK_GL();
}

TEST(multiview_msaa_resolve) {
    if (!hasExtension("GL_OVR_multiview_multisampled_render_to_texture")) return;
    GLuint f, color, depth;
    glCreateFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &color);
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &depth);
    glTextureStorage3D(color, 2, GL_RGBA8, 32, 32, 4);
    glTextureStorage3D(depth, 2, GL_DEPTH_COMPONENT32F, 32, 32, 2);
    GLubyte blue[] = {0, 0, 255, 255};
    glClearTexImage(color, 1, GL_RGBA, GL_UNSIGNED_BYTE, blue);
    auto attach = [&](GLenum slot, GLuint texture, int samples, int base) {
        glFramebufferTextureMultisampleMultiviewOVR(GL_FRAMEBUFFER, slot, texture, 1, samples, base, 2);
    };
    attach(GL_COLOR_ATTACHMENT0, color, 8, 1);
    CHECK_EQ(glGetError(), GL_INVALID_VALUE);
    attach(GL_COLOR_ATTACHMENT0, color, 4, 1);
    attach(GL_DEPTH_ATTACHMENT, depth, 2, 0);
    CHECK_EQ(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE);
    attach(GL_DEPTH_ATTACHMENT, depth, 4, 0);
    CHECK_EQ(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    GLint v = 0;
    glGetIntegerv(GL_SAMPLES, &v);
    CHECK_EQ(v, 4);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_SAMPLES_EXT, &v);
    CHECK_EQ(v, 4);
    GLuint p = compileProgram(R"(#version 450 core
        #extension GL_OVR_multiview2 : require
        layout(num_views=2) in;
        in vec2 pos;
        flat out uint view;
        void main() {
            view = gl_ViewID_OVR;
            gl_Position = vec4(pos, float(view) - 0.5, 1);
        })", R"(#version 450 core
        flat in uint view;
        out vec4 c;
        void main() {
            float f = gl_SampleID < 2 ? 1.0 : 0.0;
            c = view == 0u ? vec4(f,0,0,1) : vec4(0,f,0,1);
        })");
    glUseProgram(p);
    glViewport(0, 0, 16, 16);
    glEnable(GL_DEPTH_TEST);
    glClearDepth(1);
    glClear(GL_DEPTH_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 8, 16);
    drawQuad(p);
    glFinish();
    glScissor(8, 0, 8, 8);
    drawQuad(p);
    glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    for (int i = 0; i < 4; i++) {
        for (int x : {4, 12}) {
            GLubyte px[4] = {};
            glGetTextureSubImage(color, 1, x, 4, i, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, sizeof px, px);
            CHECK(abs(px[0] - (i == 1 ? 128 : 0)) <= 1);
            CHECK(abs(px[1] - (i == 2 ? 128 : 0)) <= 1);
            CHECK_EQ(px[2], i == 0 || i == 3 ? 255 : 0);
        }
        GLubyte px[4] = {};
        glGetTextureSubImage(color, 1, 12, 12, i, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, sizeof px, px);
        CHECK(!memcmp(px, blue, 4));
    }
    for (int i = 0; i < 2; ++i) {
        float d = 0;
        glGetTextureSubImage(depth, 1, 4, 4, i, 1, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, sizeof d, &d);
        CHECK(fabs(d - (i ? 0.75 : 0.25)) < 0.001);
    }
    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteFramebuffers(1, &f);
    glDeleteTextures(1, &depth);
    glDeleteTextures(1, &color);
    CHECK_GL();
}

TEST(multisampled_render_to_texture_ext) {
    if (!hasExtension("GL_EXT_multisampled_render_to_texture")) return;
    GLuint t, f;
    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glTextureStorage2D(t, 1, GL_RGBA8, 16, 16);
    glCreateFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2DMultisampleEXT(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, t, 0, 2);
    CHECK_EQ(glGetError(), GL_INVALID_ENUM);
    glFramebufferTexture2DMultisampleEXT(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0, 2);
    CHECK_EQ(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glViewport(0, 0, 16, 16);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    GLuint p = compileProgram("#version 450 core\nin vec2 pos; void main(){ gl_Position = vec4(pos, 0, 1); }",
                              "#version 450 core\nout vec4 c; void main(){ c = vec4(1,0,0,1); }");
    glUseProgram(p);
    glEnable(GL_SAMPLE_MASK);
    glSampleMaski(0, 1);
    drawQuad(p);
    CHECK_PIXEL(8, 8, 128, 0, 128, 255);
    glFramebufferTexture2DMultisampleEXT(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0, 0);
    GLint samples = 1;
    glGetIntegerv(GL_SAMPLES, &samples);
    CHECK_EQ(samples, 0);
    CHECK_PIXEL(8, 8, 128, 0, 128, 255);
    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteFramebuffers(1, &f);
    glDeleteTextures(1, &t);
    CHECK_GL();
}

TEST(legacy_dsa_vertex_array) {
    GLuint vao[2], buf;
    glGenVertexArrays(2, vao);
    glBindVertexArray(vao[0]);
    glGenBuffers(1, &buf);
    glVertexArrayVertexAttribOffsetEXT(vao[1], buf, 2, 3, GL_FLOAT, GL_FALSE, 16, 4);
    glEnableVertexArrayAttribEXT(vao[1], 2);
    glVertexArrayVertexAttribDivisorEXT(vao[1], 2, 3);
    GLint v;
    glGetVertexArrayIntegeri_vEXT(vao[1], 2, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &v);
    CHECK_EQ(v, 1);
    glGetVertexArrayIntegeri_vEXT(vao[1], 2, GL_VERTEX_ATTRIB_ARRAY_DIVISOR, &v);
    CHECK_EQ(v, 3);
    void* ptr = nullptr;
    glGetVertexArrayPointeri_vEXT(vao[1], 2, GL_VERTEX_ATTRIB_ARRAY_POINTER, &ptr);
    CHECK_EQ((uintptr_t)ptr, 4u);
    glVertexArrayVertexAttribOffsetEXT(vao[1], buf, 2, 3, GL_FLOAT, GL_FALSE, 16, -1);
    CHECK_EQ(glGetError(), GL_INVALID_VALUE);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &v);
    CHECK_EQ(v, (int)vao[0]);
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &v);
    CHECK_EQ(v, 0);
    glDeleteVertexArrays(2, vao);
    glDeleteBuffers(1, &buf);
    CHECK_GL();
}

TEST(legacy_dsa_matrix_and_client_state) {
    GLint v;
    glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &v);
    if (v & GL_CONTEXT_CORE_PROFILE_BIT) return;
    glMatrixMode(GL_PROJECTION);
    glMatrixLoadIdentityEXT(GL_MODELVIEW);
    glMatrixTranslatefEXT(GL_MODELVIEW, 1, 2, 3);
    GLfloat m[16];
    glGetFloatv(GL_MODELVIEW_MATRIX, m);
    CHECK(m[12] == 1 && m[13] == 2 && m[14] == 3);
    glGetIntegerv(GL_MATRIX_MODE, &v);
    CHECK_EQ(v, GL_PROJECTION);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPushClientAttribDefaultEXT(GL_CLIENT_PIXEL_STORE_BIT);
    glGetIntegerv(GL_PACK_ALIGNMENT, &v);
    CHECK_EQ(v, 4);
    glPopClientAttrib();
    glGetIntegerv(GL_PACK_ALIGNMENT, &v);
    CHECK_EQ(v, 1);
    GLuint program;
    glGenProgramsARB(1, &program);
    glNamedProgramLocalParameter4fEXT(program, GL_VERTEX_PROGRAM_ARB, 0, 1, 2, 3, 4);
    glGetNamedProgramLocalParameterfvEXT(program, GL_VERTEX_PROGRAM_ARB, 0, m);
    CHECK(m[0] == 1 && m[3] == 4);
    glDeleteProgramsARB(1, &program);
    CHECK_GL();
}

// A nested handle uses the same byte layout as a struct value. Check the
// per-draw unit fallback as well as explicit handles on a cached table.
TEST(bindless_nested_sampler_units) {
    if (!hasExtension("GL_ARB_bindless_texture")) return;
    GLuint p = compileProgram("#version 450 core\nin vec2 pos; void main(){gl_Position=vec4(pos,0,1);}", R"(#version 450 core
        #extension GL_ARB_bindless_texture : require
        layout(bindless_sampler) uniform;
        struct Material { vec4 tint; sampler2D layers[2]; };
        struct Batch { Material materials[2]; };
        uniform Batch batches[2];
        uniform int batch, layer;
        out vec4 color;
        void main(){
            Material m = batches[batch].materials[1];
            color = texture(m.layers[layer], vec2(0.5)) * m.tint;
        })");
    glUseProgram(p);
    GLuint tex[2];
    GLuint64 h[2];
    glCreateTextures(GL_TEXTURE_2D, 2, tex);
    for (int i = 0; i < 2; i++) {
        glTextureStorage2D(tex[i], 1, GL_RGBA8, 1, 1);
        GLuint rgba = i ? 0xff00ff00 : 0xff0000ff;
        glTextureSubImage2D(tex[i], 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &rgba);
        h[i] = glGetTextureHandleARB(tex[i]);
        glMakeTextureHandleResidentARB(h[i]);
    }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
        std::string name = "batches[" + std::to_string(i) + "].materials[" + std::to_string(j) + "]";
        GLint start = glGetUniformLocation(p, (name + ".layers[0]").c_str());
        CHECK(start >= 0);
        glUniformHandleui64vARB(start, 2, h);
    }
    glUniform4f(glGetUniformLocation(p, "batches[1].materials[1].tint"), 0.5f, 1, 1, 1);
    glUniform1i(glGetUniformLocation(p, "batch"), 1);
    GLint layer = glGetUniformLocation(p, "layer");
    GLint second = glGetUniformLocation(p, "batches[1].materials[1].layers[1]");
    glBindTextureUnit(4, tex[0]);
    for (int i = 0; i < 4; i++) {
        glUniform1i(layer, i != 0);
        if (i == 2) glUniform1i(second, 4);
        if (i == 3) glUniformHandleui64ARB(second, h[1]);
        glViewport(8*i, 0, 8, 8);
        drawQuad(p);
    }
    CHECK_PIXEL(4, 4, 128, 0, 0, 255);
    CHECK_PIXEL(12, 4, 0, 255, 0, 255);
    CHECK_PIXEL(20, 4, 128, 0, 0, 255);
    CHECK_PIXEL(28, 4, 0, 255, 0, 255);
    glDeleteTextures(2, tex);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
}
