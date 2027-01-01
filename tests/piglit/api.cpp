#include "harness.h"
#include "piglit-util-gl.h"
#include <cmath>

static bool reported;
void register_piglit(const char* name, void (*test)()) {
    testRegistry().push_back({name, test, piglit_width, piglit_height});
}
void run_piglit(void (*init)(int, char**), piglit_result (*display)()) {
    reported = false;
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glViewport(0, 0, piglit_width, piglit_height);
    init(0, nullptr);
    if (!reported) piglit_report_result(display());
}
void piglit_report_result(piglit_result result) {
    reported = true;
    CHECK_EQ(result, PIGLIT_PASS);
}
piglit_result piglit_run_selected_subtests(const piglit_subtest* tests, const char**, int, piglit_result) {
    bool pass = true;
    for (auto* t = tests; t->run; ++t) {
        auto result = t->run(t->data);
        if (result != PIGLIT_PASS) {
            testFail(__FILE__, __LINE__, t->description);
            pass = false;
        }
    }
    return pass ? PIGLIT_PASS : PIGLIT_FAIL;
}
bool piglit_is_extension_supported(const char* ext) {
    GLint count = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &count);
    for (int i = 0; i < count; i++)
        if (!strcmp(ext, (const char*)glGetStringi(GL_EXTENSIONS, i))) return true;
    return false;
}
void piglit_require_extension(const char* ext) {
    if (!piglit_is_extension_supported(ext)) testFail(__FILE__, __LINE__, std::string("missing ") + ext);
}
bool check_error(GLenum expected, const char* file, int line) {
    GLenum e = glGetError();
    if (e != expected) testFail(file, line, "GL error " + std::to_string(e) + ", expected " + std::to_string(expected));
    return e == expected;
}

static GLuint texture() {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return t;
}
GLuint piglit_integer_texture(GLenum format, int w, int h, int, int) {
    GLuint t = texture();
    glTexImage2D(GL_TEXTURE_2D, 0, format, w, h, 0, GL_RGBA_INTEGER, GL_INT, nullptr);
    return t;
}
GLuint piglit_rgbw_texture(GLenum format, int w, int h, bool mip, bool, GLenum) {
    GLuint t = texture();
    std::vector<unsigned char> pixels(w*h*4);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int q = (x >= w/2) + 2*(y >= h/2);
        for (int i = 0; i < 4; i++) pixels[4*(x+y*w)+i] = (q == 3 || q == i || i == 3) ? 255 : 0;
    }
    glTexImage2D(GL_TEXTURE_2D, 0, format, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    if (mip) glGenerateMipmap(GL_TEXTURE_2D);
    return t;
}

GLuint piglit_compile_shader_text(GLenum type, const char* text) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &text, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096]{};
        glGetShaderInfoLog(s, sizeof log, nullptr, log);
        testFail(__FILE__, __LINE__, log);
    }
    return s;
}
GLuint piglit_link_simple_program(GLuint vs, GLuint fs) {
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glBindAttribLocation(p, 0, "piglit_vertex");
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096]{};
        glGetProgramInfoLog(p, sizeof log, nullptr, log);
        testFail(__FILE__, __LINE__, log);
    }
    return p;
}
void piglit_draw_rect(float x, float y, float w, float h) {
    float p[] = {x,y, x+w,y, x,y+h, x+w,y+h};
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, sizeof p, p, GL_STREAM_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisableVertexAttribArray(0);
    glDeleteBuffers(1, &b);
}
static bool probe(int x, int y, const float* expected, int n) {
    float got[4]{};
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_FLOAT, got);
    for (int i = 0; i < n; i++) if (!(std::abs(expected[i] - got[i]) <= 0.01f)) {
        fprintf(stderr, "Pixel (%d,%d) channel %d expected %g, got %g\n", x, y, i, expected[i], got[i]);
        return false;
    }
    return true;
}
bool piglit_probe_pixel_rgb(int x, int y, const float* expected) { return probe(x, y, expected, 3); }
bool piglit_probe_pixel_rgba(int x, int y, const float* expected) { return probe(x, y, expected, 4); }
