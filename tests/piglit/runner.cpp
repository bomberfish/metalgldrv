// Run the pinned ARB_bindless_texture GLSL fixtures in the host EGL harness.
#include "harness.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using std::string;

static GLuint compile(GLenum stage, const string& src, bool expect = true) {
    GLuint sh = glCreateShader(stage);
    auto p = src.c_str();
    glShaderSource(sh, 1, &p, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (bool(ok) != expect) {
        char log[4096] = {};
        glGetShaderInfoLog(sh, sizeof log, nullptr, log);
        throw std::runtime_error(ok ? "unexpected compile success" : string("compile failed: ") + log);
    }
    return sh;
}

static void link(GLuint program, bool expect) {
    glLinkProgram(program);
    GLint ok = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (bool(ok) != expect) {
        char log[4096] = {};
        glGetProgramInfoLog(program, sizeof log, nullptr, log);
        throw std::runtime_error(ok ? "unexpected link success" : string("link failed: ") + log);
    }
}

void execute(GLuint program, std::istream& input);

static void fixture() {
    fs::path path(g_currentTest);
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open fixture");
    string src(std::istreambuf_iterator<char>(file), {});
    GLuint program = glCreateProgram();
    if (path.extension() != ".shader_test") {
        bool expect = src.find("// expect_result: pass") != string::npos;
        if (!expect && src.find("// expect_result: fail") == string::npos)
            throw std::runtime_error("missing expected compiler result");
        bool checkLink = src.find("// check_link: true") != string::npos;
        GLuint sh = compile(path.extension() == ".vert" ? GL_VERTEX_SHADER : GL_FRAGMENT_SHADER, src, expect || checkLink);
        if (checkLink) {
            glAttachShader(program, sh);
            link(program, expect);
        }
        return;
    }

    // Keep multiple compilation units of the same stage separate.
    GLenum stage = 0;
    string shader, line;
    std::istringstream input(src);
    while (std::getline(input, line)) {
        if (line.starts_with("[")) {
            if (stage) glAttachShader(program, compile(stage, shader));
            shader.clear();
            stage = 0;
            if (line == "[fragment shader]") stage = GL_FRAGMENT_SHADER;
            else if (line == "[vertex shader]") stage = GL_VERTEX_SHADER;
            else if (line == "[compute shader]") stage = GL_COMPUTE_SHADER;
            else if (line == "[vertex shader passthrough]") {
                stage = GL_VERTEX_SHADER;
                shader = "#version 330\nin vec4 piglit_vertex; void main() { gl_Position = piglit_vertex; }\n";
            } else if (line == "[test]") break;
            else if (line != "[require]") throw std::runtime_error("unknown section " + line);
        } else if (stage) shader += line + "\n";
    }
    if (path.string().starts_with("execution/")) {
        link(program, true);
        execute(program, input);
        return;
    }
    if (!std::getline(input, line) || (line != "link error" && line != "link success"))
        throw std::runtime_error("missing expected linker result");
    // The linker fixtures contain only fragment compilation units.
    glProgramParameteri(program, GL_PROGRAM_SEPARABLE, GL_TRUE);
    link(program, line == "link success");
}

static void run() {
    try { fixture(); }
    catch (const std::exception& e) { testFail(__FILE__, __LINE__, e.what()); }
}

int main(int argc, char** argv) {
    setenv("METALGLDRV_EXPERIMENTAL_BINDLESS", "1", 1);
    setenv("MGLTEST_CORE", "1", 1);
    if (!fs::is_directory(PIGLIT_ROOT)) {
        fprintf(stderr, "Missing Piglit fixtures. Rebuild the check-bindless target.\n");
        return 2;
    }
    fs::current_path(PIGLIT_ROOT);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (testRegistry().size() != 9) {
        fprintf(stderr, "Missing Piglit API tests\n");
        return 2;
    }
    std::vector<string> names;
    for (auto dir : {"compiler", "linker", "execution"})
        for (auto& e : fs::recursive_directory_iterator(dir))
            if (e.is_regular_file()) names.push_back(e.path().string());
    if (names.size() != 98) {
        fprintf(stderr, "Expected 98 Piglit fixtures, found %zu\n", names.size());
        return 2;
    }
    std::sort(names.begin(), names.end());
    for (auto& name : names) testRegistry().push_back({name.c_str(), run, 250, 250});
    if (argc > 1) {
        bool match = false;
        for (auto& test : testRegistry())
            for (int i = 1; i < argc; i++) match |= strstr(test.name, argv[i]) != nullptr;
        if (!match) {
            fprintf(stderr, "No Piglit tests matched\n");
            return 2;
        }
    }
    return mglRunTests(argc, argv);
}
