// Subset of shader_runner's test language used by the pinned bindless fixtures.
// Each file has its own EGL context. Unknown commands and failed probes are errors.
#include "harness.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

using std::string;
using Color = std::array<float, 4>;

namespace {
struct Texture {
    GLuint id = 0;
    int width = 0, height = 0;
    GLenum format = GL_RGBA8;
};

struct Runner {
    GLuint program, vao = 0, vbo = 0, fbo = 0;
    int width = 250, height = 250;
    std::map<int, Texture> textures;
    std::map<int, GLuint64> handles;
    std::map<int, GLuint> blocks;
    int last1D = -1;
    int probes = 0;

    void texture(std::istream& in) {
        string kind, unit, fmt;
        in >> kind >> unit;
        bool one = unit == "1D", checker = kind == "checkerboard";
        if (one) in >> unit;
        int index = std::stoi(unit);
        if (one) last1D = index;
        Texture& t = textures[index];
        Color c[] = {{1,0,0,1}, {0,1,0,1}, {0,0,1,1}, {1,1,1,1}};
        if (checker) {
            int level;
            in >> level >> t.width >> t.height;
            if (level != 0) throw std::runtime_error("unsupported mip level");
            for (int i = 0; i < 2; i++) for (float& v : c[i]) in >> v;
            c[2] = c[1];
            c[3] = c[0];
        } else if (kind == "rgbw") {
            if (one) { t.width = 16; t.height = 1; }
            else in >> t.width >> t.height;
            if (in >> fmt) {
                if (fmt == "GL_R32F") t.format = GL_R32F;
                else if (fmt != "GL_RGBA8") throw std::runtime_error("unsupported texture format");
            } else in.clear();
        } else throw std::runtime_error("unknown pattern");
        if (!in || t.width <= 0 || t.height <= 0) throw std::runtime_error("invalid texture");
        std::vector<Color> data;
        for (int y = 0; y < t.height; y++)
            for (int x = 0; x < t.width; x++)
                data.push_back(c[(x >= t.width/2) + 2*(y >= t.height/2)]);
        GLenum target = one ? GL_TEXTURE_1D : GL_TEXTURE_2D;
        glActiveTexture(GL_TEXTURE0 + index);
        glGenTextures(1, &t.id);
        glBindTexture(target, t.id);
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        if (one) glTexImage1D(target, 0, t.format, t.width, 0, GL_RGBA, GL_FLOAT, data.data());
        else glTexImage2D(target, 0, t.format, t.width, t.height, 0, GL_RGBA, GL_FLOAT, data.data());
    }

    void uniform(std::istream& in) {
        string type, name;
        in >> type >> name;
        GLint loc = glGetUniformLocation(program, name.c_str());
        auto upload = [&](const void* data, int size) {
            GLuint idx = GL_INVALID_INDEX;
            const auto* key = name.c_str();
            glGetUniformIndices(program, 1, &key, &idx);
            if (idx == GL_INVALID_INDEX) throw std::runtime_error("missing uniform " + name);
            GLint block = -1, offset = -1;
            glGetActiveUniformsiv(program, 1, &idx, GL_UNIFORM_BLOCK_INDEX, &block);
            glGetActiveUniformsiv(program, 1, &idx, GL_UNIFORM_OFFSET, &offset);
            if (block < 0 || offset < 0) throw std::runtime_error("missing block member " + name);
            GLuint& buf = blocks[block];
            if (!buf) {
                GLint bytes = 0, binding = 0;
                glGetActiveUniformBlockiv(program, block, GL_UNIFORM_BLOCK_DATA_SIZE, &bytes);
                glGetActiveUniformBlockiv(program, block, GL_UNIFORM_BLOCK_BINDING, &binding);
                glCreateBuffers(1, &buf);
                glNamedBufferData(buf, bytes, nullptr, GL_DYNAMIC_DRAW);
                glBindBufferBase(GL_UNIFORM_BUFFER, binding, buf);
            }
            glNamedBufferSubData(buf, offset, size, data);
        };
        if (type == "handle") {
            int i = 0;
            in >> i;
            auto h = handles.at(i);
            if (loc < 0) upload(&h, sizeof h);
            else glUniformHandleui64ARB(loc, h);
        } else if (type == "vec4") {
            Color c{};
            for (auto& x : c) in >> x;
            if (loc < 0) upload(c.data(), sizeof c);
            else glUniform4fv(loc, 1, c.data());
        } else if (type == "uvec2") {
            GLuint a[2]{};
            in >> std::setbase(0) >> a[0] >> a[1];
            if (loc < 0) upload(a, sizeof a);
            else glUniform2uiv(loc, 1, a);
        } else if (loc < 0) throw std::runtime_error("missing uniform " + name);
        else if (type == "int") { int x = 0; in >> x; glUniform1i(loc, x); }
        else if (type == "float") { float x = 0; in >> x; glUniform1f(loc, x); }
        else throw std::runtime_error("unsupported uniform");
    }

    void draw(std::istream& in) {
        float x = 0, y = 0, w = 0, h = 0;
        in >> x >> y >> w >> h;
        GLfloat p[] = {x,y, x+w,y, x,y+h, x+w,y+h};
        GLint attr = glGetAttribLocation(program, "piglit_vertex");
        if (attr < 0) throw std::runtime_error("missing position attribute");
        if (!vbo) glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof p, p, GL_STREAM_DRAW);
        glEnableVertexAttribArray(attr);
        glVertexAttribPointer(attr, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }

    void probe(std::istream& in, bool relative, bool rect, bool alpha) {
        int x = 0, y = 0, w = width, h = height;
        if (relative) {
            float u = 0, v = 0, du = 0, dv = 0;
            in >> u >> v;
            if (rect) in >> du >> dv;
            x = std::lround(u * width);
            y = std::lround(v * height);
            w = rect ? std::lround(du * width) : 1;
            h = rect ? std::lround(dv * height) : 1;
        }
        Color want{};
        int channels = alpha ? 4 : 3;
        for (int c = 0; c < channels; c++) in >> want[c];
        std::vector<Color> pixels(w*h);
        glReadPixels(x, y, w, h, GL_RGBA, GL_FLOAT, pixels.data());
        for (int i = 0; i < w*h; i++)
            for (int c = 0; c < channels; c++)
                if (!(std::abs(pixels[i][c] - want[c]) <= 0.01f))
                    throw std::runtime_error("pixel (" + std::to_string(x+i%w) + "," + std::to_string(y+i/w) +
                        ") channel " + std::to_string(c) + " got " + std::to_string(pixels[i][c]));
        ++probes;
    }

    void command(string line) {
        for (char& c : line) if (c == '(' || c == ')' || c == ',') c = ' ';
        std::istringstream in(line);
        string cmd, kind, name;
        int i = 0;
        if (!(in >> cmd) || cmd.starts_with("#")) return;
        if (cmd == "texture") texture(in);
        else if (line == "texparameter 2D min nearest") glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        else if (line == "texparameter 2D mag nearest") glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        else if (line == "texparameter 2D border_color 0.0 0.0 0.0 0.0") {
            GLfloat zero[4]{};
            glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, zero);
        } else if (line.starts_with("resident texture ")) {
            in >> kind >> name;
            // ubo-binding-samplers-conflict uses "resident texture 1D 0"
            // for the current 1D binding. Keep its handle under its texture index.
            i = name == "1D" ? last1D : std::stoi(name);
            handles[i] = glGetTextureHandleARB(textures.at(i).id);
            glMakeTextureHandleResidentARB(handles[i]);
        } else if (line.starts_with("resident image texture ") || line.starts_with("image texture ")) {
            if (cmd == "resident") in >> kind;
            in >> kind >> i;
            auto& t = textures.at(i);
            if (cmd == "image") glBindImageTexture(i, t.id, 0, GL_FALSE, 0, GL_READ_WRITE, t.format);
            else {
                handles[i] = glGetImageHandleARB(t.id, 0, GL_FALSE, 0, t.format);
                glMakeImageHandleResidentARB(handles[i], GL_READ_WRITE);
            }
        } else if (cmd == "uniform") uniform(in);
        else if (line.starts_with("vertex attrib handle ")) {
            in >> kind >> kind >> name >> i;
            glVertexAttribL1ui64ARB(glGetAttribLocation(program, name.c_str()), handles.at(i));
        } else if (line.starts_with("fb tex 2d ")) {
            in >> kind >> kind >> i;
            auto& t = textures.at(i);
            if (!fbo) glGenFramebuffers(1, &fbo);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.id, 0);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
                throw std::runtime_error("incomplete framebuffer");
            width = t.width;
            height = t.height;
            glViewport(0, 0, width, height);
        } else if (line.starts_with("clear color ")) {
            Color c{};
            in >> kind >> c[0] >> c[1] >> c[2] >> c[3];
            glClearColor(c[0], c[1], c[2], c[3]);
        } else if (line == "clear") glClear(GL_COLOR_BUFFER_BIT);
        else if (line.starts_with("draw rect ")) { in >> kind; draw(in); }
        else if (line == "compute 1 1 1") glDispatchCompute(1, 1, 1);
        else if (line == "memory barrier GL_FRAMEBUFFER_BARRIER_BIT") glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
        else if (cmd == "relative" || cmd == "probe") {
            if (cmd == "relative") in >> kind;
            in >> kind;
            bool rect = kind == "rect";
            if (rect || kind == "all") in >> kind;
            if (kind != "rgb" && kind != "rgba") throw std::runtime_error("unsupported probe");
            probe(in, cmd == "relative", rect, kind == "rgba");
        } else throw std::runtime_error("unknown command");
        if (!in) throw std::runtime_error("malformed arguments");
        if (GLenum err = glGetError()) throw std::runtime_error("GL error " + std::to_string(err));
    }
};
} // namespace

void execute(GLuint program, std::istream& input) {
    Runner r{program};
    glUseProgram(program);
    glGenVertexArrays(1, &r.vao);
    glBindVertexArray(r.vao);
    glViewport(0, 0, r.width, r.height);
    string line;
    while (std::getline(input, line)) {
        try { r.command(line); }
        catch (const std::exception& e) { throw std::runtime_error(line + " -> " + e.what()); }
    }
    if (!r.probes) throw std::runtime_error("no pixel probes");
}
