// Bindless resource combinations beyond Piglit's arb_bindless_texture fixtures.
#include "harness.h"
#include <array>

namespace {
bool extension(const char* name) {
    GLint n = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &n);
    for (int i = 0; i < n; ++i)
        if (!strcmp((const char*)glGetStringi(GL_EXTENSIONS, i), name)) return true;
    printf("  (missing %s, skipped)\n", name);
    return false;
}

GLuint compute(const std::string& body) {
    std::string code = "#version 450 core\n#extension GL_ARB_bindless_texture : require\n" + body;
    const char* src = code.c_str();
    GLuint p = glCreateShaderProgramv(GL_COMPUTE_SHADER, 1, &src);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096]{};
        glGetProgramInfoLog(p, sizeof log, nullptr, log);
        testFail(__FILE__, __LINE__, log);
        return 0;
    }
    glUseProgram(p);
    return p;
}

void setHandle(GLuint p, const char* name, GLuint64 handle) {
    GLint loc = glGetUniformLocation(p, name);
    CHECK(loc >= 0 && handle);
    glUniformHandleui64ARB(loc, handle);
    CHECK_GL();
}

GLuint outputBuffer(size_t bytes) {
    GLuint b;
    glCreateBuffers(1, &b);
    glNamedBufferData(b, bytes, nullptr, GL_DYNAMIC_READ);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b);
    return b;
}

struct Pages {
    int w = 0, h = 0;
    Pages(GLenum target, GLenum format) {
        glGetInternalformativ(target, format, GL_VIRTUAL_PAGE_SIZE_X_ARB, 1, &w);
        glGetInternalformativ(target, format, GL_VIRTUAL_PAGE_SIZE_Y_ARB, 1, &h);
        CHECK(w > 0 && h > 0);
    }
    void map(GLuint t, int x, int layer, bool commit) const {
        glTexturePageCommitmentEXT(t, 0, x*w, 0, layer, w, h, 1, commit);
        CHECK_GL();
    }
};

// Probe both sides of a virtual page boundary with a resident read/write
// image and a separate sampled handle. No texture unit aliases either one.
void sparsePages(GLenum format, const char* layout) {
    Pages page(GL_TEXTURE_2D, format);
    GLuint t;
    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glTextureParameteri(t, GL_TEXTURE_SPARSE_ARB, 1);
    glTextureParameteri(t, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(t, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureStorage2D(t, 1, format, page.w*2, page.h*2);
    page.map(t, 0, 0, true);
    GLuint64 image = glGetImageHandleARB(t, 0, GL_FALSE, 0, format);
    GLuint64 sample = glGetTextureHandleARB(t);
    glMakeImageHandleResidentARB(image, GL_READ_WRITE);
    glMakeTextureHandleResidentARB(sample);
    CHECK_GL();
    std::string header = std::string(R"(#extension GL_ARB_sparse_texture2 : require
        layout(local_size_x=1) in;
        layout(std430,binding=0) buffer Output { uvec4 result[4]; };
        layout(bindless_image,)") + layout + R"() uniform uimage2D img;
        uniform uint value;
        void main(){
            int i = int(gl_GlobalInvocationID.x);
            ivec2 xy = ivec2(imageSize(img).x/2-1+i, 3);
            imageStore(img, xy, uvec4(value+i));
            memoryBarrierImage();
            uvec4 v;
            int code = sparseImageLoadARB(img, xy, v);
            uint old = 0u;
        )";
    if (format == GL_R32UI) header += "old = imageAtomicAdd(img, xy, 3u);";
    GLuint writer = compute(header + R"(
            result[i] = uvec4(uint(sparseTexelsResidentARB(code)), v.r, imageLoad(img, xy).r, old);
        })");
    GLuint reader = compute(R"(#extension GL_ARB_sparse_texture2 : require
        layout(local_size_x=1) in;
        layout(std430,binding=0) buffer Output { uvec4 result[4]; };
        layout(bindless_sampler) uniform usampler2D src;
        void main(){
            int i = int(gl_GlobalInvocationID.x);
            ivec2 xy = ivec2(textureSize(src,0).x/2-1+i, 3);
            uvec4 v;
            int code = sparseTexelFetchARB(src, xy, 0, v);
            result[2+i] = uvec4(uint(sparseTexelsResidentARB(code)), v.r, texelFetch(src,xy,0).r, 123u);
        })");
    if (!writer || !reader) return;
    setHandle(reader, "src", sample);
    glUseProgram(writer);
    setHandle(writer, "img", image);
    GLuint got[4][4]{};
    GLuint b = outputBuffer(sizeof got);
    for (int round = 0; round < 3; ++round) {
        if (round == 1) page.map(t, 1, 0, true);
        if (round == 2) {
            page.map(t, 0, 0, false);
            page.map(t, 0, 0, true);
        }
        glUseProgram(writer);
        glUniform1ui(glGetUniformLocation(writer, "value"), 10+round*10);
        glDispatchCompute(2,1,1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        glUseProgram(reader);
        glDispatchCompute(2,1,1);
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glGetNamedBufferSubData(b, 0, sizeof got, got);
        CHECK_GL();
        for (int i = 0; i < 2; i++) {
            bool mapped = i == 0 || round > 0;
            GLuint before = mapped ? 10+round*10+i : 0;
            GLuint after = before + (mapped && format == GL_R32UI ? 3 : 0);
            CHECK_EQ(got[i][0], mapped);
            CHECK_EQ(got[i][1], before);
            CHECK_EQ(got[i][2], after);
            CHECK_EQ(got[i][3], format == GL_R32UI ? before : 0);
            CHECK_EQ(got[2+i][0], mapped);
            CHECK_EQ(got[2+i][1], after);
            CHECK_EQ(got[2+i][2], after);
            CHECK_EQ(got[2+i][3], 123);
        }
    }
    glDeleteTextures(1, &t);
    glDeleteBuffers(1, &b);
    glDeleteProgram(writer);
    glDeleteProgram(reader);
    glUseProgram(0);
}

bool sparseSupported() {
    return extension("GL_ARB_bindless_texture") && extension("GL_ARB_sparse_texture2");
}
} // namespace

TEST(bindless_sparse_atomic) {
    if (sparseSupported()) sparsePages(GL_R32UI, "r32ui");
}

TEST(bindless_sparse_alias) {
    if (!sparseSupported()) return;
    sparsePages(GL_RG8UI, "rg8ui");
    sparsePages(GL_RGBA16UI, "rgba16ui");
}
