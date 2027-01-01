// Texture images: specification in any order, proxies, sub-image and copy calls of every target, readback, their errors.
#include <atomic>
#include <thread>
#include <unistd.h>
#include <vector>
#include "harness.h"

#define CHECK_ERROR(e) do { GLenum _g = glGetError(); if (_g != (GLenum)(e)) testFail(__FILE__, __LINE__, "GL error " + std::to_string(_g) + ", expected " #e); } while (0)

typedef std::vector<uint8_t> Bytes;
static Bytes solid(int texels, int r, int g, int b, int a) {
    Bytes v(texels * 4);
    for (int i = 0; i < texels; i++) v[i * 4] = r, v[i * 4 + 1] = g, v[i * 4 + 2] = b, v[i * 4 + 3] = a;
    return v;
}
static GLuint nearestTexture(GLenum target) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(target, t);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return t;
}
static Bytes readImage(GLenum target, int level, size_t size, GLenum format = GL_RGBA, GLenum type = GL_UNSIGNED_BYTE) {
    Bytes o(size);
    glGetTexImage(target, level, format, type, o.data());
    return o;
}
// Fixed-function quad over the viewport; r: third texture coordinate
static void quad(float r = 0) {
    glBegin(GL_QUADS);
    glTexCoord3f(0, 0, r), glVertex2f(-1, -1);
    glTexCoord3f(1, 0, r), glVertex2f(1, -1);
    glTexCoord3f(1, 1, r), glVertex2f(1, 1);
    glTexCoord3f(0, 1, r), glVertex2f(-1, 1);
    glEnd();
}
static GLuint textureFramebuffer(GLenum internalFormat, GLenum format, GLenum type = GL_UNSIGNED_BYTE) {
    GLuint t = nearestTexture(GL_TEXTURE_2D), fb;
    (void)t;
    glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, 8, 8, 0, format, type, nullptr);
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0);
    return fb;
}
static void renderbufferFramebuffer(GLenum target, GLenum attachment, GLenum format, int samples) {
    GLuint r, fb;
    glGenRenderbuffers(1, &r);
    glBindRenderbuffer(GL_RENDERBUFFER, r);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, format, 8, 8);
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(target, fb);
    glFramebufferRenderbuffer(target, attachment, GL_RENDERBUFFER, r);
}

// Levels specified from the smallest up, over a texture that has storage of another size.
TEST(texture_respecified_smallest_level_first) {
    nearestTexture(GL_TEXTURE_2D);
    for (int l = 0, s = 64; s; l++, s /= 2) glTexImage2D(GL_TEXTURE_2D, l, GL_RGBA8, s, s, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(s * s, l * 10, 0, 0, 255).data());
    readImage(GL_TEXTURE_2D, 0, 64 * 64 * 4);
    for (int l = 7; l >= 0; l--) {
        int s = 128 >> l;
        glTexImage2D(GL_TEXTURE_2D, l, GL_RGBA8, s, s, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(s * s, 100 + l * 10, 1, 0, 255).data());
    }
    CHECK_GL();
    for (int l = 0; l < 8; l++) {
        int s = 128 >> l;
        Bytes o = readImage(GL_TEXTURE_2D, l, s * s * 4);
        CHECK_EQ((int)o[0], 100 + l * 10);
        CHECK_EQ((int)o[(s * s - 1) * 4], 100 + l * 10);
    }
}

// The same for cube map faces (+X last), with a new size and then a new format.
TEST(cube_map_respecified_last_face_first) {
    nearestTexture(GL_TEXTURE_CUBE_MAP);
    const GLenum X = GL_TEXTURE_CUBE_MAP_POSITIVE_X;
    for (int f = 0; f < 6; f++) glTexImage2D(X + f, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(256, f, 0, 0, 255).data());
    readImage(X, 0, 1024);
    for (int f = 5; f >= 0; f--) glTexImage2D(X + f, 0, GL_RGBA8, 32, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(1024, 50 + f, 0, 0, 255).data());
    for (int f = 0; f < 6; f++) CHECK_EQ((int)readImage(X + f, 0, 4096)[4092], 50 + f);
    for (int f = 5; f >= 0; f--) glTexImage2D(X + f, 0, GL_R8, 32, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(1024, 150 + f, 0, 0, 255).data());
    for (int f = 0; f < 6; f++) CHECK_EQ((int)readImage(X + f, 0, 4096)[0], 150 + f);
    CHECK_GL();
}

// An image whose size doesn't fit the mipmap chain keeps its texels until the other levels catch up.
TEST(texture_level_of_wrong_size_keeps_texels) {
    nearestTexture(GL_TEXTURE_2D);
    glEnable(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(256, 1, 0, 0, 255).data());
    quad();
    glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(256, 77, 0, 0, 255).data());
    CHECK_EQ((int)readImage(GL_TEXTURE_2D, 1, 1024)[0], 77);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 32, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(1024, 88, 0, 0, 255).data());
    CHECK_EQ((int)readImage(GL_TEXTURE_2D, 1, 1024)[0], 77);
    CHECK_EQ((int)readImage(GL_TEXTURE_2D, 0, 4096)[0], 88);
    CHECK_GL();
}

TEST(texture_proxies) {
    GLint w = -1;
    glTexImage2D(GL_PROXY_TEXTURE_2D, 0, GL_RGBA8, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexImage2D(GL_PROXY_TEXTURE_2D, 0, GL_RGBA8, 32768, 32768, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    CHECK_GL();
    glGetTexLevelParameteriv(GL_PROXY_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ(w, 0);
    glCompressedTexImage2D(GL_PROXY_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 128, 128, 0, 128 * 128, nullptr);
    glGetTexLevelParameteriv(GL_PROXY_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ(w, 128);
    glTexStorage2D(GL_PROXY_TEXTURE_2D, 2, GL_RGBA8, 32, 32);
    glGetTexLevelParameteriv(GL_PROXY_TEXTURE_2D, 1, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ(w, 16);
    glTexImage2DMultisample(GL_PROXY_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 32, 32, GL_TRUE);
    glGetTexLevelParameteriv(GL_PROXY_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ(w, 32);
    CHECK_GL();
}

TEST(texture_size_limits) {
    GLuint t[5];
    glCreateTextures(GL_TEXTURE_2D, 1, &t[0]);
    glTextureStorage2D(t[0], 1, GL_RGBA8, 32768, 4);
    CHECK_ERROR(GL_INVALID_VALUE);
    glCreateTextures(GL_TEXTURE_3D, 1, &t[1]);
    glTextureStorage3D(t[1], 1, GL_RGBA8, 4096, 4, 4);
    CHECK_ERROR(GL_INVALID_VALUE);
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &t[2]);
    glTextureStorage3D(t[2], 1, GL_RGBA8, 4, 4, 4096);
    CHECK_ERROR(GL_INVALID_VALUE);
    glCreateTextures(GL_TEXTURE_1D_ARRAY, 1, &t[3]);
    glTextureStorage2D(t[3], 1, GL_RGBA8, 4, 4096);
    CHECK_ERROR(GL_INVALID_VALUE);
    nearestTexture(GL_TEXTURE_3D);
    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 4096, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    CHECK_ERROR(GL_INVALID_VALUE);
    nearestTexture(GL_TEXTURE_2D);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 32768, 4, 0, 32768 * 4, Bytes(32768 * 4).data());
    CHECK_ERROR(GL_INVALID_VALUE);
}

// glTextureSubImage3D on a cube map takes faces as layers.
TEST(cube_map_sub_image_errors) {
    GLuint t;
    glCreateTextures(GL_TEXTURE_CUBE_MAP, 1, &t);
    glTextureStorage2D(t, 1, GL_RGBA8, 8, 8);
    Bytes d = solid(64 * 6, 9, 9, 9, 9);
    glTextureSubImage3D(t, 0, 4, 0, 0, 8, 8, 1, GL_RGBA, GL_UNSIGNED_BYTE, d.data());
    CHECK_ERROR(GL_INVALID_VALUE);
    glTextureSubImage3D(t, 0, -4, 0, 0, 8, 8, 1, GL_RGBA, GL_UNSIGNED_BYTE, d.data());
    CHECK_ERROR(GL_INVALID_VALUE);
    glTextureSubImage3D(t, 0, 0, 0, 0, 8, 8, 1, GL_DEPTH_COMPONENT, GL_FLOAT, d.data());
    CHECK_ERROR(GL_INVALID_OPERATION);
    glTextureSubImage3D(t, 0, 0, 0, 0, 8, 8, 1, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, d.data());
    CHECK_ERROR(GL_INVALID_OPERATION);
    glTextureSubImage3D(t, 0, 0, 0, 0, 8, 8, 6, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    CHECK_GL();
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &t);
    glTextureStorage3D(t, 1, GL_RGBA8, 8, 8, 2);
    glTextureSubImage2D(t, 0, 0, 0, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, d.data());
    CHECK_ERROR(GL_INVALID_OPERATION);
}

TEST(cube_map_compressed_sub_image) {
    GLuint t;
    glCreateTextures(GL_TEXTURE_CUBE_MAP, 1, &t);
    glTextureStorage2D(t, 1, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 8, 8);
    Bytes d(384), o(384);
    for (int i = 0; i < 384; i++) d[i] = i / 64 + 1;
    glCompressedTextureSubImage3D(t, 0, 0, 0, 0, 8, 8, 6, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 384, d.data());
    CHECK_GL();
    glGetCompressedTextureImage(t, 0, 384, o.data());
    CHECK(o == d);
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, 64, d.data(), GL_STATIC_DRAW);
    glCompressedTextureSubImage3D(t, 0, 0, 0, 2, 8, 8, 2, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 128, nullptr);
    CHECK_ERROR(GL_INVALID_OPERATION);
    glGetCompressedTextureImage(t, 0, 384, o.data());
    CHECK(o == d);
    glDeleteBuffers(1, &b);
    glCompressedTextureSubImage3D(t, 0, 0, 0, 3, 8, 8, 1, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 64, d.data());
    glGetCompressedTextureImage(t, 0, 384, o.data());
    CHECK_EQ((int)o[3 * 64], 1);
    CHECK_EQ((int)o[4 * 64], 5);
    glCompressedTextureSubImage3D(t, 0, 0, 0, 5, 8, 8, 2, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 128, d.data());
    CHECK_ERROR(GL_INVALID_VALUE);
}

// Base levels far outside the texture (read out of bounds).
TEST(generate_mipmap_huge_base_level) {
    nearestTexture(GL_TEXTURE_CUBE_MAP);
    for (int f = 0; f < 6; f++) glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_BASE_LEVEL, 100000000);
    glGenerateMipmap(GL_TEXTURE_CUBE_MAP);
    glGetError();
}

// The layers of a 1D array don't shrink and don't add levels.
TEST(generate_mipmap_1d_array) {
    nearestTexture(GL_TEXTURE_1D_ARRAY);
    glTexImage2D(GL_TEXTURE_1D_ARRAY, 0, GL_RGBA8, 4, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(64, 10, 20, 30, 40).data());
    glGenerateMipmap(GL_TEXTURE_1D_ARRAY);
    for (int l = 0; l < 6; l++) {
        GLint w;
        glGetTexLevelParameteriv(GL_TEXTURE_1D_ARRAY, l, GL_TEXTURE_WIDTH, &w);
        CHECK_EQ(w, l < 3 ? 4 >> l : 0);
    }
    CHECK_EQ((int)readImage(GL_TEXTURE_1D_ARRAY, 2, 64)[15 * 4 + 2], 30);
    CHECK_GL();
}

TEST(generate_mipmap_depth) {
    nearestTexture(GL_TEXTURE_2D);
    std::vector<float> d(64, 0.5f);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 8, 8, 0, GL_DEPTH_COMPONENT, GL_FLOAT, d.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    for (int l = 1; l < 4; l++) {
        float o[16] = {};
        glGetTexImage(GL_TEXTURE_2D, l, GL_DEPTH_COMPONENT, GL_FLOAT, o);
        CHECK(o[0] == 0.5f);
    }
    CHECK_GL();
}

// glCopyTexSubImage2D to a 1D array: one framebuffer row per layer.
TEST(copy_to_1d_array_layers) {
    nearestTexture(GL_TEXTURE_1D_ARRAY);
    glTexImage2D(GL_TEXTURE_1D_ARRAY, 0, GL_RGBA8, 8, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(32, 0, 0, 0, 0).data());
    glEnable(GL_SCISSOR_TEST);
    for (int y = 0; y < 4; y++) {
        glScissor(0, y, 64, 1);
        glClearColor((y + 1) * 0.2f, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glCopyTexSubImage2D(GL_TEXTURE_1D_ARRAY, 0, 0, 0, 0, 0, 8, 4);
    CHECK_GL();
    Bytes o = readImage(GL_TEXTURE_1D_ARRAY, 0, 128);
    for (int y = 0; y < 4; y++) CHECK_EQ((int)o[y * 32], (y + 1) * 51);
    glCopyTexSubImage2D(GL_TEXTURE_1D_ARRAY, 0, 0, 1, 0, 0, 8, 1);
    CHECK_EQ((int)readImage(GL_TEXTURE_1D_ARRAY, 0, 128)[32], 51);
}

TEST(copy_updates_generated_mipmaps) {
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    nearestTexture(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(64, 0, 0, 0, 255).data());
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 8, 8);
    CHECK_EQ((int)readImage(GL_TEXTURE_2D, 1, 64)[0], 255);
    nearestTexture(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, 1);
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 8, 8, 0);
    CHECK_EQ((int)readImage(GL_TEXTURE_2D, 1, 64)[0], 255);
    CHECK_GL();
}

// Copies and blits from a framebuffer without alpha give alpha 1; alpha and luminance-alpha textures take the alpha.
TEST(copy_alpha_and_luminance) {
    GLuint rgb = textureFramebuffer(GL_RGB8, GL_RGB);
    glClearColor(1, 0.2f, 0.4f, 0.2f);
    glClear(GL_COLOR_BUFFER_BIT);
    auto copied = [&](GLenum format) {
        nearestTexture(GL_TEXTURE_2D);
        glCopyTexImage2D(GL_TEXTURE_2D, 0, format, 0, 0, 8, 8, 0);
        Bytes o = readImage(GL_TEXTURE_2D, 0, 256);
        CHECK_GL();
        return o[0] << 24 | o[1] << 16 | o[2] << 8 | o[3];
    };
    CHECK_EQ((unsigned)copied(GL_RGBA8), 0xff3366ffu);
    CHECK_EQ((unsigned)copied(GL_ALPHA8), 0x000000ffu);
    GLuint rgba = textureFramebuffer(GL_RGBA8, GL_RGBA);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK_EQ((unsigned)copied(GL_RGBA8), 0xff336633u);
    CHECK_EQ((unsigned)copied(GL_ALPHA8), 0x00000033u);
    CHECK_EQ((unsigned)copied(GL_LUMINANCE8_ALPHA8), 0xff000033u);
    CHECK_EQ((unsigned)copied(GL_LUMINANCE8), 0xff0000ffu);
    CHECK_EQ((unsigned)copied(GL_RG8), 0xff3300ffu);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, rgb);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, rgba);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, rgba);
    CHECK_PIXEL(2, 2, 255, 51, 102, 255);
}

TEST(copy_integer_mismatch) {
    textureFramebuffer(GL_RGBA8UI, GL_RGBA_INTEGER);
    nearestTexture(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 8, 8);
    CHECK_ERROR(GL_INVALID_OPERATION);
}

TEST(texture_view_huge_ranges) {
    GLuint t, v[2];
    GLint n = 0;
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &t);
    glTextureStorage3D(t, 3, GL_RGBA8, 8, 8, 4);
    glGenTextures(2, v);
    glTextureView(v[0], GL_TEXTURE_2D_ARRAY, t, GL_RGBA8, 1, ~0u, 1, ~0u);
    CHECK_GL();
    glGetTextureParameteriv(v[0], GL_TEXTURE_VIEW_NUM_LAYERS, &n);
    CHECK_EQ(n, 3);
    glTextureView(v[1], GL_TEXTURE_2D_ARRAY, t, GL_RGBA8, 0x80000000u, 1, 0, 1);
    CHECK_ERROR(GL_INVALID_VALUE);
}

// Views of targets with a fixed number of layers must ask for exactly that many, even when no more layers are left.
TEST(texture_view_layer_counts) {
    GLuint t, v;
    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glTextureStorage2D(t, 1, GL_RGBA8, 8, 8);
    glGenTextures(1, &v);
    glTextureView(v, GL_TEXTURE_2D, t, GL_RGBA8, 0, 1, 0, 2);
    CHECK_ERROR(GL_INVALID_VALUE);
}

TEST(bind_image_textures_layered) {
    GLuint t;
    glCreateTextures(GL_TEXTURE_1D_ARRAY, 1, &t);
    glTextureStorage2D(t, 1, GL_RGBA8, 8, 4);
    const char* src = "#version 430\nlayout(local_size_x=8, local_size_y=4) in;\nlayout(rgba8, binding=0) uniform image1DArray i;\n"
                      "void main() { imageStore(i, ivec2(gl_GlobalInvocationID.xy), vec4(1)); }";
    GLuint sh = glCreateShader(GL_COMPUTE_SHADER), p = glCreateProgram();
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    glAttachShader(p, sh);
    glLinkProgram(p);
    glUseProgram(p);
    glBindImageTextures(0, 1, &t);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glBindTexture(GL_TEXTURE_1D_ARRAY, t);
    Bytes o = readImage(GL_TEXTURE_1D_ARRAY, 0, 128);
    for (int l = 0; l < 4; l++) CHECK_EQ((int)o[l * 32], 255);
    CHECK_GL();
}

TEST(texture_buffer_formats) {
    GLuint t, b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_TEXTURE_BUFFER, b);
    glBufferData(GL_TEXTURE_BUFFER, 256, nullptr, GL_STATIC_DRAW);
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_BUFFER, t);
    for (GLenum f : {GL_RGB8, GL_SRGB8_ALPHA8, GL_DEPTH_COMPONENT32F, GL_COMPRESSED_RGBA_BPTC_UNORM}) {
        glTexBuffer(GL_TEXTURE_BUFFER, f, b);
        CHECK_ERROR(GL_INVALID_ENUM);
    }
    for (GLenum f : {GL_RGB32F, GL_RGBA8, GL_R32UI}) glTexBuffer(GL_TEXTURE_BUFFER, f, b);
    CHECK_GL();
}

TEST(get_tex_image_targets_and_empty_regions) {
    Bytes o(4096, 7);
    nearestTexture(GL_TEXTURE_2D);
    GLuint ms, t;
    glGenTextures(1, &ms);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms);
    glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 8, 8, 1);
    for (GLenum target : {GL_TEXTURE_2D_MULTISAMPLE, GL_TEXTURE_CUBE_MAP, GL_PROXY_TEXTURE_2D}) {
        glGetTexImage(target, 0, GL_RGBA, GL_UNSIGNED_BYTE, o.data());
        CHECK_ERROR(GL_INVALID_ENUM);
        glGetnTexImage(target, 0, GL_RGBA, GL_UNSIGNED_BYTE, 4096, o.data());
        CHECK_ERROR(GL_INVALID_ENUM);
    }
    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glTextureStorage2D(t, 1, GL_RGBA8, 8, 8);
    glGetTextureSubImage(t, 0, 0, 0, 0, 0, 8, 1, GL_RGBA, GL_UNSIGNED_BYTE, 256, o.data());
    glGetTextureSubImage(t, 0, 0, 0, 0, 8, 0, 1, GL_RGBA, GL_UNSIGNED_BYTE, 256, o.data());
    CHECK_GL();
    CHECK_EQ((int)o[0], 7);
}

TEST(get_tex_image_compressed_3d) {
    nearestTexture(GL_TEXTURE_3D);
    glTexImage3D(GL_TEXTURE_3D, 0, GL_COMPRESSED_RGBA_BPTC_UNORM, 8, 8, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid(256, 200, 100, 50, 255).data());
    Bytes o = readImage(GL_TEXTURE_3D, 0, 1024);
    CHECK_GL();
    CHECK(abs(o[0] - 200) < 4 && abs(o[4 * 8 * 8 * 3 + 1] - 100) < 4);
}

TEST(depth_stencil_1d_array_layers) {
    nearestTexture(GL_TEXTURE_1D_ARRAY);
    std::vector<uint32_t> d(32), o(32);
    for (int i = 0; i < 32; i++) d[i] = ((i / 8 + 1) * 0x200000u) << 8 | (i / 8 + 1);
    glTexImage2D(GL_TEXTURE_1D_ARRAY, 0, GL_DEPTH24_STENCIL8, 8, 4, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, d.data());
    glGetTexImage(GL_TEXTURE_1D_ARRAY, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, o.data());
    CHECK_GL();
    CHECK(o == d);
}

// SKIP_IMAGES counts for three-dimensional images only.
TEST(skip_images_of_2d_images) {
    Bytes d = solid(64, 9, 0, 0, 255), o(256);
    nearestTexture(GL_TEXTURE_2D);
    glPixelStorei(GL_UNPACK_SKIP_IMAGES, 1000000);
    glPixelStorei(GL_PACK_SKIP_IMAGES, 1000000);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, d.data());
    CHECK_EQ((int)readImage(GL_TEXTURE_2D, 0, 256)[0], 9);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glReadPixels(0, 0, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, o.data());
    CHECK_EQ((int)o[0], 255);
    CHECK_GL();
}

TEST(luminance_readback_and_srgb_luminance) {
    Bytes l(64, 128);
    glEnable(GL_TEXTURE_2D);
    nearestTexture(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE8, 8, 8, 0, GL_LUMINANCE, GL_UNSIGNED_BYTE, l.data());
    Bytes o = readImage(GL_TEXTURE_2D, 0, 256);
    CHECK(o[0] == 128 && o[1] == 0 && o[2] == 0 && o[3] == 255);
    CHECK_EQ((int)readImage(GL_TEXTURE_2D, 0, 64, GL_LUMINANCE)[0], 128);
    nearestTexture(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_SLUMINANCE8, 8, 8, 0, GL_LUMINANCE, GL_UNSIGNED_BYTE, l.data());
    quad();
    CHECK_PIXEL(9, 9, 55, 55, 55, 255);
    glClearColor(0.1f, 0.2f, 0.3f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glReadPixels(0, 0, 4, 4, GL_LUMINANCE, GL_UNSIGNED_BYTE, o.data());
    CHECK(abs(o[0] - 153) < 3);  // R + G + B
    CHECK_GL();
}

// GL_TEXTURE_SRGB_DECODE_EXT of compressed formats, and as a sampler object's parameter.
TEST(srgb_decode_compressed_and_sampler) {
    glEnable(GL_TEXTURE_2D);
    Bytes d = solid(64, 128, 128, 128, 255);
    uint8_t p[4];
    for (GLenum f : {GL_SRGB8_ALPHA8, GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM, GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC, GL_COMPRESSED_SRGB8_ETC2}) {
        nearestTexture(GL_TEXTURE_2D);
        glTexImage2D(GL_TEXTURE_2D, 0, f, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, d.data());
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SRGB_DECODE_EXT, GL_SKIP_DECODE_EXT);
        quad();
        readPixel(9, 9, p);
        CHECK(abs(p[0] - 128) < 8);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SRGB_DECODE_EXT, GL_DECODE_EXT);
    GLuint s;
    glGenSamplers(1, &s);
    glSamplerParameteri(s, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(s, GL_TEXTURE_SRGB_DECODE_EXT, GL_SKIP_DECODE_EXT);
    glBindSampler(0, s);
    quad();
    readPixel(9, 9, p);
    CHECK(abs(p[0] - 128) < 8);
    CHECK_GL();
}

// Fixed-function texturing with depth textures: GL_DEPTH_TEXTURE_MODE and shadow comparison.
TEST(fixed_function_depth_textures) {
    std::vector<float> d(64, 0.5f);
    nearestTexture(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 8, 8, 0, GL_DEPTH_COMPONENT, GL_FLOAT, d.data());
    glEnable(GL_TEXTURE_2D);
    quad();
    CHECK_PIXEL(9, 9, 128, 128, 128, 255);
    glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_TEXTURE_MODE, GL_INTENSITY);
    quad();
    CHECK_PIXEL(9, 9, 128, 128, 128, 128);
    glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_TEXTURE_MODE, GL_ALPHA);
    quad();
    CHECK_PIXEL(9, 9, 255, 255, 255, 128);
    glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_TEXTURE_MODE, GL_LUMINANCE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_R_TO_TEXTURE);
    quad(0.2f);
    CHECK_PIXEL(9, 9, 255, 255, 255, 255);
    quad(0.8f);
    CHECK_PIXEL(9, 9, 0, 0, 0, 255);
    CHECK_GL();
}

TEST(blit_errors) {
    auto blit = [](int sx1, int sy1, int dx1, int dy1, GLbitfield mask = GL_COLOR_BUFFER_BIT) {
        glBlitFramebuffer(0, 0, sx1, sy1, 0, 0, dx1, dy1, mask, GL_NEAREST);
    };
    renderbufferFramebuffer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RGBA8, 4);
    renderbufferFramebuffer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RGBA8, 0);
    blit(8, 8, 4, 4);
    CHECK_ERROR(GL_INVALID_OPERATION);  // scaled resolve
    glBlitFramebuffer(0, 0, 4, 4, 2, 2, 6, 6, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_GL();
    renderbufferFramebuffer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RGBA8UI, 0);
    renderbufferFramebuffer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RGBA8I, 0);
    blit(8, 8, 8, 8);
    CHECK_ERROR(GL_INVALID_OPERATION);
    renderbufferFramebuffer(GL_READ_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_DEPTH_COMPONENT16, 0);
    renderbufferFramebuffer(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_DEPTH_COMPONENT32F, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    blit(8, 8, 8, 8, GL_DEPTH_BUFFER_BIT);
    CHECK_ERROR(GL_INVALID_OPERATION);
}

TEST(read_pixels_errors) {
    Bytes o(256);
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, b);
    glBufferData(GL_PIXEL_PACK_BUFFER, 4096, nullptr, GL_STREAM_READ);
    glReadPixels(0, 0, 8, 8, GL_RGBA, GL_FLOAT, (void*)2);
    CHECK_ERROR(GL_INVALID_OPERATION);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    renderbufferFramebuffer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RGBA8, 4);
    glReadnPixels(0, 0, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, 256, o.data());
    CHECK_ERROR(GL_INVALID_OPERATION);
}

TEST(framebuffer_texture_targets) {
    GLuint fb, cube, vol;
    GLint v = -1;
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    cube = nearestTexture(GL_TEXTURE_CUBE_MAP);
    for (int i = 0; i < 6; i++) glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP, cube, 0);
    CHECK_ERROR(GL_INVALID_OPERATION);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_NEGATIVE_Y, cube, 0);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER, &v);
    CHECK_EQ(v, 0);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE, &v);
    CHECK_EQ(v, GL_TEXTURE_CUBE_MAP_NEGATIVE_Y);
    CHECK_GL();
    vol = nearestTexture(GL_TEXTURE_3D);
    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 8, 8, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_3D, vol, 0);
    CHECK_ERROR(GL_INVALID_OPERATION);
    glFramebufferTexture3D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_3D, vol, 0, -1);
    CHECK_ERROR(GL_INVALID_VALUE);
}

TEST(indexed_queries_out_of_range) {
    GLint v[4], n = 0;
    GLboolean b[4];
    for (GLuint i : {8u, 1000000u, 0x7fffffffu, 0xffffffffu}) {
        glGetIntegeri_v(GL_BLEND_SRC_RGB, i, v);
        CHECK_ERROR(GL_INVALID_VALUE);
        glGetBooleani_v(GL_COLOR_WRITEMASK, i, b);
        CHECK_ERROR(GL_INVALID_VALUE);
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, i, v);
        CHECK_ERROR(GL_INVALID_VALUE);
    }
    glGetIntegerv(GL_NUM_COMPRESSED_TEXTURE_FORMATS, &n);
    CHECK(n >= 18);
    std::vector<GLint> formats(n);
    glGetIntegerv(GL_COMPRESSED_TEXTURE_FORMATS, formats.data());
    for (GLint f : formats) {
        nearestTexture(GL_TEXTURE_2D);
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, f, 0, 0, 0, 0, nullptr);
    }
    CHECK_GL();
}

// Timestamps exceed 32 bits after a few seconds of uptime: the result is clamped, not cut off.
TEST(query_result_clamped) {
    GLuint q, u = 0;
    GLuint64 v = 0;
    GLint i = 0;
    glGenQueries(1, &q);
    glQueryCounter(q, GL_TIMESTAMP);
    glGetQueryObjectui64v(q, GL_QUERY_RESULT, &v);
    glGetQueryObjectuiv(q, GL_QUERY_RESULT, &u);
    glGetQueryObjectiv(q, GL_QUERY_RESULT, &i);
    CHECK(v <= 0xffffffffull || u == 0xffffffffu);
    CHECK(v <= 0x7fffffffull || i == 0x7fffffff);
}

// A fence deleted by one context while another waits for it.
TEST(fence_deleted_while_waited_for) {
    EGLDisplay dpy = eglGetCurrentDisplay();
    EGLContext ctx = eglGetCurrentContext();
    EGLint id = 0, n = 0;
    eglQueryContext(dpy, ctx, EGL_CONFIG_ID, &id);
    EGLint cfgAttr[] = {EGL_CONFIG_ID, id, EGL_NONE}, ctxAttr[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_NONE};
    EGLConfig cfg;
    eglChooseConfig(dpy, cfgAttr, &cfg, 1, &n);
    EGLContext other = eglCreateContext(dpy, cfg, ctx, ctxAttr);
    const char* src = "#version 430\nlayout(local_size_x=64) in;\nlayout(std430, binding=0) buffer B { float f[]; };\n"
                      "void main() { float a = f[gl_LocalInvocationIndex]; for (int i = 0; i < 5000000; i++) a = sin(a + 1.0); f[gl_LocalInvocationIndex] = a; }";
    GLuint sh = glCreateShader(GL_COMPUTE_SHADER), p = glCreateProgram(), b;
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    glAttachShader(p, sh);
    glLinkProgram(p);
    glUseProgram(p);
    glGenBuffers(1, &b);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 256, nullptr, GL_DYNAMIC_COPY);
    glDispatchCompute(1, 1, 1);
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();
    std::atomic<bool> waiting{false};
    GLenum result = 0;
    std::thread th([&] {
        eglBindAPI(EGL_OPENGL_API);
        eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, other);
        waiting = true;
        result = glClientWaitSync(s, 0, 10000000000ull);
        eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    });
    while (!waiting) usleep(100);
    usleep(10000);
    glDeleteSync(s);
    th.join();
    CHECK(result == GL_CONDITION_SATISFIED || result == GL_ALREADY_SIGNALED);
    eglDestroyContext(dpy, other);
}

// RGB32 buffer textures are expanded to four channels for Metal. Reuse the
// same view across changes that do not replace the underlying GL buffer.
TEST(texture_buffer_rgb32_updates) {
    GLuint vao, t, b, src;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glCreateBuffers(1, &b);
    const float red[3] = {1, 0, 0}, green[3] = {0, 1, 0};
    const auto flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    glNamedBufferStorage(b, sizeof red, red, flags);
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_BUFFER, t);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, b);
    GLuint p = compileProgram("#version 330\nvoid main() { gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1); }",
                              "#version 330\nuniform samplerBuffer s; out vec4 c; void main() { c = texelFetch(s, 0); }");
    glUseProgram(p);
    auto* ptr = glMapNamedBufferRange(b, 0, sizeof red, flags);
    CHECK(ptr);
    if (!ptr) return;
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(0, 0, 255, 0, 0, 255);
    memcpy(ptr, green, sizeof green);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(0, 0, 0, 255, 0, 255);
    glUnmapNamedBuffer(b);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(0, 0, 0, 255, 0, 255);

    glCreateTextures(GL_TEXTURE_2D, 1, &src);
    glTextureStorage2D(src, 1, GL_RGBA32F, 1, 1);
    glTextureSubImage2D(src, 0, 0, 0, 1, 1, GL_RGB, GL_FLOAT, red);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, b);
    glGetTextureImage(src, 0, GL_RGB, GL_FLOAT, sizeof red, nullptr);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_PIXEL(0, 0, 255, 0, 0, 255);
    glDeleteTextures(1, &t);
    glDeleteTextures(1, &src);
    glDeleteBuffers(1, &b);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    CHECK_GL();
}

TEST(cube_map_unpack_is_atomic) {
    GLuint t, b;
    glCreateTextures(GL_TEXTURE_CUBE_MAP, 1, &t);
    glTextureStorage2D(t, 1, GL_RGBA8, 2, 2);
    auto initial = solid(24, 1, 2, 3, 4);
    auto update = solid(8, 9, 9, 9, 9);
    glTextureSubImage3D(t, 0, 0, 0, 0, 2, 2, 6, GL_RGBA, GL_UNSIGNED_BYTE, initial.data());
    glGenBuffers(1, &b);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, update.size(), update.data(), GL_STATIC_DRAW);
    glPixelStorei(GL_UNPACK_SKIP_IMAGES, 1);
    glTextureSubImage3D(t, 0, 0, 0, 0, 2, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    CHECK_ERROR(GL_INVALID_OPERATION);
    Bytes out(initial.size());
    glGetTextureImage(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, out.size(), out.data());
    CHECK(out == initial);

    // Include both an offset and a skipped image. The last face ends
    // exactly at the end of the buffer.
    update = solid(13, 9, 8, 7, 6);
    memset(update.data(), 0, 20);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, update.size(), update.data(), GL_STATIC_DRAW);
    glTextureSubImage3D(t, 0, 0, 0, 2, 2, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, (void*)4);
    glGetTextureImage(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, out.size(), out.data());
    memcpy(initial.data() + 32, update.data() + 20, 32);
    CHECK(out == initial);
    glPixelStorei(GL_UNPACK_SKIP_IMAGES, 0);
    CHECK_GL();
    glDeleteTextures(1, &t);
    glDeleteBuffers(1, &b);
    CHECK_GL();
}

TEST(texture_unpack_redefinition_errors) {
    GLuint t, b;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenBuffers(1, &b);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, 8, nullptr, GL_STATIC_DRAW);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    CHECK_ERROR(GL_INVALID_OPERATION);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 4, 4, 0, 16, nullptr);
    CHECK_ERROR(GL_INVALID_OPERATION);
    GLint w = 0;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ(w, 1);
    glDeleteBuffers(1, &b);
    glDeleteTextures(1, &t);
    CHECK_GL();
}
