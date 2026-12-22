// Buffer objects: argument checks, mapping, multi-bind, sharing between contexts.
#include <atomic>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>
#include "harness.h"

// Contexts of a share group on different threads: one creates and deletes buffers while the other looks names up.
TEST(buffer_names_shared_between_threads) {
    EGLDisplay dpy = eglGetCurrentDisplay();
    EGLContext mainCtx = eglGetCurrentContext();
    EGLint id = 0, n = 0;
    eglQueryContext(dpy, mainCtx, EGL_CONFIG_ID, &id);
    EGLint cfgAttr[] = {EGL_CONFIG_ID, id, EGL_NONE};
    EGLConfig cfg;
    eglChooseConfig(dpy, cfgAttr, &cfg, 1, &n);
    EGLint ctxAttr[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_NONE};
    EGLContext other = eglCreateContext(dpy, cfg, mainCtx, ctxAttr);
    CHECK(other != EGL_NO_CONTEXT);
    GLuint keep;
    glCreateBuffers(1, &keep);
    glNamedBufferData(keep, 16, nullptr, GL_DYNAMIC_DRAW);
    std::atomic<bool> stop{false};
    std::thread t([&] {
        eglBindAPI(EGL_OPENGL_API);
        eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, other);
        for (int round = 0; round < 40; round++) {
            std::vector<GLuint> b(4000);
            glCreateBuffers((GLsizei)b.size(), b.data());
            glDeleteBuffers((GLsizei)b.size(), b.data());
        }
        stop = true;
        eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    });
    long missing = 0;
    while (!stop) {
        if (!glIsBuffer(keep)) missing++;
        GLint size = 0;
        glGetNamedBufferParameteriv(keep, GL_BUFFER_SIZE, &size);
        if (size != 16) missing++;
    }
    t.join();
    CHECK_EQ(missing, 0L);
    while (glGetError()) {}
    glDeleteBuffers(1, &keep);
    eglDestroyContext(dpy, other);
}

// offset + size must not wrap around: a huge offset is out of range for every command.
TEST(buffer_range_overflow) {
    const GLintptr huge = std::numeric_limits<GLintptr>::max() - 4;
    GLuint b[2];
    glCreateBuffers(2, b);
    uint32_t data[16] = {};
    glNamedBufferData(b[0], sizeof data, data, GL_DYNAMIC_DRAW);
    glNamedBufferData(b[1], sizeof data, data, GL_DYNAMIC_DRAW);
    CHECK_GL();
    CHECK(glMapNamedBufferRange(b[0], huge, 16, GL_MAP_WRITE_BIT) == nullptr);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    glInvalidateBufferSubData(b[0], huge, 16);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    if (g_failures) return;  // the commands below would write out of bounds
    glNamedBufferSubData(b[0], huge, 16, data);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    glGetNamedBufferSubData(b[0], huge, 16, data);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    glCopyNamedBufferSubData(b[0], b[1], huge, 0, 16);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    glCopyNamedBufferSubData(b[0], b[1], 0, huge, 16);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    glClearNamedBufferSubData(b[0], GL_R8, huge, 16, GL_RED, GL_UNSIGNED_BYTE, nullptr);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    CHECK(glMapNamedBufferRange(b[0], 0, 64, GL_MAP_WRITE_BIT | GL_MAP_FLUSH_EXPLICIT_BIT) != nullptr);
    glFlushMappedNamedBufferRange(b[0], huge, 16);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_VALUE);
    glUnmapNamedBuffer(b[0]);
    glDeleteBuffers(2, b);
}

// Makes the GPU use `b` in a command buffer that isn't submitted yet (`scratch` needs a pending GPU write: the copy
// happens on the CPU otherwise).
static void keepBusy(GLuint b, GLuint scratch) { glCopyNamedBufferSubData(b, scratch, 0, 0, 16); }

// glBufferData unmaps the buffer; what the application wrote to the old mapping must not come back.
TEST(buffer_data_discards_mapping) {
    std::vector<uint32_t> ones(1024, 1u), twos(1024, 2u);
    GLuint b, scratch;
    glCreateBuffers(1, &b);
    glCreateBuffers(1, &scratch);
    glNamedBufferData(b, 4096, ones.data(), GL_DYNAMIC_DRAW);
    glNamedBufferData(scratch, 16, nullptr, GL_DYNAMIC_DRAW);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, scratch);
    glReadPixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);  // scratch: pending GPU write
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    keepBusy(b, scratch);
    uint32_t* p = (uint32_t*)glMapNamedBufferRange(b, 0, 4096, GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT);
    CHECK(p != nullptr);
    for (int i = 0; i < 1024; i++) p[i] = 7;
    glNamedBufferData(b, 4096, twos.data(), GL_DYNAMIC_DRAW);
    GLint mapped = 1, len = 1;
    glGetNamedBufferParameteriv(b, GL_BUFFER_MAPPED, &mapped);
    glGetNamedBufferParameteriv(b, GL_BUFFER_MAP_LENGTH, &len);
    CHECK_EQ(mapped, 0);
    CHECK_EQ(len, 0);
    p = (uint32_t*)glMapNamedBufferRange(b, 0, 4, GL_MAP_WRITE_BIT);
    *p = 3;
    glUnmapNamedBuffer(b);
    uint32_t out[2] = {};
    glGetNamedBufferSubData(b, 0, 8, out);
    CHECK_EQ(out[0], 3u);
    CHECK_EQ(out[1], 2u);
    CHECK_GL();
    // glBufferStorage on a mapped mutable buffer unmaps it as well
    CHECK(glMapNamedBufferRange(b, 0, 4, GL_MAP_WRITE_BIT) != nullptr);
    glNamedBufferStorage(b, 64, nullptr, GL_MAP_WRITE_BIT);
    glGetNamedBufferParameteriv(b, GL_BUFFER_MAPPED, &mapped);
    CHECK_EQ(mapped, 0);
    CHECK_GL();
    glDeleteBuffers(1, &b);
    glDeleteBuffers(1, &scratch);
}

// Another range of a buffer may be updated while part of it is mapped: the mapping has to stay with the buffer.
TEST(buffer_subdata_while_mapped_unsynchronized) {
    std::vector<uint32_t> ones(1024, 1u);
    GLuint b, scratch;
    glCreateBuffers(1, &b);
    glCreateBuffers(1, &scratch);
    glNamedBufferData(b, 4096, ones.data(), GL_DYNAMIC_DRAW);
    glNamedBufferData(scratch, 16, nullptr, GL_DYNAMIC_DRAW);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, scratch);
    glReadPixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    keepBusy(b, scratch);
    uint32_t* p = (uint32_t*)glMapNamedBufferRange(b, 0, 16, GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT);
    CHECK(p != nullptr);
    uint32_t five = 5;
    glNamedBufferSubData(b, 1024, 4, &five);
    p[1] = 9;
    glUnmapNamedBuffer(b);
    CHECK_GL();
    uint32_t v = 0;
    glGetNamedBufferSubData(b, 4, 4, &v);
    CHECK_EQ(v, 9u);
    glGetNamedBufferSubData(b, 1024, 4, &v);
    CHECK_EQ(v, 5u);
    glDeleteBuffers(1, &b);
    glDeleteBuffers(1, &scratch);
}

// GL 4.6 §6.2: glBufferData storage has the flags MAP_READ | MAP_WRITE | DYNAMIC_STORAGE, so it can't be mapped
// persistently.
TEST(buffer_mutable_storage_flags) {
    GLuint b;
    glCreateBuffers(1, &b);
    GLint flags = -1;
    glGetNamedBufferParameteriv(b, GL_BUFFER_STORAGE_FLAGS, &flags);
    CHECK_EQ(flags, 0);
    glNamedBufferData(b, 64, nullptr, GL_STATIC_DRAW);
    glGetNamedBufferParameteriv(b, GL_BUFFER_STORAGE_FLAGS, &flags);
    CHECK_EQ(flags, GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_DYNAMIC_STORAGE_BIT);
    CHECK(glMapNamedBufferRange(b, 0, 64, GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT) == nullptr);
    CHECK_EQ(glGetError(), (GLenum)GL_INVALID_OPERATION);
    glDeleteBuffers(1, &b);
}

// ARB_multi_bind: unlike glBindBufferBase / Range, the general binding point keeps its buffer.
TEST(multi_bind_keeps_general_binding) {
    GLuint b[3];
    glCreateBuffers(3, b);
    for (GLuint x : b) glNamedBufferData(x, 256, nullptr, GL_STATIC_DRAW);
    glBindBuffer(GL_UNIFORM_BUFFER, b[0]);
    glBindBuffersBase(GL_UNIFORM_BUFFER, 0, 2, b + 1);
    GLint bound = 0;
    glGetIntegerv(GL_UNIFORM_BUFFER_BINDING, &bound);
    CHECK_EQ(bound, (GLint)b[0]);
    GLintptr off[2] = {0, 0};
    GLsizeiptr size[2] = {64, 64};
    glBindBuffersRange(GL_UNIFORM_BUFFER, 0, 2, b + 1, off, size);
    glGetIntegerv(GL_UNIFORM_BUFFER_BINDING, &bound);
    CHECK_EQ(bound, (GLint)b[0]);
    glGetIntegeri_v(GL_UNIFORM_BUFFER_BINDING, 1, &bound);
    CHECK_EQ(bound, (GLint)b[2]);
    glBindBuffersBase(GL_UNIFORM_BUFFER, 0, 2, nullptr);
    glGetIntegerv(GL_UNIFORM_BUFFER_BINDING, &bound);
    CHECK_EQ(bound, (GLint)b[0]);
    CHECK_GL();
    glDeleteBuffers(3, b);
}
