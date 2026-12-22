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
