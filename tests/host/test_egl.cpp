// EGL objects: lifetime across threads, syncs, context versions.
#include <atomic>
#include <chrono>
#include <thread>
#include "harness.h"

static EGLDisplay display() { return eglGetDisplay(EGL_DEFAULT_DISPLAY); }
static EGLConfig config() {
    EGLint attr[] = {EGL_RED_SIZE, 8, EGL_NONE}, n;
    EGLConfig c = nullptr;
    eglChooseConfig(display(), attr, &c, 1, &n);
    return c;
}
static EGLContext makeContext(int major = 4, int minor = 6) {
    EGLint attr[] = {EGL_CONTEXT_MAJOR_VERSION, major, EGL_CONTEXT_MINOR_VERSION, minor, EGL_NONE};
    return eglCreateContext(display(), config(), EGL_NO_CONTEXT, attr);
}
static EGLSurface makePbuffer() {
    EGLint attr[] = {EGL_WIDTH, 8, EGL_HEIGHT, 8, EGL_NONE};
    return eglCreatePbufferSurface(display(), config(), attr);
}

// A context destroyed by one thread stays usable on the thread it is current on, until that one releases it.
TEST(egl_destroy_context_current_elsewhere) {
    EGLContext c = makeContext();
    EGLSurface p = makePbuffer();
    std::atomic<int> step{0};
    uint8_t px[4] = {};
    std::thread t([&] {
        eglBindAPI(EGL_OPENGL_API);
        eglMakeCurrent(display(), p, p, c);
        step = 1;
        while (step != 2) std::this_thread::yield();
        glClearColor(0, 1, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    });
    while (step != 1) std::this_thread::yield();
    CHECK(eglDestroyContext(display(), c));
    CHECK(eglDestroySurface(display(), p));
    step = 2;
    t.join();
    CHECK_EQ((int)px[1], 255);
    CHECK(!eglDestroyContext(display(), c));
    CHECK_EQ(eglGetError(), EGL_BAD_CONTEXT);
}

TEST(egl_destroy_current_surface) {
    EGLContext me = eglGetCurrentContext();
    EGLSurface before = eglGetCurrentSurface(EGL_DRAW), p = makePbuffer();
    CHECK(eglMakeCurrent(display(), p, p, me));
    CHECK(eglDestroySurface(display(), p));
    EGLint v = 0;
    CHECK(eglQueryContext(display(), me, EGL_RENDER_BUFFER, &v));
    CHECK_EQ(v, EGL_SINGLE_BUFFER);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK_PIXEL(1, 1, 255, 0, 0, 255);
    CHECK(eglMakeCurrent(display(), before, before, me));
    CHECK(!eglDestroySurface(display(), p));
    eglGetError();
}

// A thread that ends without releasing its context doesn't keep it.
TEST(egl_thread_exit_releases_context) {
    EGLContext c = makeContext(), me = eglGetCurrentContext();
    EGLSurface before = eglGetCurrentSurface(EGL_DRAW);
    std::thread([&] {
        eglBindAPI(EGL_OPENGL_API);
        eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, c);
    }).join();
    CHECK(eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, c));
    CHECK(eglMakeCurrent(display(), before, before, me));
    eglDestroyContext(display(), c);
}

TEST(egl_surfaces_created_on_many_threads) {
    EGLSurface me = eglGetCurrentSurface(EGL_DRAW);
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    for (int k = 0; k < 3; k++)
        threads.emplace_back([&] {
            while (!stop) {
                EGLSurface s[8];
                for (auto& x : s) x = makePbuffer();
                for (auto& x : s) eglDestroySurface(display(), x);
            }
        });
    int bad = 0;
    for (int i = 0; i < 200000; i++) {
        EGLint w = 0;
        if (!eglQuerySurface(display(), me, EGL_WIDTH, &w) || w != 64) bad++;
    }
    stop = true;
    for (auto& t : threads) t.join();
    CHECK_EQ(bad, 0);
}

// Finite timeouts of eglClientWaitSync and glClientWaitSync.
TEST(sync_wait_timeouts) {
    const char* src = "#version 430\nlayout(local_size_x=64) in;\nlayout(std430, binding=0) buffer B { float f[]; };\n"
                      "void main() { float a = f[gl_LocalInvocationIndex]; for (int i = 0; i < 20000000; i++) a = sin(a + 1.0); f[gl_LocalInvocationIndex] = a; }";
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
    glFinish();  // compiled
    auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t0 = now();
    glDispatchCompute(1, 1, 1);
    glFinish();
    double full = now() - t0;
    glDispatchCompute(1, 1, 1);
    EGLSync e = eglCreateSync(display(), EGL_SYNC_FENCE, nullptr);
    GLsync g = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    EGLint er = eglClientWaitSync(display(), e, 0, 1000);
    GLenum gr = glClientWaitSync(g, 0, 1000);
    if (full > 20) {  // milliseconds: the GPU can't have finished
        CHECK_EQ(er, EGL_TIMEOUT_EXPIRED);
        CHECK_EQ(gr, (GLenum)GL_TIMEOUT_EXPIRED);
    }
    CHECK_EQ(eglClientWaitSync(display(), e, 0, EGL_FOREVER), EGL_CONDITION_SATISFIED);
    CHECK(glClientWaitSync(g, GL_SYNC_FLUSH_COMMANDS_BIT, 10000000000ull) != GL_TIMEOUT_EXPIRED);
    eglDestroySync(display(), e);
    glDeleteSync(g);
    CHECK_GL();
}

TEST(egl_context_versions) {
    for (auto [major, minor] : {std::pair{3, 4}, {4, 7}, {5, 0}}) {
        CHECK(makeContext(major, minor) == EGL_NO_CONTEXT);
        CHECK_EQ(eglGetError(), EGL_BAD_MATCH);
    }
}

// Resident handles in a second context keep the underlying objects and table
// slots alive after the original context deletes both GL names.
TEST(bindless_shared_context_lifetime) {
    EGLContext owner = eglGetCurrentContext();
    EGLSurface surface = eglGetCurrentSurface(EGL_DRAW);
    EGLint attrs[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_NONE};
    EGLContext peer = eglCreateContext(display(), config(), owner, attrs);
    CHECK(peer != EGL_NO_CONTEXT);
    if (peer == EGL_NO_CONTEXT) return;
    GLuint tex, sampler;
    glCreateTextures(GL_TEXTURE_2D, 1, &tex);
    glTextureStorage2D(tex, 1, GL_RGBA8, 1, 1);
    glGenSamplers(1, &sampler);
    auto h = glGetTextureSamplerHandleARB(tex, sampler);
    glMakeTextureHandleResidentARB(h);
    CHECK_GL();
    CHECK(eglMakeCurrent(display(), surface, surface, peer));
    CHECK(!glIsTextureHandleResidentARB(h));
    glMakeTextureHandleResidentARB(h);
    CHECK_GL();
    CHECK(eglMakeCurrent(display(), surface, surface, owner));
    glDeleteSamplers(1, &sampler);
    CHECK(glIsTextureHandleResidentARB(h));
    glDeleteTextures(1, &tex);
    CHECK(!glIsTextureHandleResidentARB(h));
    CHECK_GL();
    // The peer still holds the handle. It can be made resident again by token.
    glMakeTextureHandleResidentARB(h);
    CHECK(glIsTextureHandleResidentARB(h));
    glMakeTextureHandleNonResidentARB(h);
    CHECK_GL();
    glCreateTextures(GL_TEXTURE_2D, 1, &tex);
    glTextureStorage2D(tex, 1, GL_RGBA8, 1, 1);
    auto replacement = glGetTextureHandleARB(tex);
    CHECK(replacement && uint32_t(replacement) != uint32_t(h));
    CHECK(eglMakeCurrent(display(), surface, surface, peer));
    CHECK(glIsTextureHandleResidentARB(h));
    glMakeTextureHandleNonResidentARB(h);
    CHECK_GL();
    CHECK(!glIsTextureHandleResidentARB(h));
    CHECK_EQ(glGetError(), GL_INVALID_OPERATION);
    CHECK(eglMakeCurrent(display(), surface, surface, owner));
    glDeleteTextures(1, &tex);
    CHECK(eglDestroyContext(display(), peer));
    CHECK_GL();
}

// A newer serial finishing on a second context does not retire pipelines
// referenced by the first context's still-open Metal command buffer.
TEST(egl_delete_program_before_older_submission) {
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    const char* vs = "#version 330\nvoid main() { gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1); }";
    GLuint red = compileProgram(vs, "#version 330\nout vec4 c; void main() { c = vec4(1,0,0,1); }");
    GLuint green = compileProgram(vs, "#version 330\nout vec4 c; void main() { c = vec4(0,1,0,1); }");
    glUseProgram(red);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    std::thread([] {
        eglBindAPI(EGL_OPENGL_API);
        EGLContext peer = makeContext();
        EGLSurface surface = makePbuffer();
        CHECK(eglMakeCurrent(display(), surface, surface, peer));
        glClear(GL_COLOR_BUFFER_BIT);
        glFinish();
        eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroySurface(display(), surface);
        eglDestroyContext(display(), peer);
    }).join();
    glUseProgram(green);
    glEnable(GL_SCISSOR_TEST);
    glScissor(32, 0, 32, 64);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDeleteProgram(red);
    glUseProgram(0);
    glDeleteProgram(green);
    glDeleteVertexArrays(1, &vao);
    glFlush();
    glFinish();
    CHECK_PIXEL(16, 32, 255, 0, 0, 255);
    CHECK_PIXEL(48, 32, 0, 255, 0, 255);
}

TEST(egl_switch_preserves_deferred_clear) {
    auto ctx = eglGetCurrentContext();
    auto original = eglGetCurrentSurface(EGL_DRAW);
    auto second = makePbuffer();
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK(eglMakeCurrent(display(), second, second, ctx));
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK(eglMakeCurrent(display(), original, original, ctx));
    CHECK_PIXEL(0, 0, 255, 0, 0, 255);
    CHECK(eglMakeCurrent(display(), original, second, ctx));
    CHECK_PIXEL(0, 0, 0, 255, 0, 255);
    CHECK(eglMakeCurrent(display(), original, original, ctx));
    CHECK(eglDestroySurface(display(), second));
}

TEST(egl_surface_exclusive_across_threads) {
    auto ctx = eglGetCurrentContext();
    auto original = eglGetCurrentSurface(EGL_DRAW);
    auto second = makePbuffer();
    CHECK(eglMakeCurrent(display(), original, second, ctx));
    auto peer = makeContext();
    auto spare = makePbuffer();
    std::thread([&] {
        eglBindAPI(EGL_OPENGL_API);
        CHECK(eglMakeCurrent(display(), spare, spare, peer));
        CHECK(!eglMakeCurrent(display(), second, spare, peer));
        CHECK_EQ(eglGetError(), EGL_BAD_ACCESS);
        CHECK(!eglMakeCurrent(display(), spare, original, peer));
        CHECK_EQ(eglGetError(), EGL_BAD_ACCESS);
        CHECK_EQ(eglGetCurrentSurface(EGL_DRAW), spare);
        CHECK_EQ(eglGetCurrentSurface(EGL_READ), spare);
        glClearColor(0, 0, 1, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        // Exiting the thread releases the surface and submits its pending clear.
    }).join();
    CHECK(!eglMakeCurrent(display(), spare, EGL_NO_SURFACE, ctx));
    CHECK_EQ(eglGetError(), EGL_BAD_MATCH);
    CHECK(eglMakeCurrent(display(), spare, spare, ctx));
    CHECK_PIXEL(0, 0, 0, 0, 255, 255);
    CHECK(eglMakeCurrent(display(), original, original, ctx));
    CHECK(eglDestroySurface(display(), second));
    CHECK(eglDestroySurface(display(), spare));
    CHECK(eglDestroyContext(display(), peer));
}

TEST(egl_fence_handles_and_errors) {
    const EGLAttrib invalid[] = {EGL_SYNC_STATUS, EGL_SIGNALED, EGL_NONE};
    CHECK(eglCreateSync(display(), EGL_SYNC_FENCE, invalid) == EGL_NO_SYNC);
    CHECK_EQ(eglGetError(), EGL_BAD_ATTRIBUTE);
    EGLSync fence = eglCreateSync(display(), EGL_SYNC_FENCE, nullptr);
    CHECK(fence != EGL_NO_SYNC);
    EGLAttrib type = 0;
    CHECK(eglGetSyncAttrib(display(), fence, EGL_SYNC_TYPE, &type));
    CHECK_EQ(type, EGL_SYNC_FENCE);
    CHECK_EQ(eglClientWaitSync(display(), fence, 2, 0), EGL_FALSE);
    CHECK_EQ(eglGetError(), EGL_BAD_PARAMETER);
    CHECK(!eglWaitSync(display(), fence, 1));
    CHECK_EQ(eglGetError(), EGL_BAD_PARAMETER);
    CHECK(eglWaitSync(display(), fence, 0));
    CHECK(eglDestroySync(display(), fence));
    CHECK(!eglGetSyncAttrib(display(), fence, EGL_SYNC_TYPE, &type));
    CHECK_EQ(eglGetError(), EGL_BAD_PARAMETER);
    CHECK(!eglDestroySync(display(), fence));
    CHECK_EQ(eglGetError(), EGL_BAD_PARAMETER);
}

// Both contexts may populate a program's variant and pipeline caches on
// first use. They have different VAOs, argument buffers and render targets.
TEST(egl_shared_program_first_draw) {
    EGLContext peer = eglCreateContext(display(), config(), eglGetCurrentContext(), nullptr);
    EGLSurface surface = makePbuffer();
    CHECK(peer != EGL_NO_CONTEXT && surface != EGL_NO_SURFACE);
    if (!peer || !surface) return;
    GLuint p = compileProgram(
        "#version 330\nlayout(location=1) in vec4 a; out vec4 v; void main() { v = a; "
        "gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1); }",
        "#version 330\nin vec4 v; out vec4 c; void main() { c = v; }");
    std::atomic<int> ready{0};
    auto draw = [&](bool red, uint8_t* pixel) {
        GLuint vao;
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glVertexAttrib4f(1, red, !red, 0, 1);
        glUseProgram(p);
        ++ready;
        while (ready.load() < 2) std::this_thread::yield();
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
        glUseProgram(0);
        glDeleteVertexArrays(1, &vao);
    };
    uint8_t a[4] = {}, b[4] = {};
    std::thread other([&] {
        eglBindAPI(EGL_OPENGL_API);
        if (eglMakeCurrent(display(), surface, surface, peer)) {
            draw(false, b);
            eglMakeCurrent(display(), EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        } else ++ready;
    });
    draw(true, a);
    other.join();
    CHECK(a[0] == 255 && a[1] == 0);
    CHECK(b[0] == 0 && b[1] == 255);
    glDeleteProgram(p);
    CHECK_GL();
    CHECK(eglDestroySurface(display(), surface));
    CHECK(eglDestroyContext(display(), peer));
}

TEST(gl_fence_query_and_server_wait) {
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    auto fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    GLsizei length = -1;
    GLint v = -1;
    glGetSynciv(fence, GL_SYNC_STATUS, -1, &length, &v);
    CHECK_EQ(glGetError(), GL_INVALID_VALUE);
    glGetSynciv(fence, GL_SYNC_STATUS, 0, &length, &v);
    CHECK_EQ(length, 0);
    CHECK_EQ(v, -1);
    glGetSynciv(fence, GL_NONE, 0, &length, &v);
    CHECK_EQ(glGetError(), GL_INVALID_ENUM);
    glWaitSync(fence, 0, GL_TIMEOUT_IGNORED);
    glFinish();
    glGetSynciv(fence, GL_SYNC_STATUS, 1, &length, &v);
    CHECK_EQ(length, 1);
    CHECK_EQ(v, GL_SIGNALED);
    glDeleteSync(fence);
    CHECK_PIXEL(0, 0, 0, 255, 0, 255);
    CHECK_GL();
}
