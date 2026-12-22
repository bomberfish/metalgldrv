// Display lists and the client arrays they capture (compatibility profile).
#include "harness.h"
#include <cstring>

#define CHECK_ERROR(e) CHECK_EQ(glGetError(), (GLenum)(e))

static void black() {
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
}
static void checkCurrentColor(float r, float g, float b) {
    float c[4];
    glGetFloatv(GL_CURRENT_COLOR, c);
    CHECK_EQ(c[0], r);
    CHECK_EQ(c[1], g);
    CHECK_EQ(c[2], b);
}
static GLint getInt(GLenum pname) {
    GLint v[4] = {-1};
    glGetIntegerv(pname, v);
    return v[0];
}
static const float kQuad[] = {-1, -1, 1, -1, -1, 1, 1, 1};

// Lists hold the values pointer arguments had when they were compiled.
TEST(list_pointer_arguments) {
    black();
    float c[3] = {0, 1, 0}, v[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    glNewList(1, GL_COMPILE);
    glColor3fv(c);
    glBegin(GL_QUADS);
    for (auto& p : v) glVertex2fv(p);
    glEnd();
    glEndList();
    memset(c, 0, sizeof c);
    memset(v, 0, sizeof v);
    glCallList(1);
    checkCurrentColor(0, 1, 0);
    CHECK_PIXEL(32, 32, 0, 255, 0, 255);
    CHECK_GL();
}

TEST(list_call_lists) {
    glNewList(1, GL_COMPILE);
    glColor3f(1, 0, 0);
    glEndList();
    glNewList(2, GL_COMPILE);
    glColor3f(0, 1, 0);
    glEndList();
    glNewList(258, GL_COMPILE);
    glColor3f(0, 0, 1);
    glEndList();
    const GLubyte both[] = {1, 2}, wide[] = {1, 2};
    glNewList(3, GL_COMPILE);
    glCallLists(2, GL_UNSIGNED_BYTE, both);
    glEndList();
    glColor3f(1, 1, 1);
    glCallList(3);
    checkCurrentColor(0, 1, 0);
    glCallLists(1, GL_2_BYTES, wide);
    checkCurrentColor(0, 0, 1);
    CHECK_GL();
    glCallLists(-1, GL_UNSIGNED_BYTE, both);
    CHECK_ERROR(GL_INVALID_VALUE);
    // The list base applies when the list is executed.
    glNewList(4, GL_COMPILE);
    glCallLists(1, GL_UNSIGNED_BYTE, both);
    glEndList();
    glListBase(1);
    glCallList(4);
    glListBase(0);
    checkCurrentColor(0, 1, 0);
}

// State commands are compiled like the immediate mode ones, not executed.
TEST(list_state_commands) {
    black();
    GLuint t;
    glGenTextures(1, &t);
    GLuint prog = compileProgram("#version 120\nvoid main() { gl_Position = gl_Vertex; }\n",
                                 "#version 120\nuniform vec4 c;\nvoid main() { gl_FragColor = c; }\n");
    glNewList(1, GL_COMPILE);
    glEnable(GL_BLEND);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glBlendFunc(GL_ONE, GL_ONE);
    glDepthFunc(GL_GREATER);
    glStencilFunc(GL_EQUAL, 3, 7);
    glFogf(GL_FOG_DENSITY, 0.25f);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glPointSize(5);
    glEndList();
    glNewList(2, GL_COMPILE);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEndList();
    glNewList(3, GL_COMPILE);
    glUseProgram(prog);
    float green[4] = {0, 1, 0, 1};
    glUniform4fv(glGetUniformLocation(prog, "c"), 1, green);
    glRectf(-1, -1, 1, 1);
    glUseProgram(0);
    glEndList();
    memset(green, 0, sizeof green);
    CHECK(!glIsEnabled(GL_BLEND));
    CHECK_EQ(getInt(GL_TEXTURE_BINDING_2D), 0);
    CHECK_EQ(getInt(GL_DEPTH_FUNC), GL_LESS);
    float f;
    glGetFloatv(GL_FOG_DENSITY, &f);
    CHECK_EQ(f, 1.0f);
    CHECK_PIXEL(5, 5, 0, 0, 0, 255);
    glCallList(1);
    CHECK(glIsEnabled(GL_BLEND) && glIsEnabled(GL_TEXTURE_2D));
    CHECK_EQ(getInt(GL_TEXTURE_BINDING_2D), (GLint)t);
    CHECK_EQ(getInt(GL_BLEND_DST), GL_ONE);
    CHECK_EQ(getInt(GL_DEPTH_FUNC), GL_GREATER);
    CHECK_EQ(getInt(GL_STENCIL_REF), 3);
    CHECK_EQ(getInt(GL_STENCIL_BACK_REF), 3);
    CHECK_EQ(getInt(GL_POINT_SIZE), 5);
    glGetFloatv(GL_FOG_DENSITY, &f);
    CHECK_EQ(f, 0.25f);
    GLint v;
    glGetTexEnviv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, &v);
    CHECK_EQ(v, GL_REPLACE);
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &v);
    CHECK_EQ(v, GL_NEAREST);
    glDisable(GL_BLEND);
    glCallList(2);
    CHECK_PIXEL(5, 5, 255, 0, 0, 255);
    glCallList(3);
    CHECK_PIXEL(5, 5, 0, 255, 0, 255);
    CHECK_GL();
}

// GL_COMPILE_AND_EXECUTE: a command made of others is in the list once.
TEST(list_compile_and_execute_once) {
    glNewList(1, GL_COMPILE_AND_EXECUTE);
    glTranslatef(1, 0, 0);
    glPointParameteri(GL_POINT_SIZE_MIN, 2);
    glPushAttrib(GL_ENABLE_BIT);
    glEnable(GL_BLEND);
    glPopAttrib();
    glEndList();
    CHECK(!glIsEnabled(GL_BLEND));
    glNewList(2, GL_COMPILE_AND_EXECUTE);
    glCallList(1);
    glEndList();
    float m[16];
    glGetFloatv(GL_MODELVIEW_MATRIX, m);
    CHECK_EQ(m[12], 2.0f);
    glCallList(2);
    glGetFloatv(GL_MODELVIEW_MATRIX, m);
    CHECK_EQ(m[12], 3.0f);
    CHECK_EQ(getInt(GL_ATTRIB_STACK_DEPTH), 0);
    CHECK_GL();
}

// Array draws read the arrays when the list is compiled.
TEST(list_draw_arrays) {
    black();
    float v[8], colors[16];
    memcpy(v, kQuad, sizeof v);
    for (int i = 0; i < 16; i++) colors[i] = i % 4 == 1 || i % 4 == 3;
    GLushort idx[] = {0, 1, 2, 2, 1, 3};
    glVertexPointer(2, GL_FLOAT, 0, v);
    glColorPointer(4, GL_FLOAT, 0, colors);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);
    glNewList(1, GL_COMPILE);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glEndList();
    glNewList(2, GL_COMPILE);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, idx);
    glEndList();
    CHECK_PIXEL(32, 32, 0, 0, 0, 255);
    memset(v, 0, sizeof v);
    memset(idx, 0, sizeof idx);
    glDisableClientState(GL_VERTEX_ARRAY);
    glDisableClientState(GL_COLOR_ARRAY);
    glColor3f(1, 0, 0);
    glCallList(1);
    CHECK_PIXEL(32, 32, 0, 255, 0, 255);
    checkCurrentColor(1, 0, 0);
    black();
    glCallList(2);
    CHECK_PIXEL(10, 10, 0, 255, 0, 255);
    CHECK_PIXEL(60, 60, 0, 255, 0, 255);
    CHECK_GL();
}

// Generic attribute arrays from buffers, with a program, and primitive restart.
TEST(list_draw_generic_arrays) {
    black();
    GLuint prog = compileProgram("#version 330 compatibility\nlayout(location=0) in vec2 p;\nlayout(location=3) in vec4 c;\nout vec4 v;\n"
                                 "void main() { gl_Position = vec4(p, 0, 1); v = c; }\n",
                                 "#version 330 compatibility\nin vec4 v;\nout vec4 o;\nvoid main() { o = v; }\n");
    // two quads that cover the left and right thirds
    const float p[] = {-1, -1, -0.4f, -1, -1, 1, -0.4f, 1, 0.4f, -1, 1, -1, 0.4f, 1, 1, 1};
    const GLubyte c[] = {0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255};
    const GLubyte idx[] = {0, 1, 2, 3, 255, 4, 5, 6, 7};
    GLuint b[3];
    glGenBuffers(3, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof p, p, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, b[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof c, c, GL_STATIC_DRAW);
    glVertexAttribPointer(3, 4, GL_UNSIGNED_BYTE, GL_TRUE, 0, nullptr);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(3);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[2]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glEnable(GL_PRIMITIVE_RESTART);
    glPrimitiveRestartIndex(255);
    glNewList(1, GL_COMPILE);
    glDrawElements(GL_TRIANGLE_STRIP, 9, GL_UNSIGNED_BYTE, nullptr);
    glEndList();
    glDisable(GL_PRIMITIVE_RESTART);
    glDisableVertexAttribArray(0);
    glDisableVertexAttribArray(3);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    glDeleteBuffers(3, b);
    glUseProgram(prog);
    glCallList(1);
    glUseProgram(0);
    CHECK_PIXEL(5, 32, 0, 255, 0, 255);
    CHECK_PIXEL(32, 32, 0, 0, 0, 255);
    CHECK_PIXEL(60, 32, 0, 0, 255, 255);
    CHECK_GL();
}

TEST(list_names) {
    GLuint a = glGenLists(3), b = glGenLists(1);
    CHECK(a && b);
    CHECK_EQ(b, a + 3);
    CHECK(glIsList(a + 2));
    glDeleteLists(a, 0x7fffffff);
    CHECK(!glIsList(a) && !glIsList(b));
    glNewList(~0u, GL_COMPILE);
    glEndList();
    GLuint c = glGenLists(2);
    CHECK(c && glIsList(c) && glIsList(c + 1));
    glBegin(GL_POINTS);
    glNewList(c, GL_COMPILE);
    glEnd();
    CHECK_ERROR(GL_INVALID_OPERATION);
    glNewList(c, GL_COMPILE);  // can call the list it replaces, while that is still the old one
    glCallList(c);
    glEndList();
    glCallList(c);
    CHECK_GL();
}

// Contexts of a share group share display lists.
TEST(list_shared_between_contexts) {
    glNewList(7, GL_COMPILE);
    glColor3f(0, 1, 0);
    glRectf(-1, -1, 1, 1);
    glEndList();
    EGLDisplay dpy = eglGetCurrentDisplay();
    EGLContext old = eglGetCurrentContext();
    EGLSurface surf = eglGetCurrentSurface(EGL_DRAW);
    EGLConfig cfg;
    EGLint n, ca[] = {EGL_RED_SIZE, 8, EGL_NONE};
    eglChooseConfig(dpy, ca, &cfg, 1, &n);
    const EGLint attribs[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                              EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT, EGL_NONE};
    EGLContext other = eglCreateContext(dpy, cfg, old, attribs);
    CHECK(other != EGL_NO_CONTEXT);
    CHECK(eglMakeCurrent(dpy, surf, surf, other));
    CHECK(glIsList(7));
    glViewport(0, 0, 64, 64);
    black();
    glCallList(7);
    CHECK_PIXEL(32, 32, 0, 255, 0, 255);
    checkCurrentColor(0, 1, 0);
    CHECK_GL();
    CHECK(eglMakeCurrent(dpy, surf, surf, old));
    eglDestroyContext(dpy, other);
    checkCurrentColor(1, 1, 1);
}

// Sizes and types that arrays don't have used to be stored, and glArrayElement then wrote past its own buffers.
TEST(client_array_format_errors) {
    float v[64] = {};
    glVertexPointer(60, GL_FLOAT, 0, v);
    CHECK_ERROR(GL_INVALID_VALUE);
    glVertexPointer(2, GL_RGBA, 0, v);
    CHECK_ERROR(GL_INVALID_ENUM);
    glColorPointer(2, GL_FLOAT, 0, v);
    CHECK_ERROR(GL_INVALID_VALUE);
    glColorPointer(GL_BGRA, GL_FLOAT, 0, v);
    CHECK_ERROR(GL_INVALID_OPERATION);
    glTexCoordPointer(5, GL_FLOAT, 0, v);
    CHECK_ERROR(GL_INVALID_VALUE);
    glNormalPointer(GL_RGBA, 0, v);
    CHECK_ERROR(GL_INVALID_ENUM);
    glColorPointer(GL_BGRA, GL_UNSIGNED_BYTE, 0, v);
    glSecondaryColorPointer(3, GL_SHORT, 0, v);
    glTexCoordPointer(1, GL_HALF_FLOAT, 0, v);
    CHECK_GL();
}

// Orders and strides are checked before the points are read.
TEST(evaluator_map_errors) {
    float p[3] = {};
    glMap1f(GL_MAP1_VERTEX_3, 0, 1, 3, 50000000, p);
    CHECK_ERROR(GL_INVALID_VALUE);
    glMap2f(GL_MAP2_VERTEX_3, 0, 1, 3, 2, 0, 1, 1, 2, p);
    CHECK_ERROR(GL_INVALID_VALUE);
}
