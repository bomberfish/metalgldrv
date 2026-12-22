// glPushAttrib / glPushClientAttrib (compatibility profile).
#include "harness.h"

#define CHECK_ERROR(e) CHECK_EQ(glGetError(), (GLenum)(e))

static GLint getInt(GLenum pname) {
    GLint v[16] = {-1};
    glGetIntegerv(pname, v);
    return v[0];
}
static float getFloat(GLenum pname) {
    float v[16] = {-1};
    glGetFloatv(pname, v);
    return v[0];
}

// GL_ENABLE_BIT is every enable and nothing else.
TEST(push_attrib_enable_bit) {
    const GLenum caps[] = {GL_BLEND, GL_NORMALIZE, GL_RESCALE_NORMAL, GL_CLIP_PLANE0, GL_CLIP_PLANE3, GL_TEXTURE_GEN_S, GL_POLYGON_OFFSET_LINE,
                           GL_LINE_SMOOTH, GL_COLOR_LOGIC_OP, GL_SAMPLE_ALPHA_TO_COVERAGE, GL_MAP1_VERTEX_3, GL_AUTO_NORMAL, GL_POINT_SPRITE,
                           GL_COLOR_SUM, GL_FOG, GL_LIGHT3, GL_TEXTURE_2D, GL_LINE_STIPPLE, GL_POINT_SMOOTH, GL_FRAMEBUFFER_SRGB, GL_SCISSOR_TEST};
    glPushAttrib(GL_ENABLE_BIT);
    for (GLenum c : caps) glEnable(c);
    glDisable(GL_DITHER);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);
    glAlphaFunc(GL_GREATER, 0.5f);
    glColorMask(0, 1, 1, 1);
    glDepthMask(0);
    for (GLenum c : caps) CHECK(glIsEnabled(c));
    glPopAttrib();
    for (GLenum c : caps) CHECK(!glIsEnabled(c));
    CHECK(glIsEnabled(GL_DITHER));
    CHECK_EQ(getInt(GL_BLEND_SRC), GL_SRC_ALPHA);
    CHECK_EQ(getInt(GL_ALPHA_TEST_FUNC), GL_GREATER);
    CHECK_EQ(getInt(GL_COLOR_WRITEMASK), 0);
    CHECK_EQ(getInt(GL_DEPTH_WRITEMASK), 0);
    CHECK_GL();
}

TEST(push_attrib_groups) {
    float v[4];
    glPushAttrib(GL_CURRENT_BIT);
    glNormal3f(1, 0, 0);
    glTexCoord2f(5, 6);
    glVertexAttrib4f(3, 1, 2, 3, 4);
    glPopAttrib();
    glGetFloatv(GL_CURRENT_NORMAL, v);
    CHECK(v[0] == 0 && v[2] == 1);
    CHECK_EQ(getFloat(GL_CURRENT_TEXTURE_COORDS), 0.0f);
    glGetVertexAttribfv(3, GL_CURRENT_VERTEX_ATTRIB, v);
    CHECK_EQ(v[0], 0.0f);

    glPushAttrib(GL_TRANSFORM_BIT);
    glMatrixMode(GL_PROJECTION);
    glPopAttrib();
    CHECK_EQ(getInt(GL_MATRIX_MODE), GL_MODELVIEW);

    const float red[] = {1, 0, 0, 1};
    glPushAttrib(GL_LIGHTING_BIT);
    glMaterialfv(GL_FRONT, GL_SPECULAR, red);
    glLightfv(GL_LIGHT1, GL_DIFFUSE, red);
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, 1);
    glShadeModel(GL_FLAT);
    glPopAttrib();
    glGetMaterialfv(GL_FRONT, GL_SPECULAR, v);
    CHECK_EQ(v[0], 0.0f);
    glGetLightfv(GL_LIGHT1, GL_DIFFUSE, v);
    CHECK_EQ(v[0], 0.0f);
    CHECK_EQ(getInt(GL_LIGHT_MODEL_TWO_SIDE), 0);
    CHECK_EQ(getInt(GL_SHADE_MODEL), GL_SMOOTH);

    glClearStencil(3);
    glPushAttrib(GL_STENCIL_BUFFER_BIT | GL_LIST_BIT | GL_LINE_BIT | GL_PIXEL_MODE_BIT | GL_MULTISAMPLE_BIT | GL_COLOR_BUFFER_BIT | GL_VIEWPORT_BIT);
    glClearStencil(5);
    glListBase(7);
    glLineWidth(3);
    glPixelZoom(2, 2);
    glSampleCoverage(0.5f, GL_TRUE);
    glLogicOp(GL_XOR);
    glDrawBuffer(GL_NONE);
    glViewportIndexedf(3, 1, 2, 3, 4);
    glPopAttrib();
    CHECK_EQ(getInt(GL_STENCIL_CLEAR_VALUE), 3);
    CHECK_EQ(getInt(GL_LIST_BASE), 0);
    CHECK_EQ(getInt(GL_LINE_WIDTH), 1);
    CHECK_EQ(getFloat(GL_ZOOM_X), 1.0f);
    CHECK_EQ(getFloat(GL_SAMPLE_COVERAGE_VALUE), 1.0f);
    CHECK_EQ(getInt(GL_LOGIC_OP_MODE), GL_COPY);
    CHECK(getInt(GL_DRAW_BUFFER) != GL_NONE);
    glGetFloati_v(GL_VIEWPORT, 3, v);
    CHECK_EQ(v[2], 64.0f);
    CHECK_GL();
    glPopAttrib();
    CHECK_ERROR(GL_STACK_UNDERFLOW);
}

TEST(push_attrib_textures) {
    GLuint t[3];
    GLint v;
    glGenTextures(3, t);
    for (GLuint x : t) glBindTexture(GL_TEXTURE_2D, x);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, t[0]);
    glPushAttrib(GL_TEXTURE_BIT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, 0);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, t[1]);
    glDeleteTextures(1, &t[2]);
    glPopAttrib();
    CHECK_EQ(getInt(GL_ACTIVE_TEXTURE), GL_TEXTURE1);
    CHECK_EQ(getInt(GL_TEXTURE_BINDING_2D), (GLint)t[0]);
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &v);
    CHECK_EQ(v, GL_NEAREST_MIPMAP_LINEAR);
    glGetTexEnviv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, &v);
    CHECK_EQ(v, GL_MODULATE);
    glActiveTexture(GL_TEXTURE0);
    CHECK_EQ(getInt(GL_TEXTURE_BINDING_2D), 0);  // t[2], deleted
    CHECK_GL();
}

TEST(push_client_attrib) {
    float a[8] = {};
    GLuint b;
    glGenBuffers(1, &b);
    glPushClientAttrib(GL_CLIENT_ALL_ATTRIB_BITS);
    CHECK_EQ(getInt(GL_CLIENT_ATTRIB_STACK_DEPTH), 1);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ROW_LENGTH, 9);
    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(2, GL_FLOAT, 8, a);
    glClientActiveTexture(GL_TEXTURE2);
    glEnableVertexAttribArray(4);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b);
    glPopClientAttrib();
    CHECK_EQ(getInt(GL_UNPACK_ALIGNMENT), 4);
    CHECK_EQ(getInt(GL_PACK_ROW_LENGTH), 0);
    CHECK(!glIsEnabled(GL_VERTEX_ARRAY));
    CHECK_EQ(getInt(GL_VERTEX_ARRAY_SIZE), 4);
    CHECK_EQ(getInt(GL_CLIENT_ACTIVE_TEXTURE), GL_TEXTURE0);
    CHECK_EQ(getInt(GL_ARRAY_BUFFER_BINDING), 0);
    CHECK_EQ(getInt(GL_ELEMENT_ARRAY_BUFFER_BINDING), 0);
    GLint v;
    glGetVertexAttribiv(4, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &v);
    CHECK_EQ(v, 0);
    CHECK_GL();
    glPopClientAttrib();
    CHECK_ERROR(GL_STACK_UNDERFLOW);
}
