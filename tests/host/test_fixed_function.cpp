// Fixed-function rendering state (compatibility profile): shading, material tracking, texture units, point sprites.
#include "harness.h"

#define CHECK_ERROR(e) CHECK_EQ(glGetError(), (GLenum)(e))

static void black() {
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
}
static void quad() { glRectf(-1, -1, 1, 1); }
static GLuint texture2D(int w, const uint8_t* rgba) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    return t;
}

TEST(fixed_function_flat_shading) {
    const float zero[] = {0, 0, 0, 1}, one[] = {1, 1, 1, 1};
    for (int lit = 0; lit < 2; lit++) {
        if (lit) {
            glEnable(GL_LIGHTING);
            glEnable(GL_COLOR_MATERIAL);
            glLightModelfv(GL_LIGHT_MODEL_AMBIENT, one);
            glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, 1);
        }
        for (int smooth = 0; smooth < 2; smooth++) {
            glShadeModel(smooth ? GL_SMOOTH : GL_FLAT);
            black();
            glBegin(GL_TRIANGLES);
            glColor3f(1, 0, 0);
            glVertex2f(-1, -1);
            glColor3f(0, 1, 0);
            glVertex2f(3, -1);
            glColor3f(0, 0, 1);
            glVertex2f(-1, 3);
            glEnd();
            uint8_t p[4];
            readPixel(32, 32, p);
            if (smooth) CHECK(p[0] > 50 && p[1] > 50 && p[2] > 50);
            else CHECK(p[0] == 0 && p[1] == 0 && p[2] == 255);
        }
    }
    (void)zero;
    CHECK_GL();
}

// Materials that track the current color keep its last value, and only for the faces and terms chosen.
TEST(color_material_tracks) {
    float v[4];
    glColorMaterial(GL_FRONT, GL_DIFFUSE);
    glEnable(GL_COLOR_MATERIAL);
    glColor4f(0, 1, 0, 1);
    glGetMaterialfv(GL_FRONT, GL_DIFFUSE, v);
    CHECK(v[0] == 0 && v[1] == 1);
    glGetMaterialfv(GL_BACK, GL_DIFFUSE, v);
    CHECK_EQ(v[0], 0.8f);
    glDisable(GL_COLOR_MATERIAL);
    glColor4f(1, 0, 0, 1);
    const float zero[] = {0, 0, 0, 1};
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, zero);
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glNormal3f(0, 0, 1);
    black();
    quad();
    CHECK_PIXEL(32, 32, 0, 255, 0, 255);
    // back faces keep their own material
    const float blue[] = {0, 0, 1, 1};
    glMaterialfv(GL_BACK, GL_DIFFUSE, blue);
    glEnable(GL_COLOR_MATERIAL);
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, 1);
    glNormal3f(0, 0, -1);
    glFrontFace(GL_CW);
    black();
    quad();
    CHECK_PIXEL(32, 32, 0, 0, 255, 255);
    CHECK_GL();
    glColorMaterial(GL_FRONT, GL_SHININESS);
    CHECK_ERROR(GL_INVALID_ENUM);
    glColorMaterial(GL_CW, GL_DIFFUSE);
    CHECK_ERROR(GL_INVALID_ENUM);
}

// Each texture environment stage clamps its result.
TEST(texture_env_stages_clamp) {
    const uint8_t white[] = {255, 255, 255, 255}, gray[] = {128, 128, 128, 255};
    for (int i = 0; i < 2; i++) {
        glActiveTexture(GL_TEXTURE0 + i);
        texture2D(1, i ? gray : white);
        glEnable(GL_TEXTURE_2D);
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, i ? GL_MODULATE : GL_ADD);
    }
    black();
    quad();
    CHECK_PIXEL(32, 32, 128, 128, 128, 255);
    CHECK_GL();
}

TEST(point_sprite_coord_replace) {
    const uint8_t halves[] = {255, 0, 0, 255, 0, 255, 0, 255};
    texture2D(2, halves);
    glEnable(GL_TEXTURE_2D);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glEnable(GL_POINT_SPRITE);
    glPointSize(32);
    glTexCoord2f(0.1f, 0);
    for (int replace = 0; replace < 2; replace++) {
        glTexEnvi(GL_POINT_SPRITE, GL_COORD_REPLACE, replace);
        GLint v = -1;
        glGetTexEnviv(GL_POINT_SPRITE, GL_COORD_REPLACE, &v);
        CHECK_EQ(v, replace);
        black();
        glBegin(GL_POINTS);
        glVertex2f(0, 0);
        glEnd();
        CHECK_PIXEL(24, 32, 255, 0, 0, 255);
        if (replace) CHECK_PIXEL(40, 32, 0, 255, 0, 255);
        else CHECK_PIXEL(40, 32, 255, 0, 0, 255);
    }
    // other primitives use their texture coordinates
    black();
    quad();
    CHECK_PIXEL(60, 32, 255, 0, 0, 255);
    CHECK_GL();
}

TEST(texture_env_lod_bias) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    std::vector<uint8_t> red(64 * 64 * 4), green(32 * 32 * 4);
    for (size_t i = 0; i < red.size(); i += 4) red[i] = red[i + 3] = 255;
    for (size_t i = 0; i < green.size(); i += 4) green[i + 1] = green[i + 3] = 255;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, red.data());
    glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA, 32, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, green.data());
    glEnable(GL_TEXTURE_2D);
    for (int bias = 0; bias < 2; bias++) {
        glTexEnvf(GL_TEXTURE_FILTER_CONTROL, GL_TEXTURE_LOD_BIAS, (float)bias);
        black();
        glBegin(GL_QUADS);
        for (int i = 0; i < 4; i++) {
            float x = i == 1 || i == 2, y = i > 1;
            glTexCoord2f(x, y);
            glVertex2f(2 * x - 1, 2 * y - 1);
        }
        glEnd();
        if (bias) CHECK_PIXEL(32, 32, 0, 255, 0, 255);
        else CHECK_PIXEL(32, 32, 255, 0, 0, 255);
    }
    CHECK_GL();
}

// Texture units beyond GL_MAX_TEXTURE_UNITS have no fixed-function state; they used to change unit 7's.
TEST(fixed_function_unit_limit) {
    glActiveTexture(GL_TEXTURE9);
    glEnable(GL_TEXTURE_2D);
    CHECK_ERROR(GL_INVALID_OPERATION);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    CHECK_ERROR(GL_INVALID_OPERATION);
    glTexGeni(GL_S, GL_TEXTURE_GEN_MODE, GL_SPHERE_MAP);
    CHECK_ERROR(GL_INVALID_OPERATION);
    glActiveTexture(GL_TEXTURE7);
    CHECK(!glIsEnabled(GL_TEXTURE_2D));
    GLint v;
    glGetTexEnviv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, &v);
    CHECK_EQ(v, GL_MODULATE);
    CHECK_GL();
}

TEST(polygon_mode_per_face) {
    GLint m[2];
    glPolygonMode(GL_BACK, GL_LINE);
    glGetIntegerv(GL_POLYGON_MODE, m);
    CHECK_EQ(m[0], GL_FILL);
    CHECK_EQ(m[1], GL_LINE);
    glColor3f(0, 1, 0);
    black();
    quad();
    CHECK_PIXEL(20, 32, 0, 255, 0, 255);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_FRONT);
    glFrontFace(GL_CW);
    black();
    quad();
    CHECK_PIXEL(20, 32, 0, 0, 0, 255);
    CHECK_GL();
}

TEST(compat_state_queries) {
    const GLenum caps[] = {GL_LINE_STIPPLE, GL_POINT_SMOOTH, GL_POLYGON_STIPPLE, GL_INDEX_LOGIC_OP, GL_VERTEX_PROGRAM_TWO_SIDE};
    for (GLenum c : caps) {
        CHECK(!glIsEnabled(c));
        glEnable(c);
        CHECK(glIsEnabled(c));
    }
    CHECK(!glIsEnabled(GL_EDGE_FLAG_ARRAY));
    const float color[] = {0.5f, 0.25f, 1, 0};
    GLint v[4];
    glTexEnvfv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR, color);
    glGetTexEnviv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR, v);
    CHECK(v[0] > 1073741000 && v[0] < 1073742000);
    CHECK_EQ(v[2], 0x7fffffff);
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glColorPointer(4, GL_UNSIGNED_BYTE, 12, nullptr);
    glGetIntegerv(GL_COLOR_ARRAY_TYPE, v);
    CHECK_EQ(v[0], GL_UNSIGNED_BYTE);
    glGetIntegerv(GL_COLOR_ARRAY_STRIDE, v);
    CHECK_EQ(v[0], 12);
    glGetIntegerv(GL_COLOR_ARRAY_BUFFER_BINDING, v);
    CHECK_EQ(v[0], (GLint)b);
    for (GLenum e : {GL_RENDER_MODE, GL_NAME_STACK_DEPTH, GL_LINE_STIPPLE_PATTERN, GL_FOG_INDEX, GL_CURRENT_INDEX, GL_FOG_HINT, GL_EDGE_FLAG, GL_RED_SCALE,
                     GL_MAP_COLOR, GL_NORMAL_ARRAY_TYPE, GL_TEXTURE_COORD_ARRAY_TYPE, GL_VERTEX_ARRAY_BUFFER_BINDING})
        glGetIntegerv(e, v);
    CHECK_GL();
}

// glBitmap's own objects don't take names an application may use without glGen*.
TEST(bitmap_takes_no_names) {
    const GLubyte bits[8] = {255, 255, 255, 255, 255, 255, 255, 255};
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glRasterPos2f(0, 0);
    glBitmap(8, 8, 0, 0, 0, 0, bits);
    CHECK(!glIsTexture(1) && !glIsProgram(1) && !glIsShader(1) && !glIsBuffer(1) && !glIsVertexArray(1));
    CHECK_PIXEL(35, 35, 255, 255, 255, 255);
    CHECK_GL();
}

// Vertex arrays in client memory with transform feedback and a geometry shader, whose vertices the driver fetches itself.
TEST(client_arrays_with_transform_feedback_and_geometry_shader) {
    const char* vs = "#version 150 compatibility\nin vec2 p; in vec4 c; out vec4 col;\n"
                     "void main() { col = c; gl_Position = vec4(p, 0, 1); }";
    const char* gs = "#version 150 compatibility\nlayout(triangles) in; layout(triangle_strip, max_vertices = 3) out;\n"
                     "in vec4 col[]; out vec4 fc;\nvoid main() { for (int i = 0; i < 3; i++) { fc = col[i]; gl_Position = gl_in[i].gl_Position; EmitVertex(); } }";
    const char* fs = "#version 150 compatibility\nin vec4 fc; void main() { gl_FragColor = fc; }";
    const char* captured = "col";
    // the first vertex isn't used; only the arrays' last elements end the memory
    const float pos[] = {9, 9, -1, -1, 3, -1, -1, 3};
    const GLubyte color[] = {9, 9, 9, 9, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255};
    const GLushort idx[] = {1, 2, 3};
    for (int geometry = 0; geometry < 2; geometry++) {
        GLuint p = glCreateProgram();
        std::vector<std::pair<GLenum, const char*>> stages = {{GL_VERTEX_SHADER, vs}};
        if (geometry) stages.insert(stages.end(), {{GL_GEOMETRY_SHADER, gs}, {GL_FRAGMENT_SHADER, fs}});
        for (auto& [stage, src] : stages) {
            GLuint s = glCreateShader(stage);
            glShaderSource(s, 1, &src, nullptr);
            glCompileShader(s);
            glAttachShader(p, s);
            glDeleteShader(s);
        }
        glBindAttribLocation(p, 0, "p");
        glBindAttribLocation(p, 1, "c");
        if (!geometry) glTransformFeedbackVaryings(p, 1, &captured, GL_INTERLEAVED_ATTRIBS);
        glLinkProgram(p);
        glUseProgram(p);
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, pos);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 0, color);
        glClear(GL_COLOR_BUFFER_BIT);
        if (geometry) {
            glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, idx);
            CHECK_PIXEL(10, 10, 0, 255, 0, 255);
        } else {
            GLuint b;
            glGenBuffers(1, &b);
            glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b);
            glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 48, nullptr, GL_STREAM_READ);
            glEnable(GL_RASTERIZER_DISCARD);
            glBeginTransformFeedback(GL_TRIANGLES);
            glDrawArrays(GL_TRIANGLES, 1, 3);
            glEndTransformFeedback();
            glDisable(GL_RASTERIZER_DISCARD);
            float r[12] = {};
            glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 48, r);
            for (int i = 0; i < 3; i++) CHECK(r[4 * i] == 0 && r[4 * i + 1] == 1 && r[4 * i + 3] == 1);
            glDeleteBuffers(1, &b);
        }
        glDisableVertexAttribArray(0);
        glDisableVertexAttribArray(1);
        glUseProgram(0);
        glDeleteProgram(p);
    }
    CHECK_GL();
}
