// Small adapter for the nine upstream arb_bindless_texture C test programs.
#pragma once
#include "glapi.h"
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define MIN2(a,b) ((a) < (b) ? (a) : (b))
enum piglit_result { PIGLIT_PASS, PIGLIT_FAIL, PIGLIT_SKIP };
enum { PIGLIT_HAS_ERRORS, PIGLIT_NO_ERRORS, PIGLIT_GL_VISUAL_RGB = 1, PIGLIT_GL_VISUAL_RGBA = 2, PIGLIT_GL_VISUAL_DOUBLE = 4 };
enum { piglit_width = 300, piglit_height = 300, piglit_khr_no_error = 0 };

struct piglit_gl_test_config {
    int supports_gl_core_version, supports_gl_compat_version, khr_no_error_support;
    int window_width, window_height, window_visual, num_selected_subtests;
    const char** selected_subtests;
};
struct piglit_subtest {
    const char *description, *name;
    enum piglit_result (*run)(void*);
    void* data;
};

#ifdef __cplusplus
extern "C" {
#endif
void register_piglit(const char* name, void (*test)(void));
void run_piglit(void (*init)(int, char**), enum piglit_result (*display)(void));
void piglit_report_result(enum piglit_result);
enum piglit_result piglit_run_selected_subtests(const struct piglit_subtest*, const char**, int, enum piglit_result);
bool piglit_is_extension_supported(const char*);
void piglit_require_extension(const char*);
bool check_error(GLenum, const char*, int);
#define piglit_check_gl_error(expected) check_error(expected, __FILE__, __LINE__)
GLuint piglit_rgbw_texture(GLenum, int, int, bool, bool, GLenum);
GLuint piglit_integer_texture(GLenum, int, int, int, int);
GLuint piglit_compile_shader_text(GLenum, const char*);
GLuint piglit_link_simple_program(GLuint, GLuint);
void piglit_draw_rect(float, float, float, float);
bool piglit_probe_pixel_rgba(int, int, const float*);
bool piglit_probe_pixel_rgb(int, int, const float*);
static inline void piglit_present_results(void) { glFinish(); }
#ifdef __cplusplus
}
#endif

// Give each test's standard entry points internal linkage in the combined runner.
#define PIGLIT_GL_TEST_CONFIG_BEGIN \
    static void piglit_init(int, char**); \
    static enum piglit_result piglit_display(void); \
    static void run_case(void) { static struct piglit_gl_test_config config;
#define PIGLIT_GL_TEST_CONFIG_END \
        run_piglit(piglit_init, piglit_display); } \
    __attribute__((constructor)) static void register_case(void) { register_piglit(PIGLIT_CASE, run_case); }
