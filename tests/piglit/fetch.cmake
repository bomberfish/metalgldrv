# Only the arb_bindless_texture subtree. Never fetch during configure or a normal build.
set(url "https://gitlab.freedesktop.org/mesa/piglit/-/archive/${rev}/piglit-${rev}.tar.gz?path=tests/spec/arb_bindless_texture")
set(archive "${CMAKE_CURRENT_BINARY_DIR}/piglit-${rev}.tar.gz")
file(DOWNLOAD "${url}" "${archive}" TLS_VERIFY ON
     EXPECTED_HASH SHA256=5a18aea18373fd866220a030e967045118d82b05f6a77644465d6fd3611593e5)
file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/piglit")
