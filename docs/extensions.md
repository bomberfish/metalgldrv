# Vendor extensions

Besides OpenGL 4.6 and the ARB / EXT / KHR extensions in `src/gl/api_get.mm`, metalgldrv implements
Apple's own extensions, so code written against Apple's OpenGL runs unchanged, and the vendor
extensions that games from the fixed-function and early-shader era look for. Each has a test in
`tests/host/` (`test_extensions.cpp`, `test_compat.cpp`, `test_arb_program.cpp`).

## Optional rendering features

The driver detects hardware features when it creates the Metal device. Set environment
variables before starting the application. The table describes the runtime extension
list. The standalone `glslc` can also validate shaders that request these extensions.

| Feature | Availability | Behavior |
|---|---|---|
| `GL_ARB_fragment_shader_interlock` | Metal raster order groups | Pixel and sample declarations, ordered and unordered. Metal orders the whole fragment's resource accesses. |
| `GL_OVR_multiview` and `GL_OVR_multiview2` | Metal vertex amplification count 2 | Draw to one or two consecutive array slices. Vertex and fragment shaders can read `gl_ViewID_OVR`. |
| `GL_OVR_multiview_multisampled_render_to_texture` | Same as multiview | Resolve 2× or 4× samples per view into a single-sample texture array, including the specified mip and base layer. |
| `GL_EXT_multisampled_render_to_texture` | All modes | Implicit resolve for color attachment zero of a 2D texture or cube face. |
| `GL_ARB_texture_filter_minmax` | Apple10 natively, older devices with `METALGLDRV_STRICT=1` or `2` | The software path selects texels and mip levels for MIN/MAX on floating-point and normalized color formats. |
| `GL_EXT_depth_bounds_test` | Native when the device query confirms support. Otherwise opt in with `METALGLDRV_EXPERIMENTAL_DEPTH_BOUNDS=1` | Tests stored depth inclusively. The fallback snapshots the depth buffer and reuses it across read-only draws. |
| `GL_ARB_bindless_texture` | `METALGLDRV_EXPERIMENTAL_BINDLESS=1` | Texture, texture/sampler and image handles with per-context residency. Tested with GLSL uniforms, buffer blocks, local sampler values, vertex attributes and image stores. |
| `GL_EXT_direct_state_access` | `METALGLDRV_EXPERIMENTAL_EXT_DSA=1` | Legacy texture, multitexture, buffer, framebuffer, renderbuffer, matrix, vertex array, uniform and ARB assembly program operations. |

### Limits and costs

* Interlock synchronizes overlapping fragments at a screen location. Two disjoint
  pixels writing to the same voxel still need atomics or a different synchronization scheme.
* The view count in `layout(num_views=2) in;` must match the framebuffer. Attach
  a single layer for readback. A full clear avoids reloading resolved images. A later
  render pass can replicate the resolved value across samples, so individual samples
  need not survive a flush. The maximum remains 4× on the M4 Pro.
* Software min/max uses an isotropic filter footprint. Anisotropy, cube corners,
  sparse lookups and coarse derivatives can differ from hardware. Query
  `GL_TEXTURE_REDUCTION_MODE_ARB` per format. The fallback excludes depth/stencil
  and integer formats.
* Software depth bounds targets non-layered draws with read-only depth. It sees
  pre-draw depth when several primitives in a draw write the same pixel. It does
  not cover tessellation, mesh shaders or post-depth-coverage prepasses. Early
  tests and stencil side effects may differ. Each depth-writing draw invalidates
  the cached copy. Full-range or disabled bounds need no copy.
* Bindless uses a GPU descriptor table indexed by handle. Immutable texture-only
  tables can be reused within a command buffer. Image access, texture-unit
  fallbacks, views and buffer textures require fresh descriptors. Tests cover
  dynamically indexed arrays of structs, flat vertex-to-fragment handles and
  residency across shared contexts. Float atomic exchange uses an integer view
  of writable R32F storage. Tests also cover sparse page transitions,
  native and sparse 2× and 4× multisample arrays and shared R8 IOSurfaces.
  On AGX, two sparse mappings of non-square tiles can fault after decommit.
  With bindless enabled, writable 2D images of those formats use a temporary
  copy of the entire mip level. This can be expensive for large sparse images.
  Other dimensions and formats still need coverage. Keep bindless opt-in.
* The legacy DSA switch controls advertising. Entry points are available for
  applications that load them directly. Vendor dependencies such as NV integer
  program parameters, coverage sampling and texture renderbuffers are outside
  this implementation. Core and ARB direct state access remain available separately.
* `GL_ARB_shader_clock` remains unavailable. This Metal toolchain has no supported
  per-invocation timestamp source.

### Reproduce the targeted tests

After building the test target, run the following from the checkout.

```sh
METALGLDRV_STRICT=2 METALGLDRV_EXPERIMENTAL_BINDLESS=1 \
METALGLDRV_EXPERIMENTAL_DEPTH_BOUNDS=1 METALGLDRV_EXPERIMENTAL_EXT_DSA=1 \
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 build/tests/mgltest \
    bindless interlock depth_bounds minmax multiview multisampled_render legacy_dsa
```

### Bindless regression suite on macOS

With `MGL_BUILD_TESTS=ON`, run the local bindless tests and the
[Piglit ARB_bindless_texture suite](https://gitlab.freedesktop.org/mesa/piglit/-/tree/ef051996bc4d272a5d276fedd5b0689d20012af9/tests/spec/arb_bindless_texture)
against the driver in the build directory.

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cmake --build build --target check-bindless
```

The target enables bindless in its test processes and explicitly runs the two
multisample image tests in strict mode, where image samples are supported. The first build downloads the
pinned Piglit subtree and verifies its SHA-256 digest. Normal builds stay offline.
After the first build, run individual cases by substring, for example
`build/tests/piglit/mglpiglit fs-struct-non-const-index api/handles`.

The local EGL adapter runs 64 compiler fixtures, six linker fixtures, 28 execution
fixtures and nine C programs. It checks requested link failures separately from
compile failures, links fragment-only tests as separable programs, and reads back
the requested pixels after draws and compute dispatches. The adapter implements
the commands used by this pinned subtree. These checks cover driver correctness
and do not measure game frame rates.

## Apple (`GL_APPLE_*`)

All of Apple's OpenGL extensions, including two older ones its current driver no longer lists:

| Extension | How |
|---|---|
| `aux_depth_stencil` | the query answers FALSE (there are no aux buffers) |
| `client_storage` | the pixel store flag; uploads copy, which the extension allows |
| `container_object_shareable` | CGL / NSOpenGL contexts share framebuffers, vertex arrays and program pipelines across their share group, as Apple's does (not EGL contexts, nor Windows programs under Wine) |
| `element_array` | a client index array drawn with `glDrawElements` |
| `fence` | command buffer serials, like sync objects |
| `float_pixels` | ARB_texture_float's formats, including the alpha / luminance / intensity ones |
| `flush_buffer_range` | unsynchronized and explicitly flushed `glMapBuffer` |
| `flush_render` | flush / finish without presenting, `glSwapAPPLE` |
| `object_purgeable` | Metal purgeable states |
| `packed_pixels` | the GL 1.2 packed pixel types |
| `pixel_buffer` | CGL pbuffers and their minimum viewport query |
| `rgb_422`, `ycbcr_422` | 4:2:2 data unpacked at upload (Y'CbCr kept / converted to RGB with BT.601) |
| `row_bytes` | byte row strides for pixel transfers |
| `specular_vector` | Phong specular in fixed-function lighting |
| `texture_range` | recorded hints |
| `transform_hint` | a hint |
| `vertex_array_object` | VAOs created on first bind |
| `vertex_array_range` | recorded (client arrays are read when drawing) |
| `vertex_point_size` | per-vertex point sizes in fixed-function drawing |
| `vertex_program_evaluators` | evaluator maps for generic attributes (on the GL 1.0 evaluators) |

## Other vendors

NVIDIA: `fence`, `fog_distance`, `half_float`, `light_max_exponent`, `occlusion_query`,
`packed_depth_stencil`, `primitive_restart`, `texgen_reflection`, `texture_env_combine4`,
`texture_rectangle` (plus `blend_square`, `conditional_render`, `depth_clamp`, `texture_barrier`).

ATI: `draw_buffers`, `separate_stencil`, `texture_compression_3dc`, `texture_env_combine3`,
`texture_float`, `texture_mirror_once`, `meminfo`. 

HP: `occlusion_test`. 

IBM: `rasterpos_clip`.

SGI: `SGIS_generate_mipmap`, `SGIS_texture_edge_clamp`, `SGIS_texture_border_clamp`, `SGIS_texture_lod`,
`SGIX_depth_texture`, `SGIX_shadow`. 

Multi-vendor EXT ones of the same era: `compiled_vertex_array`,
`debug_label`, `debug_marker`, `fog_coord`, `framebuffer_multisample_blit_scaled`, `geometry_shader4`,
`point_parameters`, `polygon_offset`, `secondary_color`, `texture_compression_latc`,
`texture_cube_map`, `texture_env_add`, `texture_env_combine`, `texture_env_dot3`, `texture_object`,
`vertex_array`, `clip_volume_hint`.

`GL_ARB_vertex_program` / `GL_ARB_fragment_program` (and `_shadow`) run assembly programs by translating
them to GLSL (`src/gl/arb_program.cpp`).

### Not implemented

These would each need a separate emulation layer for little use today, so they stay out:

* `GL_NV_register_combiners`, `GL_NV_texture_shader`, `GL_ATI_fragment_shader`: pre-shader fragment
  pipelines; games that have these paths also have ARB_fragment_program or GLSL ones.
* `GL_NV_vertex_program*`, `GL_NV_fragment_program*` and the NV options for ARB programs: NVIDIA's
  assembly dialects (branching, condition codes).
* `GL_ARB_vertex_blend`, `GL_ARB_matrix_palette`, program matrices (`state.matrix.program[n]`):
  fixed-function skinning.
* `GL_EXT_paletted_texture`, `GL_ARB_imaging`, pixel maps, polygon stipple, feedback / selection.
* `GL_NV_vertex_array_range` (it needs `wglAllocateMemoryNV`), `GL_ARB_shadow_ambient`.

## Old games and the extension string

Games from around 1999–2005 copy `glGetString(GL_EXTENSIONS)` into a fixed-size buffer and can crash
on a long one (ours is about 6 KB). `METALGLDRV_EXTENSION_YEAR=<year>` (or `extensionYear` in an
app profile, `src/gl/app_profiles.cpp`) lists only extensions published up to that year, oldest
first, like NVIDIA's `__GL_ExtensionStringVersion`; `glGetStringi` still lists everything. When a
game of that age fails at startup, try the year it was released.
