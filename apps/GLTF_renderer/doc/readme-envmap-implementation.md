The renderer treats the environment map as an **infinitely distant spherical light**, used for background, reflections, and illumination.

**Preprocessing**

1. It loads the HDR image supplied with `-e`. If none loads, it generates a **1024 × 512 synthetic studio map** containing upper and lower hemisphere illumination plus main, fill, and back light regions.
2. It uploads the image as a CUDA texture, using bilinear filtering, horizontal wrapping, and vertical clamping.
3. On the CPU, it computes sampling weights from a **3 × 3 Gaussian-filtered average of RGB**, multiplied by `sin(theta)` to account for the area represented by latitude–longitude texels.
4. It builds a marginal CDF over image rows and a conditional CDF across each row, then uploads both to GPU memory. Separately, it integrates the original map’s average RGB over the sphere to normalize the light PDF.

**Rendering**

- **Direct lighting:** when the environment is selected for next-event estimation, two random numbers and two binary searches select a row and column from the CDFs. Interpolation gives continuous UV coordinates, which become a spherical direction rotated into world space. The renderer reads the HDR radiance, evaluates the material BSDF, and traces a shadow ray to test visibility.
- **Escaping paths:** when a camera or scattered ray misses geometry, the miss shader transforms its direction into environment space, converts it to UV coordinates, and reads the same texture.
- **Combining contributions:** balance-heuristic multiple importance sampling combines direct environment samples with BSDF-sampled paths. Environment color, intensity, and applicable material occlusion modulate the contributions.
- **Background visibility:** disabling **Show Environment** makes primary misses black while retaining environment illumination and reflections.

The sampler uses **CDF inversion**, with an acknowledged approximation: its PDF comes from the original texture intensity, whereas the sampling distribution comes from the filtered map. This mismatch can introduce bias.

## Main functions

| Function | Source | Role |
| --- | --- | --- |
| `Application::createSphericalEnvironmentLight()` | [Application.cpp](../Application.cpp) | Loads the requested image or generates the fallback map, creates the CUDA texture and CDFs, and assembles the environment light's transforms, emission multiplier, texture handle, dimensions, and inverse integral. |
| `Picture::generateEnvironmentSynthetic()` | [Picture.cpp](../Picture.cpp) | Bakes the upper/lower hemisphere illumination and main, fill, and back light regions into a floating-point latitude-longitude image. |
| `Texture::create2D()` | [Texture.cpp](../Texture.cpp) | Uploads the image and creates the CUDA texture object. For environment textures, also builds the spherical CDFs and configures vertical clamping. |
| `gaussianFilter()` | [Texture.cpp](../Texture.cpp) | Computes the 3 x 3 Gaussian-filtered RGB average used to construct sampling weights, wrapping horizontally and clamping vertically for spherical maps. |
| `Texture::calculateSphericalCDF()` | [Texture.cpp](../Texture.cpp) | Builds the row-conditional and marginal CDFs from filtered intensity times `sin(theta)`, computes the original map's spherical intensity integral, and uploads the CDFs. |
| `Application::drop()` | [Application.cpp](../Application.cpp) | Handles replacement of the active spherical environment by a dropped HDR file, rebuilding the texture and sampling data and updating the light definition. |
| `__direct_callable__light_env_sphere()` | [cuda/light_sample.cu](../cuda/light_sample.cu) | Samples the two CDFs, interpolates UV coordinates, rotates the resulting direction into world space, and returns the environment sample's PDF, radiance divided by PDF, and effectively infinite distance. |
| `binarySearchCDF()` | [cuda/shader_common.h](../cuda/shader_common.h) | Finds the CDF interval containing a random sample; called once for the row and once for the column. |
| `intensity()` | [cuda/shader_common.h](../cuda/shader_common.h) | Returns the arithmetic RGB average used in the runtime environment PDF approximation. |
| `balanceHeuristic()` | [cuda/shader_common.h](../cuda/shader_common.h) | Computes the MIS weight used to combine light-sampled and BSDF-sampled contributions. |
| `__miss__env_sphere()` | [cuda/miss.cu](../cuda/miss.cu) | Evaluates the environment for an escaping ray, applies the appropriate MIS weight, accumulates radiance, and terminates the path. |
| `__miss__shadow()` | [cuda/miss.cu](../cuda/miss.cu) | Marks a shadow ray as visible when it escapes the scene without an occluding hit. |
| `integrator()` | [cuda/raygen.cu](../cuda/raygen.cu) | Traces successive path segments and handles termination; suppresses the environment contribution for primary misses when Show Environment is disabled. |
| `Application::createConstantEnvironmentLight()` | [Application.cpp](../Application.cpp) | Constructs the alternative constant-color environment selected by `-m 1`. |
| `__direct_callable__light_env_constant()` | [cuda/light_sample.cu](../cuda/light_sample.cu) | Samples the constant environment uniformly over the sphere with PDF `1 / (4 * pi)`. |
| `__miss__env_constant()` / `__miss__env_null()` | [cuda/miss.cu](../cuda/miss.cu) | Handle the alternative constant-color and black environment modes, respectively. |

Direct-light selection, material BSDF evaluation, shadow-ray tracing, and accumulation of the visible MIS-weighted contribution are implemented in the radiance closest-hit path in [cuda/hit.cu](../cuda/hit.cu).

## References and provenance

- **PBRT:** Matt Pharr and Greg Humphreys, *Physically Based Rendering: From Theory to Implementation*, second edition, section 14.6.5, "Infinite Area Lights." The comment above `Texture::calculateSphericalCDF()` explicitly cites this section; the sine weighting also cites page 728. See [CDF construction in Texture.cpp](../Texture.cpp). This is the documented reference for the environment sampling method.
- **CDF inversion and Vose:** [the GPU environment sampler](../cuda/light_sample.cu), `__direct_callable__light_env_sphere()`, performs binary searches on the marginal and conditional CDFs. It does not use Vose's alias method. A TODO proposes replacing those searches with an alias-map lookup to reduce memory traffic, but does not name a particular alias-table construction algorithm.
- **Synthetic environment:** [Picture.cpp](../Picture.cpp), `Picture::generateEnvironmentSynthetic()`, defines the five light regions and bakes them into the latitude-longitude texture. [Application.cpp](../Application.cpp), `Application::createSphericalEnvironmentLight()`, selects this generated map when an external image is absent or fails to load.
- **Runtime integration:** [miss.cu](../cuda/miss.cu) evaluates escaping rays, [hit.cu](../cuda/hit.cu) performs direct-light visibility testing and MIS weighting, and [raygen.cu](../cuda/raygen.cu) implements the primary-ray background visibility toggle.
