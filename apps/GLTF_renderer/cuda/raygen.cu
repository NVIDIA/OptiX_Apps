//
// Copyright (c) 2021-2025, NVIDIA CORPORATION. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "config.h"

#include <optix.h>

#include "camera_ray.h"
#include "launch_parameters.h"
#include "light_definition.h"
#include "noise_statistics.h"
#include "per_ray_data.h"
#include "random.h"
#include "scatter.h"
#include "shader_common.h"
#include "transform.h"
#include "vector_math.h"


extern "C" {
  __constant__ LaunchParameters theLaunchParameters;
}

// Determine scatter reflection direction with Henyey-Greenstein phase function.
__forceinline__ __device__ void sampleVolumeScattering(const float2 xi,
                                                       const float g,
                                                       float3& dir)
{
  const float cost = sampleHenyeyGreensteinCos(xi.x, g);
  
  float sint = 1.0f - cost * cost;
  sint = (0.0f < sint) ? sqrtf(sint) : 0.0f;
 
  const float phi = 2.0f * M_PIf * xi.y;

  // This vector is oriented in its own local coordinate system:
  const float3 d = make_float3(cosf(phi) * sint, sinf(phi) * sint, cost); 

  // Align the vector with the incoming direction.
  const TBN tbn(dir); // Just some ortho-normal basis along dir as z-axis.
  
  dir = tbn.transformToWorld(d);
}

// Reuse the renderer's light callables and opaque visibility tests. Boundary
// transmission is handled by the random walk, not a straight-through shadow hack.
__forceinline__ __device__ void lightVolume(PerRayData& prd)
{
  const int count = theLaunchParameters.numLights;
  if (!theLaunchParameters.directLighting || count <= 0)
  {
    return;
  }
  const int index = count > 1 ? min(int(rng(prd.seed) * count), count - 1) : 0;
  const LightDefinition& light = theLaunchParameters.lightDefinitions[index];
  const LightSample sample = optixDirectCall<LightSample, const LightDefinition&, PerRayData*>(light.typeLight, light, &prd);
  if (sample.pdf <= 0.0f || sample.distance <= theLaunchParameters.sceneEpsilon)
  {
    return;
  }
  const float phase = phaseHenyeyGreenstein(dot(prd.wi, sample.direction), prd.stack[prd.idxStack].scattering_bias.w);
  unsigned int visible = 0;
  unsigned int seed = prd.seed;
  optixTrace(theLaunchParameters.handle, prd.pos, sample.direction,
             0.0f, sample.distance - theLaunchParameters.sceneEpsilon, 0.0f,
             OptixVisibilityMask(0xFF), OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,
             TYPE_RAY_SHADOW, NUM_RAY_TYPES, TYPE_RAY_SHADOW, visible, seed);
  prd.seed = seed;
  if (visible)
  {
    const float mis = light.typeLight <= TYPE_LIGHT_ENV_SPHERE ? balanceHeuristic(sample.pdf, phase) : 1.0f;
    const float3 transmittance = expf(prd.sigma_t * -sample.distance);
    prd.radiance += prd.throughput * transmittance * sample.radiance_over_pdf * (phase * float(count) * mis);
  }
}


// Called by raygen.
// @return radiance
__forceinline__ __device__ float3 integrator(PerRayData& prd)
{
  // The integrator starts with black radiance and full path throughput.
  prd.radiance   = make_float3(0.0f);
  prd.pdf        = 0.0f;
  prd.throughput = make_float3(1.0f);
  prd.occlusion  = 1.0f;
  prd.sigma_t    = make_float3(0.0f); // Extinction coefficient: sigma_a + sigma_s.
  prd.flags      = 0;
  prd.positionResidual = make_double3(0.0, 0.0, 0.0);
  prd.typeEvent  = BSDF_EVENT_ABSORB; // Initialize for exit. (Otherwise miss programs do not work.)
  
  // Nested material handling. 
  prd.idxStack   = 0;
  // Small stack of four entries of which the first is vacuum.
  prd.stack[0].absorption_ior  = make_float4(0.0f, 0.0f, 0.0f, 1.0f); // No volume absorption, no effective IOR.
  prd.stack[0].scattering_bias = make_float4(0.0f);

  // Put payload pointer into two unsigned integers. Actually const, but that's not what optixTrace() expects.
  uint2 payload = splitPointer(&prd);

  // Russian Roulette path termination after a specified number of bounces needs the current depth.
  int depth = 0; // Path segment index. Primary ray is depth == 0. 

  while (depth < theLaunchParameters.pathLengths.y)
  {
    // Scattering boundaries use a geometry-error-bounded spawn point, so they
    // need no tmin offset. Preserve the existing epsilon for other surfaces.
    // Never shrink epsilon to fit a sampled distance: that loses self-hit safety.
    const float epsilon = ((prd.flags & FLAG_HIT) && !(prd.flags & FLAG_SAFE_ORIGIN))
                        ? theLaunchParameters.sceneEpsilon : 0.0f;

    prd.wo       = -prd.wi;        // Direction to observer.
    prd.distance = RT_DEFAULT_MAX; // Shoot the next ray with maximum length.
    prd.flags    = 0;

    if (0 < prd.idxStack && isNotNull(make_float3(prd.stack[prd.idxStack].scattering_bias)))
    {
      prd.flags |= FLAG_VOLUME_SCATTERING;
      // Use uniform RGB channel probabilities for free-flight distance sampling.
      // rtigo12's sampleDensity() in shaders/raygeneration.cu instead normalizes
      // throughput * albedo, where albedo = sigma_s / sigma_t (zero-safe).
      // This simpler 1/3 mixture remains unbiased with the matching pdfVolume
      // compensation at scattering events and surface hits, but may have higher
      // variance, especially for strongly colored media.
      prd.pdfVolume = make_float3(1.0f / 3.0f);
      const float channel = rng(prd.seed);
      lcg(prd.seed);
      const float u = openIntervalSample(prd.seed);
      const float density = channel < 1.0f / 3.0f ? prd.sigma_t.x : (channel < 2.0f / 3.0f ? prd.sigma_t.y : prd.sigma_t.z);
      prd.distance = sampleVolumeDistance(u, density);
    }

    // Round only the visibility-query upper bound outward; closest-hit checks
    // the original physical distance before applying any surface interaction.
    const float traceDistance = volumeTraceDistance(prd.distance);
    optixTrace(theLaunchParameters.handle,
               prd.pos, prd.wi, // origin, direction
               epsilon, traceDistance, 0.0f, // tmin, tmax, time
               OptixVisibilityMask(0xFF), 
               // GLTF default is backface culling enabled, but the GAS OptixGeometryFlags disable
               // culling depending on the material doubleSided condition.
               OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 
               TYPE_RAY_RADIANCE, NUM_RAY_TYPES, TYPE_RAY_RADIANCE,
               payload.x, payload.y);

    // Path termination by miss shader or sample() routines.
    if ((prd.typeEvent == BSDF_EVENT_ABSORB) || isNull(prd.throughput))
    {
      if (theLaunchParameters.showEnvironment == 0 && // If the environment should not be shown in primary rays and 
          depth == 0 &&                               // it's a primary ray and 
          (prd.flags & FLAG_HIT) == 0)                // it did not hit anything then 
      {
        prd.radiance = make_float3(0.0f);             // return black instead of the miss program result.
      }
      break; // Path termination.
    } 

    if (prd.flags & FLAG_VOLUME_SCATTERING_MISS)
    {
      lightVolume(prd);
      const float3 incident = prd.wi;
      const float g = prd.stack[prd.idxStack].scattering_bias.w;
      sampleVolumeScattering(rng2(prd.seed), g, prd.wi);
      prd.pdf = phaseHenyeyGreenstein(dot(incident, prd.wi), g);
      prd.occlusion = 1.0f;
    }

    // Unbiased Russian Roulette path termination.
    if (theLaunchParameters.pathLengths.x <= depth) // Start termination after a minimum number of bounces.
    {
      const float probability = fminf(1.0f, fmaxf(prd.throughput));

      if (probability < rng(prd.seed)) // Paths with lower probability to continue are terminated earlier.
      {
        break; // Path termination.
      }

      prd.throughput /= probability; // Path isn't terminated. Adjust the throughput so that the average is right again.
    }

    ++depth; // Next path segment.
  }
  return prd.radiance;
}


// Accumulates radiance into launch parameters' buffer.
extern "C" __global__ void __raygen__path_tracer()
{
  //const uint2 theLaunchDim   = make_uint2(optixGetLaunchDimensions());
  const uint2 theLaunchIndex = make_uint2(optixGetLaunchIndex());

  PerRayData prd;
  
  float2 fragment;

  if (theLaunchParameters.picking.x < 0.0f) // Normal rendering, not picking.
  {
    // Initialize the random number generator seed from the linear pixel index and the iteration index.
    // PERF This template really generates a lot of instructions.
    prd.seed = tea<4>(theLaunchParameters.resolution.x * theLaunchIndex.y + theLaunchIndex.x, theLaunchParameters.iteration); 

    // Calculate primary ray direction from perspective camera position into the scene, in world space.
    fragment = make_float2(theLaunchIndex) + rng2(prd.seed); // Jitter sub-pixel location.
  }
  else // Picking ray.
  {
    prd.indexMaterial = -1; // Default result when not hitting anything.

    fragment = theLaunchParameters.picking;
  }

  const float2 ndc = (fragment / make_float2(theLaunchParameters.resolution)) * 2.0f - 1.0f; // Normalized device coordinates in range [-1, 1].

  generateCameraRay(theLaunchParameters, ndc, prd.pos, prd.wi);

  float3 radiance = integrator(prd);

#if USE_DEBUG_EXCEPTIONS // DEBUG Highlight numerical errors.
  if (isnan(radiance.x) || isnan(radiance.y) || isnan(radiance.z))
  {
    radiance = make_float3(1000000.0f, 0.0f, 0.0f); // super red
    //printf("NAN at (%d, %d)\n", theLaunchIndex.x, theLaunchIndex.y);
  }
  else if (isinf(radiance.x) || isinf(radiance.y) || isinf(radiance.z))
  {
    radiance = make_float3(0.0f, 1000000.0f, 0.0f); // super green
    //printf("INF at (%d, %d)\n", theLaunchIndex.x, theLaunchIndex.y);
  }
  else if (radiance.x < 0.0f || radiance.y < 0.0f || radiance.z < 0.0f)
  {
    radiance = make_float3(0.0f, 0.0f, 1000000.0f); // super blue
    //printf("NEG at (%d, %d)\n", theLaunchIndex.x, theLaunchIndex.y);
  }
#endif

  if (theLaunchParameters.picking.x < 0.0f) // Rendering.
  {
    const unsigned int index = theLaunchParameters.resolution.x * theLaunchIndex.y + theLaunchIndex.x; // Linear image pixel index.

    updateNoiseStatistics(theLaunchParameters.bufferNoiseStatistics[index],
                          radiance,
                          theLaunchParameters.iteration);

    if (0 < theLaunchParameters.iteration)
    {
      const float t = 1.0f / static_cast<float>(theLaunchParameters.iteration + 1);

      const float3 colorAccum = make_float3(theLaunchParameters.bufferAccum[index]);

      radiance = lerp(colorAccum, radiance, t);
    }

    theLaunchParameters.bufferAccum[index] = make_float4(radiance, 1.0f);
  }
  else // Picking.
  {
    theLaunchParameters.bufferPicking[0] = prd.indexMaterial;
  }
}


// This raygen program is used with m_interop == INTEROP_IMG and directly accumulates inside the registered OpenGL display texture.
extern "C" __global__ void __raygen__path_tracer_surface()
{
  //const uint2 theLaunchDim   = make_uint2(optixGetLaunchDimensions());
  const uint2 theLaunchIndex = make_uint2(optixGetLaunchIndex());

  PerRayData prd;
  
  float2 fragment;

  if (theLaunchParameters.picking.x < 0.0f) // Normal rendering, not picking.
  {
    // Initialize the random number generator seed from the linear pixel index and the iteration index.
    // PERF This template really generates a lot of instructions.
    prd.seed = tea<4>(theLaunchParameters.resolution.x * theLaunchIndex.y + theLaunchIndex.x, theLaunchParameters.iteration); 

    // Calculate primary ray direction from perspective camera position into the scene, in world space.
    fragment = make_float2(theLaunchIndex) + rng2(prd.seed); // Jitter sub-pixel location.
  }
  else // Picking ray.
  {
    prd.indexMaterial = -1; // Default result when not hitting anything.

    fragment = theLaunchParameters.picking;
  }

  const float2 ndc = (fragment / make_float2(theLaunchParameters.resolution)) * 2.0f - 1.0f; // Normalized device coordinates in range [-1, 1].

  generateCameraRay(theLaunchParameters, ndc, prd.pos, prd.wi);

  float3 radiance = integrator(prd);

#if USE_DEBUG_EXCEPTIONS // DEBUG Highlight numerical errors.
  if (isnan(radiance.x) || isnan(radiance.y) || isnan(radiance.z))
  {
    radiance = make_float3(1000000.0f, 0.0f, 0.0f); // super red
    //printf("NAN at (%d, %d)\n", theLaunchIndex.x, theLaunchIndex.y);
  }
  else if (isinf(radiance.x) || isinf(radiance.y) || isinf(radiance.z))
  {
    radiance = make_float3(0.0f, 1000000.0f, 0.0f); // super green
    //printf("INF at (%d, %d)\n", theLaunchIndex.x, theLaunchIndex.y);
  }
  else if (radiance.x < 0.0f || radiance.y < 0.0f || radiance.z < 0.0f)
  {
    radiance = make_float3(0.0f, 0.0f, 1000000.0f); // super blue
    //printf("NEG at (%d, %d)\n", theLaunchIndex.x, theLaunchIndex.y);
  }
#endif

  if (theLaunchParameters.picking.x < 0.0f) // Rendering.
  {
    const unsigned int index = theLaunchParameters.resolution.x * theLaunchIndex.y + theLaunchIndex.x;
    updateNoiseStatistics(theLaunchParameters.bufferNoiseStatistics[index],
                          radiance,
                          theLaunchParameters.iteration);

    if (0 < theLaunchParameters.iteration)
    {
      float4 colorAccum;
      surf2Dread(&colorAccum, theLaunchParameters.surface, theLaunchIndex.x * sizeof(float4), theLaunchIndex.y, cudaBoundaryModeZero); 

      const float t = 1.0f / static_cast<float>(theLaunchParameters.iteration + 1);
      radiance = lerp(make_float3(colorAccum), radiance, t);
    }
    surf2Dwrite(make_float4(radiance, 1.0f), theLaunchParameters.surface, theLaunchIndex.x * sizeof(float4), theLaunchIndex.y);
  }
  else // Picking.
  {
    theLaunchParameters.bufferPicking[0] = prd.indexMaterial;
  }
}

