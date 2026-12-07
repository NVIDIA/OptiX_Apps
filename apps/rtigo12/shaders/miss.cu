/* 
 * Copyright (c) 2013-2020, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "config.h"

#include <optix.h>

#include "per_ray_data.h"
#include "light_definition.h"
#include "random_number_generators.h"
#include "shader_common.h"
#include "system_data.h"
#include "transform.h"
#include "volume_scattering.h"

extern "C" __constant__ SystemData sysData;


extern "C" __global__ void __miss__shadow()
{
  optixSetPayload_0(1); // isVisible != 0
}


// PERF: Shade volume vertices in MS so phase/light state stays out of RG.
// Reuse the existing light callables and shadow miss.
__forceinline__ __device__ void stepVolume(PerRayData* thePrd)
{
  const float3 propagation = thePrd->wi;

  // Calculate the new position at the end of the random walk ray segment.
  thePrd->pos += propagation * thePrd->distance;

  // Change the throughput along the random walk according to the current extinction and the sampled density.
  const float3 transmittance = expf(thePrd->sigma_t * -thePrd->distance);
  
  const float pdf = dot(thePrd->pdfVolume, thePrd->sigma_t * transmittance);
  
  thePrd->throughput *= make_float3(thePrd->stack[thePrd->idxStack].scattering_bias) * transmittance / pdf;

  const float g = thePrd->stack[thePrd->idxStack].scattering_bias.w;

  // Leave flags unchanged: ray generation clears FLAG_HIT before each trace,
  // and a volume collision must keep it clear so the next ray has no surface
  // epsilon. The volume-sampling flags are reset before the next segment.
  // Continuation is sampled here even when USE_VOLUME_NEE is 0; no separate
  // volume-miss flag is needed to request phase sampling in ray generation.
  // Keep the phase PDF for the complementary MIS weight on a subsequent light hit.
  thePrd->eventType = BSDF_EVENT_VOLUME;
  thePrd->wi = sampleVolumeScattering(rng2(thePrd->seed), g, propagation, thePrd->pdf);

  // Increment the number of steps done for the random walk
  ++thePrd->walk;

#if USE_VOLUME_NEE
  const int numLights = sysData.numLights;
  if (!sysData.directLighting || numLights <= 0 || isNull(thePrd->throughput))
  {
    return;
  }

  const int indexLight = (1 < numLights) ? clamp(static_cast<int>(floorf(rng(thePrd->seed) * numLights)), 0, numLights - 1) : 0;
  const LightDefinition& light = sysData.lightDefinitions[indexLight];
  const int callLight = NUM_LENS_TYPES + light.typeLight;
  const LightSample lightSample = optixDirectCall<LightSample, const LightDefinition&, PerRayData*>(callLight, light, thePrd);

  if (lightSample.pdf <= 0.0f || lightSample.distance <= sysData.sceneEpsilon)
  {
    return;
  }

  const float phase = hgPhase(dot(propagation, lightSample.direction), g);
  const float weightMIS = (TYPE_LIGHT_POINT <= light.typeLight || (thePrd->flags & FLAG_LAST_PATH_SEGMENT))
                        ? 1.0f : balanceHeuristic(lightSample.pdf / float(numLights), phase);
  const float scale = phase * float(numLights) * weightMIS;

  // A medium vertex has no surface to offset. Geometry, including refractive
  // boundaries, blocks the connection; the remaining segment is homogeneous.
  unsigned int isVisible = 0;
  optixTrace(sysData.topObject,
             thePrd->pos, lightSample.direction,
             0.0f, lightSample.distance - sysData.sceneEpsilon, 0.0f,
             OptixVisibilityMask(0xFF),
             OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,
             0, 0, TYPE_RAY_SHADOW,
             isVisible);

  if (isVisible)
  {
    const float3 transmittanceLight = expf(thePrd->sigma_t * -lightSample.distance);
    thePrd->radiance += thePrd->throughput * lightSample.radiance_over_pdf * transmittanceLight * scale;
  }
#endif
}


__forceinline__ __device__ float environmentMIS(const PerRayData* thePrd, const float lightPdf)
{
  if (sysData.directLighting)
  {
    if (thePrd->eventType & (BSDF_EVENT_DIFFUSE | BSDF_EVENT_GLOSSY))
    {
      return balanceHeuristic(thePrd->pdf, lightPdf);
    }
#if USE_VOLUME_NEE
    if (thePrd->eventType & BSDF_EVENT_VOLUME)
    {
      return balanceHeuristic(thePrd->pdf, lightPdf / float(sysData.numLights));
    }
#endif
  }
  return 1.0f;
}


// Not actually a light. Never appears inside the sysLightDefinitions.
extern "C" __global__ void __miss__env_null()
{
  // Get the current rtPayload pointer from the unsigned int payload registers p0 and p1.
  PerRayData* thePrd = mergePointer(optixGetPayload_0(), optixGetPayload_1());

  if (thePrd->flags & FLAG_VOLUME_SCATTERING)
  {
    stepVolume(thePrd);
    return; // Continue the random walk.
  }

  // The null environment adds nothing to the radiance.
  thePrd->eventType = BSDF_EVENT_ABSORB;
}


extern "C" __global__ void __miss__env_constant()
{
  // Get the current rtPayload pointer from the unsigned int payload registers p0 and p1.
  PerRayData* thePrd = mergePointer(optixGetPayload_0(), optixGetPayload_1());

  if (thePrd->flags & FLAG_VOLUME_SCATTERING)
  {
    stepVolume(thePrd);
    return; // Continue the random walk.
  }

  // The environment light is always in the first element.
  float3 emission = sysData.lightDefinitions[0].emission; // Constant emission.

  emission *= environmentMIS(thePrd, 0.25f * M_1_PIf);

  thePrd->radiance += thePrd->throughput * emission; 
  thePrd->eventType = BSDF_EVENT_ABSORB;
}


extern "C" __global__ void __miss__env_sphere()
{
  // Get the current rtPayload pointer from the unsigned int payload registers p0 and p1.
  PerRayData* thePrd = mergePointer(optixGetPayload_0(), optixGetPayload_1());

  if (thePrd->flags & FLAG_VOLUME_SCATTERING)
  {
    stepVolume(thePrd);
    return; // Continue the random walk.
  }

  // The environment light is always in the first element.
  const LightDefinition& light = sysData.lightDefinitions[0];

  // Transform the ray.direction from world space to light object space.
  const float3 R = transformVector(light.oriInv, thePrd->wi);

  // All lights shine down the positive z-axis in this renderer.
  const float u = (atan2f(-R.x, R.z) + M_PIf) * 0.5f * M_1_PIf;
  // Texture is with origin at lower left, v == 0.0f is south pole.
  const float v = acosf(-R.y) * M_1_PIf;

  float3 emission = make_float3(tex2D<float4>(light.textureEmission, u, v));

  // Match the filtered environment PDF used by the light sampler.
  emission *= environmentMIS(thePrd, intensity(emission) * light.invIntegral);
  
  thePrd->radiance += thePrd->throughput * emission * light.emission;
  thePrd->eventType = BSDF_EVENT_ABSORB;
}
