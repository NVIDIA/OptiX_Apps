//
// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
//

#pragma once

#include "per_ray_data.h"
#include "shader_common.h"

// Surface survival is sampled only while a free flight is drawn. Once the walk
// budget is exhausted, the segment to the next boundary is deterministic.
__forceinline__ __host__ __device__ void applyVolumeTransmittance(PerRayData* prd)
{
  if (prd->idxStack > 0)
  {
    float3 transmittance = expf(prd->sigma_t * -prd->distance);
    if (prd->flags & FLAG_VOLUME_SAMPLE)
    {
      const float probability = dot(prd->pdfVolume, transmittance);
      transmittance = (probability > 0.0f) ? transmittance / probability : make_float3(0.0f);
    }
    prd->throughput *= transmittance;
    ++prd->walk;
  }
}

// Directions follow propagation, so positive g scatters forward. Clamp sample
// and evaluation alike, including scene-file values at the singular endpoints.
__forceinline__ __host__ __device__ float hgPhase(const float cosTheta, const float g)
{
  const float anisotropy = clamp(g, -0.99f, 0.99f);
  const float a = fabsf(anisotropy);
  const float c = clamp((anisotropy < 0.0f) ? -cosTheta : cosTheta, -1.0f, 1.0f);
  const float t = 1.0f - a;
  const float denominator = t * t + 2.0f * a * (1.0f - c);
  return (0.25f * M_1_PIf) * t * (1.0f + a) / (denominator * sqrtf(denominator));
}

__forceinline__ __host__ __device__ float3 sampleVolumeScattering(const float2 sample,
                                                               const float g,
                                                               const float3 propagation,
                                                               float& pdf)
{
  const float anisotropy = clamp(g, -0.99f, 0.99f);
  const float a = fabsf(anisotropy);
  const float t = 1.0f - a;
  const float denominator = 1.0f + a * (1.0f - 2.0f * sample.x);
  // HG inversion without division by g or a small-g approximation.
  float cosTheta = 1.0f - 2.0f * sample.x * t * t * (1.0f + a * (1.0f - sample.x))
                         / (denominator * denominator);
  cosTheta = clamp((anisotropy < 0.0f) ? -cosTheta : cosTheta, -1.0f, 1.0f);
  const float sinTheta = sqrtf(fmaxf(0.0f, (1.0f - cosTheta) * (1.0f + cosTheta)));
  const float phi = 2.0f * M_PIf * sample.y;
  const float3 direction = normalize(TBN(propagation).transformToWorld(
    make_float3(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta)));
  pdf = hgPhase(dot(propagation, direction), anisotropy);
  return direction;
}
