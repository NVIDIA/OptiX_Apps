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

#include "vector_math.h"
#include <cfloat>

// Use 23 random bits plus a representable half-bin offset. Using 24 bits here
// would let the largest midpoint round to 1. Both endpoints must be excluded:
// u == 0 gives zero free flight; u == 1 gives log(0).
__host__ __device__ __forceinline__ float openIntervalSample(unsigned int bits)
{
  return (float(bits >> 9) + 0.5f) * (1.0f / 8388608.0f);
}

__host__ __device__ __forceinline__ double sampleVolumeDistance(float u,
                                                               float density)
{
  if (density <= 0.0f)
  {
    return double(RT_DEFAULT_MAX);
  }
  // log1pf preserves small optical depths that logf(1-u) would round to zero.
  // Divide in double precision: even a positive optical depth can otherwise
  // underflow to a zero distance in dense media with --use_fast_math enabled.
  return fmin(-double(log1pf(-u)) / double(density), double(RT_DEFAULT_MAX));
}

__host__ __device__ __forceinline__ float volumeTraceDistance(double distance)
{
  float bound = float(distance);
  if (bound < FLT_MIN)
  {
    // OptiX trace bounds are floats. Query geometry with a normal positive
    // bound and compare against the original double distance in closest-hit.
    // This changes the visibility query, never the physical free-flight sample.
    return RT_DEFAULT_MAX;
  }
  if (double(bound) < distance)
  {
    bound = nextafterf(bound, RT_DEFAULT_MAX);
  }
  return bound;
}

__host__ __device__ __forceinline__ void advanceVolumeCoordinate(float& position,
                                                                double& residual,
                                                                float direction,
                                                                double distance)
{
  // Carry sub-ULP motion into later steps instead of imposing a minimum distance
  // or forcing a nextafter step. Explicit rounding prevents CUDA fast-math from
  // reassociating away the compensation. The residual also retains motion that
  // is smaller than one ULP of a double at the absolute world-space position.
#if defined(__CUDA_ARCH__)
  const double displacement = __fma_rn(double(direction), distance, residual);
  const float next = __double2float_rn(__dadd_rn(double(position), displacement));
  residual = __dsub_rn(displacement, __dsub_rn(double(next), double(position)));
#else
  const double displacement = fma(double(direction), distance, residual);
  const float next = float(double(position) + displacement);
  residual = displacement - (double(next) - double(position));
#endif
  position = next;
}

__host__ __device__ __forceinline__ void advanceVolumePosition(float3& position,
                                                              double3& residual,
                                                              const float3 direction,
                                                              const double distance)
{
  // Visibility still uses a float origin; the residual preserves accumulated
  // motion, not geometry detail below the precision of OptiX intersection tests.
  advanceVolumeCoordinate(position.x, residual.x, direction.x, distance);
  advanceVolumeCoordinate(position.y, residual.y, direction.y, distance);
  advanceVolumeCoordinate(position.z, residual.z, direction.z, distance);
}

__host__ __device__ __forceinline__ float3 volumeTransmittance(float3 extinction,
                                                              double distance)
{
  return make_float3(expf(float(-double(extinction.x) * distance)),
                     expf(float(-double(extinction.y) * distance)),
                     expf(float(-double(extinction.z) * distance)));
}

// KHR_materials_scatter draft, Kulla-Conty multi- to single-scatter albedo.
__host__ __device__ __forceinline__ float singleScatterAlbedo(float color,
                                                              float g)
{
  if (color <= 0.0f)
  {
    return 0.0f;
  }
  if (color >= 1.0f)
  {
    return 1.0f;
  }
  const float s = clamp(4.09712f + 4.20863f * color -
                       sqrtf(9.59217f + 41.6808f * color + 17.7126f * color * color), 0.0f, 1.0f);
  const float s2 = s * s;
  // Avoid subtracting nearly equal numerator/denominator values near white,
  // particularly for strongly forward-scattering media.
  const float denominator = 1.0f - g * s2;
  return clamp(s2 < 0.5f ? 1.0f - (1.0f - g) * s2 / denominator
                         : (1.0f - s2) / denominator, 0.0f, 1.0f);
}

__host__ __device__ __forceinline__ float3 singleScatterAlbedo(float3 color,
                                                               float g)
{
  return make_float3(singleScatterAlbedo(color.x, g), singleScatterAlbedo(color.y, g), singleScatterAlbedo(color.z, g));
}

__host__ __device__ __forceinline__ float phaseHenyeyGreenstein(float cosine,
                                                                float g)
{
  const float a = fabsf(g);
  const float d = (1.0f - a) * (1.0f - a) + 2.0f * a * (1.0f - (g < 0.0f ? -cosine : cosine));
  return (0.25f * M_1_PIf) * ((1.0f - g) * (1.0f + g)) / (d * sqrtf(d));
}

// Cosine measured along the direction of travel: positive g scatters forward.
__host__ __device__ __forceinline__ float sampleHenyeyGreensteinCos(float u,
                                                                    float g)
{
  if (fabsf(g) < 1.0e-3f)
  {
    return 1.0f - 2.0f * u;
  }
  const float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * u);
  return clamp((1.0f + g * g - s * s) / (2.0f * g), -1.0f, 1.0f);
}
