//
// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//  * Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its contributors
//    may be used to endorse or promote products derived from this software
//    without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY EXPRESS
// OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
// OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN
// NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
// INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
// THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//

#pragma once

#include <cuda_runtime.h>
#include <cfloat>
#include <limits>
#include <math.h>

// GPU P95 selection uses fixed-size persistent scratch and copies one fraction
// to hostResult. Keep buffers alive until the stream completes, then read it.
size_t noisePercentileWorkspaceSize();
cudaError_t device_noise_percentile(cudaStream_t stream,
                                    const float2* statistics,
                                    unsigned int pixelCount,
                                    unsigned int sampleCount,
                                    void* workspace,
                                    float* hostResult);

// Linear HDR luminance floor; relative noise near black uses this denominator.
constexpr float NOISE_LUMINANCE_FLOOR = 1.0e-4f;
constexpr float NOISE_INFINITY = std::numeric_limits<float>::infinity();

__host__ __device__ __forceinline__ bool noiseFinite(float value)
{
  return value >= -FLT_MAX && value <= FLT_MAX;
}

// Track the mean luminance and sum of squared deviations (M2) with Welford's
// recurrence. Index zero starts a new accumulation without reading old memory.
// Statistics are separate from beauty accumulation and never alter path samples.
__host__ __device__ __forceinline__ void updateNoiseStatistics(float2& stats,
                                                              const float3& radiance,
                                                              unsigned int sampleIndex)
{
  const float luminance = 0.2126f * radiance.x + 0.7152f * radiance.y + 0.0722f * radiance.z;
  if (!noiseFinite(radiance.x) || !noiseFinite(radiance.y) || !noiseFinite(radiance.z) || !noiseFinite(luminance))
  {
    stats = make_float2(0.0f, NOISE_INFINITY);
    return;
  }
  if (sampleIndex == 0u)
  {
    stats = make_float2(luminance, 0.0f);
    return;
  }
  if (!noiseFinite(stats.x) || !noiseFinite(stats.y))
  {
    stats = make_float2(0.0f, NOISE_INFINITY);
    return;
  }

  const float delta = luminance - stats.x;
  const float count = float(sampleIndex) + 1.0f;
  const float mean = stats.x + delta / count;
  const float m2 = fmaf(delta, luminance - mean, stats.y);
  if (!noiseFinite(mean) || !noiseFinite(m2))
  {
    // Rare bright paths may overflow float moments. Treat these pixels as
    // noisy until accumulation resets rather than allowing a false zero.
    stats = make_float2(0.0f, NOISE_INFINITY);
    return;
  }
  stats = make_float2(mean, fmaxf(m2, 0.0f));
}

// Return a fraction, not a percentage: sqrt(sample variance / N) / brightness.
// Invalid statistics and fewer than two samples cannot establish convergence.
__host__ __device__ __forceinline__ float relativeNoise(const float2& stats,
                                                       unsigned int sampleCount)
{
  if (sampleCount < 2u || !noiseFinite(stats.x) || !noiseFinite(stats.y) || stats.y < 0.0f)
  {
    return NOISE_INFINITY;
  }
  const float varianceOfMean = stats.y / float(sampleCount - 1u) / float(sampleCount);
  return sqrtf(varianceOfMean) / fmaxf(stats.x, NOISE_LUMINANCE_FLOOR);
}
