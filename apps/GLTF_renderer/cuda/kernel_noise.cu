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


#include "noise_statistics.h"

namespace
{
constexpr unsigned int HISTOGRAM_BINS = 256;

struct NoisePercentileWorkspace
{
  unsigned int histogram[HISTOGRAM_BINS];
  unsigned int prefix;
  unsigned int rank;
  float result;
};

__global__ void initializeNoisePercentile(NoisePercentileWorkspace* workspace,
                                          unsigned int pixelCount)
{
  workspace->prefix = 0;
  // Nearest rank uses ceil(0.95 * pixelCount), converted to a zero-based rank.
  workspace->rank = static_cast<unsigned int>((95ull * pixelCount + 99ull) / 100ull - 1ull);
  workspace->result = NOISE_INFINITY;
}

__global__ void histogramNoise(const float2* statistics,
                               unsigned int pixelCount,
                               unsigned int sampleCount,
                               unsigned int shift,
                               NoisePercentileWorkspace* workspace)
{
  __shared__ unsigned int bins[HISTOGRAM_BINS];
  bins[threadIdx.x] = 0;
  __syncthreads();

  const unsigned int prefix = workspace->prefix;
  const unsigned int mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
  const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
  for (unsigned long long index = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < pixelCount;
       index += stride)
  {
    const float noise = relativeNoise(statistics[index], sampleCount);
    // Nonnegative IEEE floats sort by their bit patterns, including +infinity.
    // Canonicalize signed zero so that it has the same order as positive zero.
    const unsigned int key = __float_as_uint(noise == 0.0f ? 0.0f : noise);
    if ((key & mask) == prefix)
    {
      atomicAdd(&bins[(key >> shift) & 0xffu], 1u);
    }
  }
  __syncthreads();

  if (bins[threadIdx.x] != 0)
  {
    atomicAdd(&workspace->histogram[threadIdx.x], bins[threadIdx.x]);
  }
}

__global__ void selectNoiseByte(NoisePercentileWorkspace* workspace,
                                unsigned int shift)
{
  unsigned int rank = workspace->rank;
  for (unsigned int bin = 0; bin < HISTOGRAM_BINS; ++bin)
  {
    const unsigned int count = workspace->histogram[bin];
    if (rank < count)
    {
      workspace->prefix |= bin << shift;
      workspace->rank = rank;
      if (shift == 0)
      {
        workspace->result = __uint_as_float(workspace->prefix);
      }
      return;
    }
    rank -= count;
  }
}
}

size_t noisePercentileWorkspaceSize()
{
  return sizeof(NoisePercentileWorkspace);
}

cudaError_t device_noise_percentile(cudaStream_t stream,
                                    const float2* statistics,
                                    unsigned int pixelCount,
                                    unsigned int sampleCount,
                                    void* workspace,
                                    float* hostResult)
{
  if (statistics == nullptr || pixelCount == 0 || workspace == nullptr || hostResult == nullptr)
  {
    return cudaErrorInvalidValue;
  }

  auto* selection = static_cast<NoisePercentileWorkspace*>(workspace);
  initializeNoisePercentile<<<1, 1, 0, stream>>>(selection, pixelCount);
  cudaError_t result = cudaGetLastError();
  if (result != cudaSuccess)
  {
    return result;
  }

  if (sampleCount >= 2)
  {
    const unsigned int blocks = static_cast<unsigned int>(
      (static_cast<unsigned long long>(pixelCount) + HISTOGRAM_BINS - 1) / HISTOGRAM_BINS);
    const unsigned int gridSize = blocks < 256 ? blocks : 256;
    for (unsigned int pass = 0; pass < sizeof(float); ++pass)
    {
      const unsigned int shift = 24u - pass * 8u;
      result = cudaMemsetAsync(selection->histogram, 0, sizeof(selection->histogram), stream);
      if (result != cudaSuccess)
      {
        return result;
      }
      histogramNoise<<<gridSize, HISTOGRAM_BINS, 0, stream>>>(statistics, pixelCount, sampleCount, shift, selection);
      result = cudaGetLastError();
      if (result != cudaSuccess)
      {
        return result;
      }
      selectNoiseByte<<<1, 1, 0, stream>>>(selection, shift);
      result = cudaGetLastError();
      if (result != cudaSuccess)
      {
        return result;
      }
    }
  }
  return cudaMemcpyAsync(hostResult, &selection->result, sizeof(float), cudaMemcpyDeviceToHost, stream);
}
