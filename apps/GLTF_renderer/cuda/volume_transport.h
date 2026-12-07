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
#include "scatter.h"

// Shared by miss and closest-hit: a float trace bound may extend beyond the
// double-precision free-flight sample when that distance is subnormal in float.
__forceinline__ __device__ void stepVolume(PerRayData* prd)
{
  advanceVolumePosition(prd->pos, prd->positionResidual, prd->wi, prd->distance);
  const float3 transmittance = volumeTransmittance(prd->sigma_t, prd->distance);
  const float pdf = dot(prd->pdfVolume, prd->sigma_t * transmittance);
  if (pdf <= 0.0f)
  {
    prd->throughput = make_float3(0.0f);
    prd->typeEvent = BSDF_EVENT_ABSORB;
    return;
  }
  prd->throughput *= make_float3(prd->stack[prd->idxStack].scattering_bias) * transmittance / pdf;
  prd->typeEvent = BSDF_EVENT_VOLUME;
  prd->flags |= FLAG_VOLUME_SCATTERING_MISS;
}
