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

#pragma once

#ifndef PER_RAY_DATA_H
#define PER_RAY_DATA_H

#include "config.h"

#include <optix.h>

// Set when reaching a closesthit program.
#define FLAG_HIT        0x00000001

// Pass down material.flags through to the BSDFs.
#define FLAG_THINWALLED 0x0000002

// The radiance ray ends at a finite sampled collision distance.
#define FLAG_VOLUME_SCATTERING      0x00000010
// A free-flight proposal was drawn; surface survival needs its likelihood weight.
#define FLAG_VOLUME_SAMPLE          0x00000040
// Phase continuation cannot reach another vertex within the global path limit.
#define FLAG_LAST_PATH_SEGMENT      0x00000080

// Small 4 entries deep material stack. Entry 0 is vacuum.
#define MATERIAL_STACK_LAST  3
#define MATERIAL_STACK_SIZE  4


// The type of events created by BSDF or phase-function sampling.
enum Bsdf_event_type {
  BSDF_EVENT_ABSORB       = 0,

  BSDF_EVENT_DIFFUSE      = 1,
  BSDF_EVENT_GLOSSY       = 1 << 1,
  BSDF_EVENT_SPECULAR     = 1 << 2,
  BSDF_EVENT_REFLECTION   = 1 << 3,
  BSDF_EVENT_TRANSMISSION = 1 << 4,

  BSDF_EVENT_VOLUME       = 1 << 5,

  BSDF_EVENT_DIFFUSE_REFLECTION    = BSDF_EVENT_DIFFUSE  | BSDF_EVENT_REFLECTION,
  BSDF_EVENT_DIFFUSE_TRANSMISSION  = BSDF_EVENT_DIFFUSE  | BSDF_EVENT_TRANSMISSION,
  BSDF_EVENT_GLOSSY_REFLECTION     = BSDF_EVENT_GLOSSY   | BSDF_EVENT_REFLECTION,
  BSDF_EVENT_GLOSSY_TRANSMISSION   = BSDF_EVENT_GLOSSY   | BSDF_EVENT_TRANSMISSION,
  BSDF_EVENT_SPECULAR_REFLECTION   = BSDF_EVENT_SPECULAR | BSDF_EVENT_REFLECTION,
  BSDF_EVENT_SPECULAR_TRANSMISSION = BSDF_EVENT_SPECULAR | BSDF_EVENT_TRANSMISSION,

  BSDF_EVENT_FORCE_32_BIT = 0xffffffffU
};


struct MaterialStack
{
  float4 absorption_ior;  // .xyz = absorption coefficient (sigma_a), .w = index of refraction.
  float4 scattering_bias; // .xyz = scattering coefficient (sigma_s), .w = directional bias.
};


// Note that the fields are ordered by CUDA alignment restrictions.
struct PerRayData
{
  // 16-byte alignment
  // Small material stack tracking IOR, absorption ansd scattering coefficients of the entered materials. Entry 0 is vacuum.
  MaterialStack stack[MATERIAL_STACK_SIZE];
  
  // 8-byte alignment
  
  // 4-byte alignment
  int    idxStack;    // Top of material stack index.
  
  float3 pos;         // Current surface hit point or volume sample point, in world space
  float  distance;    // Distance from the ray origin to the current position, in world space. Needed for absorption of nested materials.
  
  float3 wo;          // Outgoing direction, to observer, in world space.
  float3 wi;          // Incoming direction, to light, in world space.

  float3 radiance;    // Radiance along the current path segment.
  float  pdf;         // Last BSDF or phase direction PDF, tracked for emitter MIS.
  
  float3 throughput;  // The current path troughput. Starts white and gets modulated with bsdf_over_pdf with each sample.
  
  unsigned int flags; // Bitfield with flags. See FLAG_* defines above for its contents.

  float3 sigma_t;     // Extinction coefficient (sigma_a + sigma_s) in a homogeneous medium.
  int    walk;        // Number of random walk steps done through scattering volume.
  float3 pdfVolume;   // Volume extinction sample pdf. Used to adjust the throughput along the random walk.

  Bsdf_event_type eventType; // Last BSDF or phase event; zero terminates the path.

  unsigned int seed;  // Random number generator input.
};


// Alias the PerRayData pointer and an uint2 for the payload split and merge operations. This generates only move instructions.
// (FIXME Technically reading a different type from a union than was last written
// is undefined behavior in C++ but compilers usually do the necessary memory aliasing.)
typedef union
{
  PerRayData* ptr;
  uint2       dat;
} Payload;

__forceinline__ __device__ uint2 splitPointer(PerRayData* ptr)
{
  Payload payload;

  payload.ptr = ptr;

  return payload.dat;
}

__forceinline__ __device__ PerRayData* mergePointer(unsigned int p0, unsigned int p1)
{
  Payload payload;

  payload.dat.x = p0;
  payload.dat.y = p1;

  return payload.ptr;
}

#endif // PER_RAY_DATA_H
