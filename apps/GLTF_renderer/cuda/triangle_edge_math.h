//
// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//  * Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its contributors
//    may be used to endorse or promote products derived from this software
//    without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY EXPRESS
// OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
// OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
// IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//

#pragma once

#include <float.h>

#include "vector_math.h"

// Clip a parametric segment to one homogeneous half-space. Clipping before
// dividing by w also handles edges that cross the camera's eye plane.
__forceinline__ __host__ __device__ bool triangleEdgeClipPlane(
  const float a, const float b, float& first, float& last)
{
  if (a < 0.0f && b < 0.0f)
  {
    return false;
  }
  if (a < 0.0f)
  {
    first = fmaxf(first, a / (a - b));
  }
  else if (b < 0.0f)
  {
    last = fminf(last, a / (a - b));
  }
  return first <= last;
}

// a and b are homogeneous normalized image coordinates: (x / w, y / w).
// Orthographic projection uses w = 1. Pixel coordinates are relative to the
// image center. The image is expanded by halfWidth so nearby offscreen edges
// still contribute to the visible line.
__forceinline__ __host__ __device__ float triangleEdgeDistanceSquared(
  const float3& a, const float3& b, const float2& pixel,
  const float2& halfResolution, const float halfWidth)
{
  const float extentX = 1.0f + halfWidth / halfResolution.x;
  const float extentY = 1.0f + halfWidth / halfResolution.y;
  float first = 0.0f;
  float last  = 1.0f;

  if (!triangleEdgeClipPlane(a.z, b.z, first, last) ||
      !triangleEdgeClipPlane(a.x + extentX * a.z, b.x + extentX * b.z, first, last) ||
      !triangleEdgeClipPlane(extentX * a.z - a.x, extentX * b.z - b.x, first, last) ||
      !triangleEdgeClipPlane(a.y + extentY * a.z, b.y + extentY * b.z, first, last) ||
      !triangleEdgeClipPlane(extentY * a.z - a.y, extentY * b.z - b.y, first, last))
  {
    return FLT_MAX;
  }

  const float3 delta = b - a;
  float3 clippedA = a + delta * first;
  float3 clippedB = a + delta * last;

  if (clippedA.z <= 0.0f && clippedB.z <= 0.0f)
  {
    return FLT_MAX;
  }

  // An endpoint at the eye that survives all four image planes is the
  // homogeneous origin. Its segment projects to the other endpoint's point.
  if (clippedA.z <= 0.0f)
  {
    clippedA = clippedB;
  }
  if (clippedB.z <= 0.0f)
  {
    clippedB = clippedA;
  }

  const float2 p0 = make_float2(clippedA.x / clippedA.z, clippedA.y / clippedA.z) * halfResolution;
  const float2 p1 = make_float2(clippedB.x / clippedB.z, clippedB.y / clippedB.z) * halfResolution;
  const float2 edge = p1 - p0;
  const float lengthSquared = dot(edge, edge);
  const float t = (0.0f < lengthSquared)
    ? fminf(fmaxf(dot(pixel - p0, edge) / lengthSquared, 0.0f), 1.0f) : 0.0f;
  const float2 distance = pixel - (p0 + t * edge);
  return dot(distance, distance);
}
