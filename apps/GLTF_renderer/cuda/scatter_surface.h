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

#include <optix.h>
#include <OptiXToolkit/ShaderUtil/OptixSelfIntersectionAvoidance.h>
#include <cfloat>

#include "geometry_data.h"

// Numerical surface offsets must not shrink with a sampled scattering distance.
// Reuse the toolkit's triangle reconstruction and transformation error bounds;
// its directed rounding places the chosen origin beyond the uncertainty region.
__device__ __forceinline__ float3 scatterSurfaceOrigin(const GeometryData::TriangleMesh& mesh,
                                                       const float3 direction,
                                                       const float /*sceneEpsilon*/)
{
  const unsigned int primitive = optixGetPrimitiveIndex();
  uint3 triangle;
  if (mesh.indices)
  {
    triangle = mesh.indices[primitive];
  }
  else
  {
    const unsigned int first = primitive * 3;
    triangle = make_uint3(first, first + 1, first + 2);
  }

  float3 objectPosition;
  float3 objectNormal;
  float objectOffset;
  SelfIntersectionAvoidance::getSafeTriangleSpawnOffset(objectPosition,
                                                       objectNormal,
                                                       objectOffset,
                                                       mesh.positions[triangle.x],
                                                       mesh.positions[triangle.y],
                                                       mesh.positions[triangle.z],
                                                       optixGetTriangleBarycentrics());

  float3 worldPosition;
  float3 worldNormal;
  float worldOffset;
  SelfIntersectionAvoidance::transformSafeSpawnOffset(worldPosition,
                                                     worldNormal,
                                                     worldOffset,
                                                     objectPosition,
                                                     objectNormal,
                                                     objectOffset);

  float3 front;
  float3 back;
  SelfIntersectionAvoidance::offsetSpawnPoint(front,
                                            back,
                                            worldPosition,
                                            worldNormal,
                                            worldOffset);
  return dot(direction, worldNormal) >= 0.0f ? front : back;
}

__device__ __forceinline__ float3 scatterSurfaceOrigin(const GeometryData::SphereMesh& /*mesh*/,
                                                       const float3 direction,
                                                       const float sceneEpsilon)
{
  float4 sphere;
  optixGetSphereData(optixGetGASTraversableHandle(),
                     optixGetPrimitiveIndex(),
                     optixGetSbtGASIndex(),
                     optixGetRayTime(),
                     &sphere);
  const float3 center = make_float3(sphere.x, sphere.y, sphere.z);
  // Object-ray getters are not available in closest-hit. Transform the world
  // ray explicitly; this reconstruction is part of the sphere heuristic below.
  const float3 origin = optixTransformPointFromWorldToObjectSpace(optixGetWorldRayOrigin());
  const float3 rayDirection = optixTransformVectorFromWorldToObjectSpace(optixGetWorldRayDirection());
  const double distance = double(optixGetRayTmax());

  // Subtract the center before advancing, then reproject onto the analytic
  // sphere. Double intermediates retain the radial direction when world/object
  // coordinates are large relative to the radius.
  const double x = double(origin.x) - double(center.x) + distance * double(rayDirection.x);
  const double y = double(origin.y) - double(center.y) + distance * double(rayDirection.y);
  const double z = double(origin.z) - double(center.z) + distance * double(rayDirection.z);
  const double radialLength = sqrt(x * x + y * y + z * z);
  float3 objectNormal;
  if (radialLength > 0.0)
  {
    objectNormal = make_float3(float(x / radialLength),
                              float(y / radialLength),
                              float(z / radialLength));
  }
  else
  {
    objectNormal = normalize(-rayDirection);
  }
  const float3 objectPosition = make_float3(__fmaf_rn(sphere.w, objectNormal.x, center.x),
                                          __fmaf_rn(sphere.w, objectNormal.y, center.y),
                                          __fmaf_rn(sphere.w, objectNormal.z, center.z));

  // The toolkit's triangle guarantee does not cover built-in sphere intersection
  // errors. Include the transformed ray origin and traveled displacement in
  // this scale estimate to allow for their reconstruction errors as well as
  // sphere reprojection. This margin and scene epsilon remain a heuristic,
  // not a proven bound for every sphere or world-to-object transformation.
  const double centerScale = fmax(fmax(fabs(double(center.x)), fabs(double(center.y))), fabs(double(center.z)));
  const double originScale = fmax(fmax(fabs(double(origin.x)), fabs(double(origin.y))), fabs(double(origin.z)));
  const double directionScale = fmax(fmax(fabs(double(rayDirection.x)), fabs(double(rayDirection.y))), fabs(double(rayDirection.z)));
  const double objectScale = centerScale + fabs(double(sphere.w)) + originScale + fabs(distance) * directionScale;
  const float objectOffset = float(fmin(16.0 * double(FLT_EPSILON) * objectScale, double(FLT_MAX)));
  float3 worldPosition;
  float3 worldNormal;
  float worldOffset;
  SelfIntersectionAvoidance::transformSafeSpawnOffset(worldPosition,
                                                     worldNormal,
                                                     worldOffset,
                                                     objectPosition,
                                                     objectNormal,
                                                     objectOffset);
  worldOffset = fmaxf(worldOffset, sceneEpsilon);

  // Directed rounding in offsetSpawnPoint keeps even a small positive margin
  // from disappearing when added to a larger position component.
  float3 front;
  float3 back;
  SelfIntersectionAvoidance::offsetSpawnPoint(front,
                                            back,
                                            worldPosition,
                                            worldNormal,
                                            worldOffset);
  return dot(direction, worldNormal) >= 0.0f ? front : back;
}
