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

/*
 * The triangle edge overlay uses two ray-tracing passes, followed by a display
 * composite:
 *
 * 1. Path tracing renders the normal materials, lighting, reflections, and
 *    shadows.
 * 2. Edge inspection traces camera rays to the nearest surface, treating meshes
 *    as opaque. At each triangle hit, it measures the distance to the projected
 *    triangle boundaries to produce an edge mask.
 * 3. Display compositing blends the chosen edge color over the shaded image
 *    after tonemapping.
 *
 * Edge visibility is ray traced; the lines themselves are calculated from
 * triangle boundaries.
 *
 * The edges do not interact with light. They receive no lighting, cast no
 * shadows, and do not appear in reflections. They are a viewport overlay; the
 * underlying shading and exported images remain unchanged.
 *
 * The edge mask refines for up to 64 samples, then is reused until the view,
 * geometry, or line width changes.
 */

#include <optix.h>

#include "camera_ray.h"
#include "config.h"
#include "hit_group_data.h"
#include "launch_parameters.h"
#include "random.h"
#include "triangle_edge_math.h"

extern "C" {
  __constant__ LaunchParameters theLaunchParameters;
}

// The inspection pass has its own sample sequence and never modifies a beauty
// path's random state. Recreate this sample in closest-hit for exact pixel math.
__forceinline__ __device__ float2 triangleEdgeSample()
{
  const uint3 index = optixGetLaunchIndex();
  unsigned int seed = tea<4>(
    theLaunchParameters.resolution.x * index.y + index.x,
    theLaunchParameters.triangleEdgeIteration);
  return make_float2(index.x, index.y) + rng2(seed);
}

__forceinline__ __device__ float3 triangleEdgeProject(const float3& position)
{
  const float3 delta = position - theLaunchParameters.cameraP;
  return make_float3(
    dot(delta, theLaunchParameters.cameraU) / dot(theLaunchParameters.cameraU, theLaunchParameters.cameraU),
    dot(delta, theLaunchParameters.cameraV) / dot(theLaunchParameters.cameraV, theLaunchParameters.cameraV),
    theLaunchParameters.cameraType
      ? dot(delta, theLaunchParameters.cameraW) / dot(theLaunchParameters.cameraW, theLaunchParameters.cameraW)
      : 1.0f);
}

extern "C" __global__ void __raygen__triangle_edges()
{
  // Launch one camera ray per pixel using a jittered subpixel position. This
  // pass has its own random sequence, independent of the shaded image samples.
  const uint3 index = optixGetLaunchIndex();
  const float2 ndc = triangleEdgeSample() / make_float2(theLaunchParameters.resolution) * 2.0f - 1.0f;
  float3 origin;
  float3 direction;

  generateCameraRay(theLaunchParameters, ndc, origin, direction);

  // The edge-only SBT traces visibility against opaque geometry. At the nearest
  // accepted triangle hit, closest-hit projects its three edges into pixel
  // coordinates and returns 1 if the sample is within half the line width of
  // an edge, otherwise 0. Sphere hits and misses also return 0. Thus geometry
  // hides edges behind it; the edges are measured, not intersected as lines.
  // Carry this float mask value through an unsigned-integer payload via bit casts.
  unsigned int coverageBits = __float_as_uint(0.0f);
  optixTrace(theLaunchParameters.handle,
             origin, direction, 0.0f, RT_DEFAULT_MAX, 0.0f,
             OptixVisibilityMask(0xFF),
             OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES | OPTIX_RAY_FLAG_DISABLE_ANYHIT,
             TYPE_RAY_RADIANCE, NUM_RAY_TYPES, 0,
             coverageBits);

  // Average the binary samples over successive iterations to estimate pixel
  // coverage and antialias the lines. Store only an edge mask: the display
  // shader later blends the chosen color over the tonemapped image, leaving
  // the accumulated HDR radiance and image exports unchanged.
  const unsigned int pixel = theLaunchParameters.resolution.x * index.y + index.x;
  float coverage = __uint_as_float(coverageBits);
  if (0 < theLaunchParameters.triangleEdgeIteration)
  {
    const float weight = 1.0f / (static_cast<float>(theLaunchParameters.triangleEdgeIteration) + 1.0f);
    coverage = lerp(theLaunchParameters.bufferTriangleEdges[pixel], coverage, weight);
  }
  theLaunchParameters.bufferTriangleEdges[pixel] = coverage;
}

extern "C" __global__ void __closesthit__triangle_edges()
{
  const HitGroupData* data = reinterpret_cast<const HitGroupData*>(optixGetSbtDataPointer());
  const GeometryData::TriangleMesh& mesh = data->geometryData.triangleMesh;
  const unsigned int primitive = optixGetPrimitiveIndex();
  const unsigned int first = primitive * 3;
  const uint3 triangle = mesh.indices ? mesh.indices[primitive] : make_uint3(first, first + 1, first + 2);

  // These positions already include morphing and skinning; OptiX supplies the
  // complete instance transform, including nonuniform and negative scale.
  const float3 p0 = triangleEdgeProject(optixTransformPointFromObjectToWorldSpace(mesh.positions[triangle.x]));
  const float3 p1 = triangleEdgeProject(optixTransformPointFromObjectToWorldSpace(mesh.positions[triangle.y]));
  const float3 p2 = triangleEdgeProject(optixTransformPointFromObjectToWorldSpace(mesh.positions[triangle.z]));
  const float2 halfResolution = make_float2(theLaunchParameters.resolution) * 0.5f;
  const float2 pixel = triangleEdgeSample() - halfResolution;
  const float halfWidth = 0.5f * theLaunchParameters.triangleEdgeWidth;

  const float distanceSquared = fminf(
    triangleEdgeDistanceSquared(p0, p1, pixel, halfResolution, halfWidth),
    fminf(triangleEdgeDistanceSquared(p1, p2, pixel, halfResolution, halfWidth),
          triangleEdgeDistanceSquared(p2, p0, pixel, halfResolution, halfWidth)));

  // Each triangle contributes the inner half of the line. Shared edges get
  // the requested full width; silhouettes remain correctly surface-occluded.
  optixSetPayload_0(__float_as_uint(distanceSquared <= halfWidth * halfWidth ? 1.0f : 0.0f));
}

extern "C" __global__ void __closesthit__triangle_edges_occlusion()
{
  // Point/sphere geometry hides triangle edges but has no triangle boundaries.
  optixSetPayload_0(__float_as_uint(0.0f));
}

extern "C" __global__ void __miss__triangle_edges()
{
  optixSetPayload_0(__float_as_uint(0.0f));
}
