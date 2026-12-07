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

#include <fastgltf/core.hpp>
#include <optional>
#include <vector>

// App-owned draft extension data. Keep the installed fastgltf ABI unchanged.
struct GltfScatter
{
  float strength = 0.0f;
  float anisotropy = 0.0f;
  fastgltf::math::nvec3 color = fastgltf::math::nvec3(1);
  std::optional<fastgltf::TextureInfo> strengthTexture;
  std::optional<fastgltf::TextureInfo> colorTexture;
};

// Load .gltf or .glb with draft KHR_materials_scatter support without changing
// fastgltf's ABI. Clears materials on entry; when populated, entries follow the
// asset's material indices, with nullopt for materials without the extension.
// Adapts the required-extension list in memory so fastgltf accepts this draft;
// other required extensions and GLB binary data are preserved. No file is changed.
// I/O and parser failures return fastgltf errors; adapter validation failures
// (invalid container or scatter data) throw std::runtime_error.
fastgltf::Expected<fastgltf::Asset> loadGltfWithScatter(fastgltf::Parser& parser,
                                                        const std::filesystem::path& path,
                                                        fastgltf::Options options,
                                                        std::vector<std::optional<GltfScatter>>& materials);
