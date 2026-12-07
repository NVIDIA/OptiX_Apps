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

#include "GltfScatter.h"
#include <simdjson.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace
{
constexpr std::string_view extensionName = "KHR_materials_scatter";

void require(bool valid,
             const char* message)
{
  if (!valid)
  {
    throw std::runtime_error(std::string("KHR_materials_scatter: ") + message);
  }
}

float number(simdjson::dom::object object,
             const char* key,
             float fallback,
             float low,
             float high,
             bool open = false)
{
  simdjson::dom::element value;
  if (object[key].get(value) == simdjson::NO_SUCH_FIELD)
  {
    return fallback;
  }
  double result;
  require(value.get_double().get(result) == simdjson::SUCCESS && std::isfinite(result) &&
          (open ? low < result && result < high : low <= result && result <= high), key);
  // Keep valid open-interval values representable after conversion to float.
  const float valueFloat = static_cast<float>(result);
  return open ? std::fmax(std::nextafter(low, high), std::fmin(std::nextafter(high, low), valueFloat)) : valueFloat;
}

template<class VECTOR>
void vector(simdjson::dom::object object,
            const char* key,
            VECTOR& result,
            size_t count,
            float low,
            float high)
{
  simdjson::dom::element value;
  if (object[key].get(value) == simdjson::NO_SUCH_FIELD)
  {
    return;
  }
  simdjson::dom::array array;
  require(value.get_array().get(array) == simdjson::SUCCESS && array.size() == count, key);
  size_t i = 0;
  for (auto component : array)
  {
    double v;
    require(component.get_double().get(v) == simdjson::SUCCESS && std::isfinite(v) && low <= v && v <= high, key);
    result[i++] = static_cast<float>(v);
  }
}

size_t index(simdjson::dom::object object,
             const char* key,
             bool required,
             size_t fallback = 0)
{
  simdjson::dom::element value;
  if (object[key].get(value) == simdjson::NO_SUCH_FIELD)
  {
    require(!required, key);
    return fallback;
  }
  uint64_t result;
  require(value.get_uint64().get(result) == simdjson::SUCCESS && result <= std::numeric_limits<size_t>::max(), key);
  return static_cast<size_t>(result);
}

std::optional<fastgltf::TextureInfo> texture(simdjson::dom::object object,
                                             const char* key)
{
  simdjson::dom::element value;
  if (object[key].get(value) == simdjson::NO_SUCH_FIELD)
  {
    return {};
  }
  simdjson::dom::object info;
  require(value.get_object().get(info) == simdjson::SUCCESS, key);
  fastgltf::TextureInfo result;
  result.textureIndex = index(info, "index", true);
  result.texCoordIndex = index(info, "texCoord", false);
  simdjson::dom::element extensions;
  if (info["extensions"].get(extensions) != simdjson::NO_SUCH_FIELD)
  {
    simdjson::dom::object ext;
    require(extensions.get_object().get(ext) == simdjson::SUCCESS, "texture extensions");
    simdjson::dom::element transform;
    if (ext["KHR_texture_transform"].get(transform) != simdjson::NO_SUCH_FIELD)
    {
      simdjson::dom::object t;
      require(transform.get_object().get(t) == simdjson::SUCCESS, "KHR_texture_transform");
      result.transform = std::make_unique<fastgltf::TextureTransform>();
      const float max = std::numeric_limits<float>::max();
      result.transform->rotation = number(t, "rotation", 0, -max, max);
      vector(t, "offset", result.transform->uvOffset, 2, -max, max);
      vector(t, "scale", result.transform->uvScale, 2, -max, max);
      simdjson::dom::element coord;
      if (t["texCoord"].get(coord) != simdjson::NO_SUCH_FIELD)
      {
        result.transform->texCoordIndex = index(t, "texCoord", true);
      }
    }
  }
  return result;
}

uint32_t read32(const std::byte* p)
{
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
void append32(std::vector<std::byte>& bytes,
              uint32_t value)
{
  for (int i = 0; i < 4; ++i)
  {
    bytes.push_back(std::byte((value >> (i * 8)) & 255));
  }
}
}

fastgltf::Expected<fastgltf::Asset> loadGltfWithScatter(fastgltf::Parser& parser,
                                                        const std::filesystem::path& path,
                                                        fastgltf::Options options,
                                                        std::vector<std::optional<GltfScatter>>& materials)
{
  materials.clear();
  auto file = fastgltf::GltfDataBuffer::FromPath(path);
  if (file.error() != fastgltf::Error::None)
  {
    return file.error();
  }
  auto& data = file.get();
  const auto bytes = static_cast<fastgltf::span<std::byte>>(data);
  auto directory = path.parent_path();
  if (directory.empty())
  {
    directory = "./";
  }
  const bool binary = bytes.size() >= 4 && read32(bytes.data()) == 0x46546c67u;
  size_t jsonOffset = 0, jsonLength = bytes.size();
  if (binary)
  {
    require(bytes.size() >= 20 && read32(bytes.data() + 4) == 2 &&
            read32(bytes.data() + 8) == bytes.size() && read32(bytes.data() + 16) == 0x4e4f534au,
            "invalid GLB header");
    jsonOffset = 20;
    jsonLength = read32(bytes.data() + 12);
    require(jsonLength <= bytes.size() - jsonOffset, "invalid GLB JSON length");
  }
  std::string_view json(reinterpret_cast<const char*>(bytes.data() + jsonOffset), jsonLength);
  // The normal fastgltf path is unchanged for assets without this draft extension.
  if (json.find(extensionName) == std::string_view::npos && json.find("\\u") == std::string_view::npos)
  {
    return parser.loadGltf(data, directory, options);
  }

  simdjson::dom::parser jsonParser;
  simdjson::dom::object root;
  require(jsonParser.parse(json.data(), json.size()).get(root) == simdjson::SUCCESS, "invalid JSON");
  simdjson::dom::element materialList;
  if (root["materials"].get(materialList) != simdjson::NO_SUCH_FIELD)
  {
    simdjson::dom::array array;
    require(materialList.get_array().get(array) == simdjson::SUCCESS, "materials must be an array");
    materials.resize(array.size());
    size_t i = 0;
    for (auto material : array)
    {
      simdjson::dom::element ext, scatter;
      if (material["extensions"].get(ext) == simdjson::SUCCESS && ext[extensionName].get(scatter) == simdjson::SUCCESS)
      {
        simdjson::dom::object object;
        require(scatter.get_object().get(object) == simdjson::SUCCESS, "expected material object");
        auto& m = materials[i].emplace();
        m.strength = number(object, "scatterStrengthFactor", 0, 0, 1);
        m.anisotropy = number(object, "scatterAnisotropy", 0, -1, 1, true);
        vector(object, "multiscatterColorFactor", m.color, 3, 0, 1);
        m.strengthTexture = texture(object, "scatterStrengthTexture");
        m.colorTexture = texture(object, "multiscatterColorTexture");
        simdjson::dom::element excluded;
        require(ext["KHR_materials_unlit"].get(excluded) == simdjson::NO_SUCH_FIELD &&
                ext["KHR_materials_pbrSpecularGlossiness"].get(excluded) == simdjson::NO_SUCH_FIELD &&
                ext["KHR_materials_diffuse_transmission"].get(excluded) == simdjson::NO_SUCH_FIELD,
                "incompatible material extension");
      }
      ++i;
    }
  }

  // fastgltf predates this draft. Remove ONLY our implemented extension from its
  // required-extension check. Every other required extension is still validated.
  bool required = false;
  std::string filtered = "{";
  for (auto field : root)
  {
    if (filtered.size() > 1)
    {
      filtered += ',';
    }
    filtered += '"' + fastgltf::escapeString(field.key) + "\":";
    if (field.key != "extensionsRequired")
    {
      filtered += simdjson::to_string(field.value);
    }
    else
    {
      simdjson::dom::array array;
      require(field.value.get_array().get(array) == simdjson::SUCCESS, "extensionsRequired must be an array");
      filtered += '[';
      bool first = true;
      for (auto item : array)
      {
        std::string_view name;
        require(item.get_string().get(name) == simdjson::SUCCESS, "invalid required extension");
        if (name == extensionName)
        {
          required = true;
          continue;
        }
        if (!first)
        {
          filtered += ',';
        }
        filtered += simdjson::to_string(item);
        first = false;
      }
      filtered += ']';
    }
  }
  filtered += '}';
  std::vector<std::byte> container;
  if (binary)
  {
    while (filtered.size() % 4)
    {
      filtered += ' ';
    }
    const size_t tail = jsonOffset + jsonLength;
    require(filtered.size() <= UINT32_MAX - 20 && bytes.size() - tail <= UINT32_MAX - 20 - filtered.size(), "GLB too large");
    append32(container, 0x46546c67u);
    append32(container, 2);
    append32(container, static_cast<uint32_t>(20 + filtered.size() + bytes.size() - tail));
    append32(container, static_cast<uint32_t>(filtered.size()));
    append32(container, 0x4e4f534au);
    const auto* begin = reinterpret_cast<const std::byte*>(filtered.data());
    container.insert(container.end(), begin, begin + filtered.size());
    container.insert(container.end(), bytes.data() + tail, bytes.data() + bytes.size());
  }
  auto adapted = binary ? fastgltf::GltfDataBuffer::FromBytes(container.data(), container.size())
                        : fastgltf::GltfDataBuffer::FromBytes(reinterpret_cast<const std::byte*>(filtered.data()), filtered.size());
  if (adapted.error() != fastgltf::Error::None)
  {
    return adapted.error();
  }
  auto asset = parser.loadGltf(adapted.get(), directory, options);
  if (asset.error() != fastgltf::Error::None)
  {
    return asset;
  }
  if (required)
  {
    asset->extensionsRequired.emplace_back(extensionName);
  }
  for (const auto& scatter : materials)
  {
    if (scatter)
    {
      for (const auto* t : { &scatter->strengthTexture, &scatter->colorTexture })
      {
        if (*t)
        {
          const auto& info = t->value();
          const size_t coord = info.transform && info.transform->texCoordIndex ? *info.transform->texCoordIndex : info.texCoordIndex;
          require(info.textureIndex < asset->textures.size(), "texture index out of range");
          require(coord < 2, "only TEXCOORD_0 and TEXCOORD_1 are supported");
        }
      }
    }
  }
  return asset;
}
