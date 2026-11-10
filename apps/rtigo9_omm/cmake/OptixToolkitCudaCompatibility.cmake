# Copyright (c) 2019-2026, NVIDIA CORPORATION. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


# Invoked after the toolkit's project() has selected its actual CUDA compiler.
# Only the OMM dependency setup passes this hook; application shaders and other
# third-party libraries do not receive these compatibility definitions.
if(NOT DEFINED CMAKE_CUDA_COMPILER_VERSION)
  message(FATAL_ERROR "OMM compatibility check requires an initialized CUDA compiler")
endif()

set(_omm_vector_header "${PROJECT_SOURCE_DIR}/ShaderUtil/include/OptiXToolkit/ShaderUtil/vec_math.h")
if(NOT EXISTS "${_omm_vector_header}")
  message(FATAL_ERROR "OMM vector header not found: ${_omm_vector_header}")
endif()

if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.0")
  file(READ "${_omm_vector_header}" _omm_vector_source)
  if(NOT _omm_vector_source MATCHES "OPTIX_APPS_OMM_LEGACY_VECTORS")
    set(_omm_anchor "#include <vector_types.h>")
    string(FIND "${_omm_vector_source}" "${_omm_anchor}" _omm_anchor_index)
    if(_omm_anchor_index EQUAL -1)
      message(FATAL_ERROR "Unexpected OMM vector header layout; compatibility patch was not applied")
    endif()
    # Keep this conditional in the installed header so the same source tree can
    # subsequently be rebuilt with CUDA 13 without replacing its native types.
    set(_omm_compat "\n\n// OPTIX_APPS_OMM_LEGACY_VECTORS: compatibility for CUDA toolkits before 13.0.\n#include <cuda_runtime_api.h>\n#if CUDART_VERSION < 13000\n")
    foreach(_omm_type double4 long4 ulong4 longlong4 ulonglong4)
      string(APPEND _omm_compat "#define ${_omm_type}_16a ${_omm_type}\n#define make_${_omm_type}_16a make_${_omm_type}\n")
    endforeach()
    string(APPEND _omm_compat "#endif\n")
    string(REPLACE "${_omm_anchor}" "${_omm_anchor}${_omm_compat}" _omm_vector_source "${_omm_vector_source}")
    file(WRITE "${_omm_vector_header}" "${_omm_vector_source}")
  endif()
  message(STATUS "rtigo9_omm dependency: CUDA ${CMAKE_CUDA_COMPILER_VERSION}, enabling legacy vector compatibility")
else()
  message(STATUS "rtigo9_omm dependency: CUDA ${CMAKE_CUDA_COMPILER_VERSION}, using native CUDA 13+ vector types")
endif()
