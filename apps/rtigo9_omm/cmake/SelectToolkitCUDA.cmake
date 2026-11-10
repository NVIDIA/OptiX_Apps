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


# Resolve CUDA before launching the toolkit's separate CMake process. Explicit
# -D selections take precedence over inherited environment defaults.
function(select_omm_toolkit_cuda output_args output_cache_key)
  set(_root "${CUDAToolkit_ROOT}")
  set(_compiler "${CMAKE_CUDA_COMPILER}")
  set(_toolset "${CMAKE_GENERATOR_TOOLSET}")
  if(NOT _root AND NOT _compiler AND NOT _toolset MATCHES "(^|,)cuda=")
    if(NOT "$ENV{CUDACXX}" STREQUAL "")
      set(_compiler "$ENV{CUDACXX}")
    elseif(NOT "$ENV{CUDAToolkit_ROOT}" STREQUAL "")
      set(_root "$ENV{CUDAToolkit_ROOT}")
    elseif(NOT "$ENV{CUDA_PATH}" STREQUAL "")
      set(_root "$ENV{CUDA_PATH}")
    endif()
  endif()
  set(_args)
  if(_root OR _compiler)
    if(_root)
      get_filename_component(_root "${_root}" REALPATH)
    endif()
    if(NOT _compiler)
      set(_compiler "${_root}/bin/nvcc.exe")
    endif()
    if(NOT EXISTS "${_compiler}")
      message(FATAL_ERROR "Selected CUDA compiler does not exist: ${_compiler}")
    endif()
    get_filename_component(_compiler "${_compiler}" REALPATH)
    get_filename_component(_bin "${_compiler}" DIRECTORY)
    get_filename_component(_compiler_root "${_bin}" DIRECTORY)
    if(_root)
      string(TOLOWER "${_root}" _root_compare)
      string(TOLOWER "${_compiler_root}" _compiler_compare)
      if(NOT _root_compare STREQUAL _compiler_compare)
        message(FATAL_ERROR "CUDAToolkit_ROOT and CMAKE_CUDA_COMPILER select different CUDA installations")
      endif()
    else()
      set(_root "${_compiler_root}")
    endif()
    list(APPEND _args "-DCUDAToolkit_ROOT=${_root}" "-DCMAKE_CUDA_COMPILER=${_compiler}")
    if(_toolset MATCHES "(^|,)cuda=")
      message(FATAL_ERROR "Select CUDA with CUDAToolkit_ROOT/CMAKE_CUDA_COMPILER or CMAKE_GENERATOR_TOOLSET, not both")
    endif()
    if(_toolset)
      string(APPEND _toolset ",")
    endif()
    # Selecting the VS integration is necessary as well as setting the compiler:
    # without it Visual Studio can choose a newer installed toolkit.
    string(APPEND _toolset "cuda=${_root}")
    message(STATUS "OMM toolkit CUDA installation: ${_root}")
  endif()
  if(_toolset)
    list(APPEND _args "-T${_toolset}")
  endif()
  string(MD5 _cache_key "${_root}|${_compiler}|${_toolset}")
  set(${output_args} "${_args}" PARENT_SCOPE)
  set(${output_cache_key} "${_cache_key}" PARENT_SCOPE)
endfunction()
