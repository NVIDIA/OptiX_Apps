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

if(NOT WIN32)
  message(FATAL_ERROR "This script must be run on Windows.")
endif()

cmake_minimum_required(VERSION 3.17)

# Determine Visual Studio compiler version by analyzing the cl.exe output.
execute_process(COMMAND "cl.exe" OUTPUT_VARIABLE dummy ERROR_VARIABLE cl_info_string)

message("cl_info_string  = " "${cl_info_string}")

string(REGEX REPLACE ".*Version (..).(..).*" "\\1.\\2" cl_version ${cl_info_string})
string(REGEX MATCH "x64|x86" cl_architecture ${cl_info_string})

message("cl_version      = " "${cl_version}")
message("cl_architecture = " "${cl_architecture}")

# Only 64-bit is supported.
if ("${cl_architecture}" STREQUAL "x64")
  set(BUILD_ARCH x64)
else()
  message(FATAL_ERROR "Unsupported CPU architecture ${cl_architecture}")
endif()

# MSVC_VERSION in CMake (https://cmake.org/cmake/help/latest/variable/MSVC_VERSION.html) 
# identifies compiler versions by using the cl.exe majorminor string:
# 1200      = VS  6.0
# 1300      = VS  7.0
# 1310      = VS  7.1
# 1400      = VS  8.0  (v80  toolset)
# 1500      = VS  9.0  (v90  toolset)
# 1600      = VS 10.0  (v100 toolset)
# 1700      = VS 11.0  (v110 toolset)
# 1800      = VS 12.0  (v120 toolset)
# 1900      = VS 14.0  (v140 toolset) VS 2015
# 1910-1919 = VS 15.0  (v141 toolset) VS 2017
# 1920-1929 = VS 16.0  (v142 toolset) VS 2019
# 1930-1949 = VS 17.0  (v143 toolset) VS 2022
# 1950-1959 = VS 18.0  (v145 toolset) VS 2026

set(MSVC_SOLUTION_EXT "sln")
if(${cl_version} VERSION_EQUAL "19.00")
  # MSVS 2015 with VC 14.0
  set(GENERATOR "Visual Studio 14 2015")
  set(MSVC_TOOLSET "msvc-14.0")
elseif((${cl_version} VERSION_GREATER_EQUAL "19.10") AND (${cl_version} VERSION_LESS_EQUAL "19.19"))
  # MSVS 2017 with VC toolset 14.1
  set(GENERATOR "Visual Studio 15 2017")
  set(MSVC_TOOLSET "msvc-14.1")
elseif((${cl_version} VERSION_GREATER_EQUAL "19.20") AND (${cl_version} VERSION_LESS_EQUAL "19.29"))
  # MSVS 2019 with VC toolset 14.2
  set(GENERATOR "Visual Studio 16 2019")
  set(MSVC_TOOLSET "msvc-14.2")
elseif((${cl_version} VERSION_GREATER_EQUAL "19.30") AND (${cl_version} VERSION_LESS_EQUAL "19.49"))
  # MSVS 2022 with VC toolset 14.3
  set(GENERATOR "Visual Studio 17 2022")
  set(MSVC_TOOLSET "msvc-14.3")
elseif((${cl_version} VERSION_GREATER_EQUAL "19.50") AND (${cl_version} VERSION_LESS_EQUAL "19.59"))
  set(GENERATOR "Visual Studio 18 2026")
  set(MSVC_TOOLSET "msvc-14.5")
  set(MSVC_SOLUTION_EXT "slnx")
endif()

#message("CMAKE_COMMAND = " "${CMAKE_COMMAND}")
#message("GENERATOR     = " "${GENERATOR}")
#message("MSVC_TOOLSET  = " "${MSVC_TOOLSET}")

if (NOT GENERATOR)
  message("Please check if you're running the 3rdparty.cmd inside the correct x64 Native Tools Command Prompt for VS2017, VS2019 or 2022")
  message("If yes, then check if the cl_info_string in line 34 is matching the expected regular expression in line 38.")
  message("This can fail on localized language systems where cl.exe is not reporting the expected 'Version' string.")
  message("In that case you can adjust the regular expression or hardcode the GENERATOR and MSVC_TOOLSET.")
  # For example like this for MSVS 2022:
  # set(GENERATOR "Visual Studio 17 2022")
  # set(MSVC_TOOLSET "msvc-14.3")
  message(FATAL_ERROR, "No suitable Visual Studio GENERATOR found.")
endif()

message("Creating 3rdparty library folder for ${GENERATOR} ${BUILD_ARCH}")

set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty" CACHE PATH "default install path" FORCE)

set(DOWNLOAD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/downloads")
set(PATCH_DIR    "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/patches")

set(SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/temp/sources")
set(BUILD_DIR  "${CMAKE_CURRENT_SOURCE_DIR}/temp/build/${MSVC_TOOLSET}")

set(BUILD_DIR_FASTGLTF "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/fastgltf/build/${MSVC_TOOLSET}")

message("Install prefix: ${CMAKE_INSTALL_PREFIX} ${ARGC} ${ARGV}")

file(MAKE_DIRECTORY ${SOURCE_DIR})
file(MAKE_DIRECTORY ${BUILD_DIR})
file(MAKE_DIRECTORY ${BUILD_DIR_FASTGLTF})

macro(glew_sourceforge)
    message("GLEW")
    set(FILENAME "glew-2.1.0-win32.zip")
    if (NOT EXISTS "${DOWNLOAD_DIR}/${FILENAME}")
        message("  downloading")
        file(DOWNLOAD "https://sourceforge.net/projects/glew/files/glew/2.1.0/${FILENAME}" "${DOWNLOAD_DIR}/${FILENAME}" STATUS downloaded)
    endif()
    if (EXISTS "${CMAKE_INSTALL_PREFIX}/glew")
      message("  removing ${CMAKE_INSTALL_PREFIX}/glew")
      execute_process(COMMAND ${CMAKE_COMMAND} -E remove_directory "${CMAKE_INSTALL_PREFIX}/glew")
    endif()
    message("  extracting")
    execute_process(COMMAND ${CMAKE_COMMAND} -E tar xzf "${DOWNLOAD_DIR}/${FILENAME}" WORKING_DIRECTORY "${CMAKE_INSTALL_PREFIX}")
    message("  renaming")
    file(RENAME "${CMAKE_INSTALL_PREFIX}/glew-2.1.0" "${CMAKE_INSTALL_PREFIX}/glew")
endmacro()

macro(glfw_sourceforge)
    message("GLFW")
    set(VERSION "3.4")
    set(FILENAME "glfw-${VERSION}.bin.WIN64")

    if (NOT EXISTS "${DOWNLOAD_DIR}/${FILENAME}")
        message("  downloading")
        file(DOWNLOAD "https://sourceforge.net/projects/glfw.mirror/files/${VERSION}/${FILENAME}.zip" "${DOWNLOAD_DIR}/${FILENAME}" STATUS downloaded)
    endif()
    if (EXISTS "${CMAKE_INSTALL_PREFIX}/glfw")
      message("  removing ${CMAKE_INSTALL_PREFIX}/glfw")
      execute_process(COMMAND ${CMAKE_COMMAND} -E remove_directory "${CMAKE_INSTALL_PREFIX}/glfw")
    endif()
    message("  extracting")
    execute_process(COMMAND ${CMAKE_COMMAND} -E tar xzf "${DOWNLOAD_DIR}/${FILENAME}" WORKING_DIRECTORY "${CMAKE_INSTALL_PREFIX}")
    message("  renaming")
    file(RENAME "${CMAKE_INSTALL_PREFIX}/${FILENAME}" "${CMAKE_INSTALL_PREFIX}/glfw")
endmacro()

macro(glfw_github)
    message("GLFW")
    set(VERSION "3.4")
    set(FILENAME "glfw-${VERSION}-source.zip")
    if (NOT EXISTS "${DOWNLOAD_DIR}/${FILENAME}")
        message("  downloading")
      file(DOWNLOAD "https://github.com/glfw/glfw/archive/refs/tags/${VERSION}.zip" "${DOWNLOAD_DIR}/${FILENAME}" STATUS downloaded TLS_VERIFY ON)
      list(GET downloaded 0 glfw_download_result)
      if (NOT glfw_download_result EQUAL 0)
        file(REMOVE "${DOWNLOAD_DIR}/${FILENAME}")
        message(FATAL_ERROR "GLFW download failed: ${downloaded}")
      endif()
    endif()
    message("  extracting")
    execute_process(COMMAND ${CMAKE_COMMAND} -E tar xzf "${DOWNLOAD_DIR}/${FILENAME}" WORKING_DIRECTORY "${SOURCE_DIR}" RESULT_VARIABLE glfw_extract_result)
    if (NOT "${glfw_extract_result}" STREQUAL "0")
      message(FATAL_ERROR "GLFW extraction failed: ${glfw_extract_result}")
    endif()
    # FindGLFW.cmake searches lib-vc<Visual Studio year>.
    string(REGEX MATCH "[0-9]+$" GLFW_MSVC_YEAR "${GENERATOR}")
    message("  generating")
    execute_process(COMMAND ${CMAKE_COMMAND}
      -S "${SOURCE_DIR}/glfw-${VERSION}" -B "${BUILD_DIR}/glfw-${VERSION}"
      "-G${GENERATOR}" "-A${BUILD_ARCH}"
      "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}/glfw"
      "-DCMAKE_INSTALL_LIBDIR=lib-vc${GLFW_MSVC_YEAR}"
      -DBUILD_SHARED_LIBS=OFF -DGLFW_INSTALL=ON
      -DGLFW_BUILD_EXAMPLES=OFF -DGLFW_BUILD_TESTS=OFF -DGLFW_BUILD_DOCS=OFF
      RESULT_VARIABLE glfw_configure_result)
    if (NOT "${glfw_configure_result}" STREQUAL "0")
      message(FATAL_ERROR "GLFW configuration failed: ${glfw_configure_result}")
    endif()
    message("  compiling")
    execute_process(COMMAND ${CMAKE_COMMAND} --build "${BUILD_DIR}/glfw-${VERSION}" --config Release RESULT_VARIABLE glfw_build_result)
    if (NOT "${glfw_build_result}" STREQUAL "0")
      message(FATAL_ERROR "GLFW build failed: ${glfw_build_result}")
    endif()
    message("  installing")
    execute_process(COMMAND ${CMAKE_COMMAND} --install "${BUILD_DIR}/glfw-${VERSION}" --config Release RESULT_VARIABLE glfw_install_result)
    if (NOT "${glfw_install_result}" STREQUAL "0")
      message(FATAL_ERROR "GLFW installation failed: ${glfw_install_result}")
    endif()
endmacro()

macro(devil_sourceforge)
    message("DevIL 1.8.0")
    set(FILENAME "DevIL-Windows-SDK-1.8.0.zip")
    set(DEVIL_INSTALL_DIR "${CMAKE_INSTALL_PREFIX}/devil_1_8_0")
    file(MAKE_DIRECTORY "${DOWNLOAD_DIR}")
    if (NOT EXISTS "${DOWNLOAD_DIR}/${FILENAME}")
      message("  downloading")
      file(DOWNLOAD "https://downloads.sourceforge.net/project/openil/DevIL%20Windows%20SDK/1.8.0/${FILENAME}" "${DOWNLOAD_DIR}/${FILENAME}" STATUS downloaded TLS_VERIFY ON)
      list(GET downloaded 0 devil_download_result)
      if (NOT devil_download_result EQUAL 0)
        file(REMOVE "${DOWNLOAD_DIR}/${FILENAME}")
        message(FATAL_ERROR "DevIL download failed: ${downloaded}")
      endif()
    endif()
    file(SHA256 "${DOWNLOAD_DIR}/${FILENAME}" devil_archive_hash)
    if (NOT devil_archive_hash STREQUAL "343ea17b75975eb1659a018838af8270b0896bdcfb11ec4da8915814805f0a14")
      message(FATAL_ERROR "DevIL SDK checksum mismatch. Remove ${DOWNLOAD_DIR}/${FILENAME} and rerun 3rdparty.cmd to download it again.")
    endif()
    message("  extracting")
    execute_process(COMMAND ${CMAKE_COMMAND} -E tar xzf "${DOWNLOAD_DIR}/${FILENAME}" WORKING_DIRECTORY "${SOURCE_DIR}" RESULT_VARIABLE devil_extract_result)
    if (NOT "${devil_extract_result}" STREQUAL "0")
      message(FATAL_ERROR "DevIL extraction failed: ${devil_extract_result}")
    endif()
    message("  installing to ${DEVIL_INSTALL_DIR}")
    file(COPY "${SOURCE_DIR}/DevIL Windows SDK/" DESTINATION "${DEVIL_INSTALL_DIR}")
    foreach(devil_file include/IL/il.h include/IL/ilu.h include/IL/ilut.h
        lib/x64/Release/DevIL.lib lib/x64/Release/ILU.lib lib/x64/Release/ILUT.lib
        lib/x64/Release/DevIL.dll lib/x64/Release/ILU.dll lib/x64/Release/ILUT.dll)
      if (NOT EXISTS "${DEVIL_INSTALL_DIR}/${devil_file}")
        message(FATAL_ERROR "DevIL SDK installation is missing ${DEVIL_INSTALL_DIR}/${devil_file}")
      endif()
    endforeach()
endmacro()

macro(assimp_github)
    message("ASSIMP")
    set(FILENAME "assimp-master.zip")
    if (NOT EXISTS "${DOWNLOAD_DIR}/${FILENAME}")
        message("  downloading... (~54 MB)")
        file(DOWNLOAD "https://github.com/assimp/assimp/archive/refs/heads/master.zip" "${DOWNLOAD_DIR}/${FILENAME}" STATUS downloaded)
    endif()
    if (EXISTS "${CMAKE_INSTALL_PREFIX}/assimp")
      message("  removing ${CMAKE_INSTALL_PREFIX}/assimp")
      execute_process(COMMAND ${CMAKE_COMMAND} -E remove_directory "${CMAKE_INSTALL_PREFIX}/assimp")
    endif()
    message("  extracting")
    execute_process(COMMAND ${CMAKE_COMMAND} -E tar xzf "${DOWNLOAD_DIR}/${FILENAME}" WORKING_DIRECTORY "${SOURCE_DIR}")
    if (NOT EXISTS "${BUILD_DIR}/assimp")
      message("  creating ${BUILD_DIR}/assimp")
      file(MAKE_DIRECTORY "${BUILD_DIR}/assimp")
    endif()
    message("  generating")
    execute_process(COMMAND ${CMAKE_COMMAND} "-G${GENERATOR}" "-A${BUILD_ARCH}" "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}/assimp" "${SOURCE_DIR}/assimp-master" WORKING_DIRECTORY "${BUILD_DIR}/assimp" RESULT_VARIABLE assimp_result)
    if(NOT assimp_result EQUAL 0)
      message(FATAL_ERROR "ASSIMP configuration failed: ${assimp_result}")
    endif()
    message("  compiling")
    execute_process(COMMAND ${CMAKE_COMMAND} --build "${BUILD_DIR}/assimp" --config Release --parallel 4 RESULT_VARIABLE assimp_result)
    if(NOT assimp_result EQUAL 0)
      message(FATAL_ERROR "ASSIMP build failed: ${assimp_result}")
    endif()
    message("  installing")
    execute_process(COMMAND ${CMAKE_COMMAND} --install "${BUILD_DIR}/assimp" --config Release RESULT_VARIABLE assimp_result)
    if(NOT assimp_result EQUAL 0)
      message(FATAL_ERROR "ASSIMP installation failed: ${assimp_result}")
    endif()
endmacro()

# fastgltf is synced into the 3rdparty/fastgltf folder as sub-module. Just build it inside there.
macro(fastgltf_build)
    message("fastgltf")
    message("  generating")
    execute_process(COMMAND ${CMAKE_COMMAND} "-G${GENERATOR}" "-A${BUILD_ARCH}" "-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}/fastgltf" "${CMAKE_INSTALL_PREFIX}/fastgltf" WORKING_DIRECTORY "${BUILD_DIR_FASTGLTF}" RESULT_VARIABLE fastgltf_result)
    if(NOT fastgltf_result EQUAL 0)
      message(FATAL_ERROR "fastgltf configuration failed: ${fastgltf_result}")
    endif()
    # The fastgltf build uses the same filename for debug and release. Build both, but only install the release build into the lib folder.
    message("  compiling debug")
    execute_process(COMMAND ${CMAKE_COMMAND} --build "${BUILD_DIR_FASTGLTF}" --config Debug --parallel 4 RESULT_VARIABLE fastgltf_result)
    if(NOT fastgltf_result EQUAL 0)
      message(FATAL_ERROR "fastgltf Debug build failed: ${fastgltf_result}")
    endif()
    #message("  installing debug")
    #execute_process(COMMAND devenv.exe "${BUILD_DIR_FASTGLTF}/fastgltf.${MSVC_SOLUTION_EXT}" /Build "Debug|${BUILD_ARCH}" /Project INSTALL WORKING_DIRECTORY "${BUILD_DIR_FASTGLTF}")
    message("  compiling release")
    execute_process(COMMAND ${CMAKE_COMMAND} --build "${BUILD_DIR_FASTGLTF}" --config Release --parallel 4 RESULT_VARIABLE fastgltf_result)
    if(NOT fastgltf_result EQUAL 0)
      message(FATAL_ERROR "fastgltf Release build failed: ${fastgltf_result}")
    endif()
    message("  installing release")
    execute_process(COMMAND ${CMAKE_COMMAND} --install "${BUILD_DIR_FASTGLTF}" --config Release RESULT_VARIABLE fastgltf_result)
    if(NOT fastgltf_result EQUAL 0)
      message(FATAL_ERROR "fastgltf installation failed: ${fastgltf_result}")
    endif()
endmacro()

function(download_checked_archive url filename sha256)
    file(MAKE_DIRECTORY "${DOWNLOAD_DIR}")
    set(archive "${DOWNLOAD_DIR}/${filename}")
    if (NOT EXISTS "${archive}")
      message("  downloading ${filename}")
      file(DOWNLOAD "${url}" "${archive}" STATUS downloaded TLS_VERIFY ON)
      list(GET downloaded 0 download_result)
      if (NOT download_result EQUAL 0)
        file(REMOVE "${archive}")
        message(FATAL_ERROR "Download failed for ${filename}: ${downloaded}")
      endif()
    endif()
    file(SHA256 "${archive}" archive_hash)
    if (NOT archive_hash STREQUAL sha256)
      message(FATAL_ERROR "Checksum mismatch. Remove ${archive} and rerun 3rdparty.cmd.")
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -E tar xzf "${archive}"
      WORKING_DIRECTORY "${SOURCE_DIR}" RESULT_VARIABLE extract_result)
    if (NOT "${extract_result}" STREQUAL "0")
      message(FATAL_ERROR "Extraction failed for ${filename}: ${extract_result}")
    endif()
endfunction()

macro(optix_toolkit_build)
    include("${CMAKE_CURRENT_LIST_DIR}/apps/rtigo9_omm/cmake/SelectToolkitCUDA.cmake")
    select_omm_toolkit_cuda(OTK_CUDA_CONFIGURE_ARGS OTK_CUDA_CACHE_KEY)
    # Latest public release at integration time. Pin both sources and checksums.
    set(OTK_VERSION "1.3.0")
    set(OTK_REVISION "3b9d3c6d08c884372ffc85270c987d1f5273a985")
    # OTK's FetchOptiX.cmake defaults to OptiX 7.6.0.
    set(OTK_OPTIX_REVISION "56ec8542c8c828ebc3c6b64edfc9fd232943870a")
    set(OTK_SOURCE_DIR "${SOURCE_DIR}/optix-toolkit-${OTK_REVISION}")
    set(OTK_OPTIX_SOURCE_DIR "${SOURCE_DIR}/optix-dev-${OTK_OPTIX_REVISION}")
    set(OTK_BUILD_DIR "${BUILD_DIR}/optix-toolkit-${OTK_VERSION}-${OTK_CUDA_CACHE_KEY}")
    set(OTK_INSTALL_DIR "${CMAKE_INSTALL_PREFIX}/optix-toolkit")
    message("OptiX Toolkit ${OTK_VERSION}")
    if (CMAKE_VERSION VERSION_LESS "3.27")
      message(FATAL_ERROR "OptiX Toolkit ${OTK_VERSION} requires CMake 3.27 or newer.")
    endif()
    download_checked_archive(
      "https://github.com/NVIDIA/optix-toolkit/archive/${OTK_REVISION}.zip"
      "optix-toolkit-${OTK_REVISION}.zip"
      "e530202005df612d1532e06527c77096eae58e6e8083adb6a0db0db9cb2f6ed9")
    download_checked_archive(
      "https://github.com/NVIDIA/optix-dev/archive/${OTK_OPTIX_REVISION}.zip"
      "optix-dev-${OTK_OPTIX_REVISION}.zip"
      "bc77d2fe8e946a93eba721913f66b72c3ac5c2d2422266ca34170eb704016c2e")
    message("  generating")
    execute_process(COMMAND "${CMAKE_COMMAND}"
      -S "${OTK_SOURCE_DIR}" -B "${OTK_BUILD_DIR}"
      "-G${GENERATOR}" "-A${BUILD_ARCH}"
      ${OTK_CUDA_CONFIGURE_ARGS}
      "-DCMAKE_INSTALL_PREFIX=${OTK_INSTALL_DIR}"
      "-DCMAKE_PROJECT_OptiXToolkit_INCLUDE=${CMAKE_CURRENT_SOURCE_DIR}/apps/rtigo9_omm/cmake/OptixToolkitCudaCompatibility.cmake"
      "-DOptiX_INSTALL_DIR=${OTK_OPTIX_SOURCE_DIR}"
      "-DFETCHCONTENT_SOURCE_DIR_OPTIX=${OTK_OPTIX_SOURCE_DIR}"
      "-DOTK_LIBRARIES=OmmBaking;ShaderUtil"
      -DOTK_USE_VCPKG=OFF -DOTK_FETCH_CONTENT=OFF
      -DOTK_BUILD_TESTS=OFF -DOTK_BUILD_EXAMPLES=OFF -DOTK_BUILD_DOCS=OFF
      -DOTK_BUILD_PYOPTIX=OFF -DBUILD_TESTING=OFF
      -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_INCLUDEDIR=include
      # CUDA 13's CCCL headers require MSVC's conforming preprocessor.
      -DCMAKE_CXX_FLAGS=/Zc:preprocessor
      "-DCMAKE_CUDA_FLAGS=--allow-unsupported-compiler -Xcompiler=/Zc:preprocessor"
      RESULT_VARIABLE otk_configure_result)
    if (NOT "${otk_configure_result}" STREQUAL "0")
      message(FATAL_ERROR "OptiX Toolkit configuration failed: ${otk_configure_result}")
    endif()
    foreach(otk_config Release Debug)
      if(otk_config STREQUAL "Debug")
        set(otk_config_install_dir "${OTK_INSTALL_DIR}/debug")
      else()
        set(otk_config_install_dir "${OTK_INSTALL_DIR}")
      endif()
      message("  compiling ${otk_config}")
      execute_process(COMMAND "${CMAKE_COMMAND}" --build "${OTK_BUILD_DIR}" --config ${otk_config}
        RESULT_VARIABLE otk_build_result)
      if (NOT "${otk_build_result}" STREQUAL "0")
        message(FATAL_ERROR "OptiX Toolkit ${otk_config} build failed: ${otk_build_result}")
      endif()
      message("  installing to ${otk_config_install_dir}")
      execute_process(COMMAND "${CMAKE_COMMAND}" --install "${OTK_BUILD_DIR}"
        --config ${otk_config} --prefix "${otk_config_install_dir}"
        RESULT_VARIABLE otk_install_result)
      if (NOT "${otk_install_result}" STREQUAL "0")
        message(FATAL_ERROR "OptiX Toolkit ${otk_config} installation failed: ${otk_install_result}")
      endif()
      # OTK 1.3.0's ShaderUtil header file set omits the implementation headers
      # included by its public self-intersection avoidance interface.
      file(INSTALL DIRECTORY "${OTK_SOURCE_DIR}/ShaderUtil/include/OptiXToolkit/ShaderUtil/SelfIntersectionAvoidance"
        DESTINATION "${otk_config_install_dir}/include/OptiXToolkit/ShaderUtil")
      foreach(otk_file include/OptiXToolkit/CuOmmBaking/CuOmmBaking.h lib/OptiXToolkit/CuOmmBaking.lib)
        if (NOT EXISTS "${otk_config_install_dir}/${otk_file}")
          message(FATAL_ERROR "OptiX Toolkit installation is missing ${otk_config_install_dir}/${otk_file}")
        endif()
      endforeach()
    endforeach()
endmacro()

glew_sourceforge()
glfw_github()
devil_sourceforge()
assimp_github()
fastgltf_build()
optix_toolkit_build()

# If the 3rdparty tools should be updated with additional libraries, commenting out these two lines avoids expensive recompilation of existing tools again.
# message("deleting temp folder")
# execute_process(COMMAND ${CMAKE_COMMAND} -E remove_directory "${CMAKE_CURRENT_SOURCE_DIR}/temp")

