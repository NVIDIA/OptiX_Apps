/* 
 * Copyright (c) 2013-2025, NVIDIA CORPORATION. All rights reserved.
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


#include "cuda/config.h"

#include "Options.h"
#include "Application.h"
#include "Utils.h"

#include <IL/il.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>


static Application* g_app = nullptr;
static constexpr char WINDOW_TITLE[] = "GLTF_renderer - (C) 2026 NVIDIA";

static std::string getWindowTitle(const std::filesystem::path& assetPath, double fps = -1.0)
{
  std::ostringstream title;
  title << WINDOW_TITLE;
  const std::string filename = assetPath.filename().u8string();
  if (!filename.empty())
  {
    title << " | " << filename;
  }
  if (0.0 <= fps)
  {
    title << " | " << std::fixed << std::setprecision(1) << fps << " FPS";
  }
  return title.str();
}

static void error_callback(int error, const char* description)
{
  std::cerr << "ERROR: "<< error << ": " << description << '\n';
}


// Drag-and-Drop callback.
static void callbackDropFunction(GLFWwindow* /* window */, int countPaths, const char* paths[])
{
  // Route the dropped files to the application and let that handle the contents.
  if (g_app)
  {
    g_app->drop(countPaths, paths);
  }
}


int runApp(Options const& options)
{
  int widthClient  = std::max(1, options.getWidthClient());
  int heightClient = std::max(1, options.getHeightClient());

  //glfwWindowHint(GLFW_DECORATED, windowBorder);

  if (options.getSmokeTest())
  {
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  }

  const std::string initialTitle = getWindowTitle(options.getFilename());
  GLFWwindow* window = glfwCreateWindow(widthClient, heightClient, initialTitle.c_str(), NULL, NULL);
  if (!window)
  {
    error_callback(APP_ERROR_CREATE_WINDOW, "glfwCreateWindow() failed.");
    return APP_ERROR_CREATE_WINDOW;
  }

  glfwSetDropCallback(window, callbackDropFunction); // Implement drag-and-drop callback.

  glfwMakeContextCurrent(window);

  if (options.getNoVsync())
  {
    glfwSwapInterval(0);
  }

  if (glewInit() != GL_NO_ERROR)
  {
    error_callback(APP_ERROR_GLEW_INIT, "GLEW failed to initialize.");
    return APP_ERROR_GLEW_INIT;
  }
    
  ilInit(); // Initialize DevIL once.

  g_app = new Application(window, options);
  utils::Timer timeRender;

  if (options.getSmokeTest())
  {
    glfwGetFramebufferSize(window, &widthClient, &heightClient);
    g_app->reshape(widthClient, heightClient);
    if (!g_app->render())
    {
      throw std::runtime_error("Smoke test did not render an image.");
    }
    g_app->update();
    glActiveTexture(GL_TEXTURE0);
    GLint hdrTexture = 0;
    GLint widthHDR = 0;
    GLint heightHDR = 0;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &hdrTexture);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &widthHDR);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &heightHDR);
    if (hdrTexture == 0 || widthHDR <= 0 || heightHDR <= 0 || widthClient <= 0 || heightClient <= 0)
    {
      throw std::runtime_error("Smoke test cannot read the HDR texture or framebuffer.");
    }

    // Print a hash of the HDR image used for PNG/HDR exports so identical smoke
    // test runs with and without --triangle-edges can be compared. Compute it
    // before toggling the viewport overlay in the checks below.
    const size_t countHDR = static_cast<size_t>(widthHDR) * heightHDR * 4;
    std::vector<float> hdrBefore(countHDR);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_FLOAT, hdrBefore.data());
    for (float value : hdrBefore)
    {
      if (!std::isfinite(value) || value < 0.0f)
      {
        throw std::runtime_error("Smoke test produced invalid HDR radiance.");
      }
    }
    const unsigned char* hdrBytes = reinterpret_cast<const unsigned char*>(hdrBefore.data());
    std::uint64_t hdrHash = 14695981039346656037ull;
    for (size_t i = 0; i < countHDR * sizeof(float); ++i)
    {
      hdrHash ^= hdrBytes[i];
      hdrHash *= 1099511628211ull;
    }
    std::cout << "GLTF_SMOKE_HDR_HASH " << std::hex << hdrHash << std::dec << '\n';
    double mean[3] = {};
    for (size_t i = 0; i < countHDR; i += 4)
    {
      for (size_t c = 0; c < 3; ++c)
      {
        mean[c] += hdrBefore[i + c];
      }
    }
    const double pixels = double(widthHDR) * heightHDR;
    std::cout << "GLTF_SMOKE_HDR_MEAN " << mean[0] / pixels << ' ' << mean[1] / pixels << ' ' << mean[2] / pixels << '\n';

    if (options.getTriangleEdges())
    {
      // Capture the same HDR texture used by PNG/HDR saving before exercising
      // the display-only overlay. No second beauty sample is rendered.
      std::vector<float> hdrAfter(countHDR);

      const size_t countPixels = static_cast<size_t>(widthClient) * heightClient;
      std::vector<unsigned char> shaded(countPixels * 4);
      std::vector<unsigned char> overlay(countPixels * 4);
      glReadBuffer(GL_BACK);
      g_app->setTriangleEdgesEnabled(false);
      g_app->display();
      glReadPixels(0, 0, widthClient, heightClient, GL_RGBA, GL_UNSIGNED_BYTE, shaded.data());
      g_app->setTriangleEdgesEnabled(true);
      g_app->display();
      glReadPixels(0, 0, widthClient, heightClient, GL_RGBA, GL_UNSIGNED_BYTE, overlay.data());

      glActiveTexture(GL_TEXTURE0);
      glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(hdrTexture));
      glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_FLOAT, hdrAfter.data());
      if (std::memcmp(hdrBefore.data(), hdrAfter.data(), countHDR * sizeof(float)) != 0)
      {
        throw std::runtime_error("Triangle edge display changed the HDR image used by exports.");
      }

      size_t changedPixels = 0;
      for (size_t i = 0; i < countPixels; ++i)
      {
        if (std::memcmp(shaded.data() + i * 4, overlay.data() + i * 4, 4) != 0)
        {
          ++changedPixels;
        }
      }
      // Point-only assets legitimately have no triangle edge pixels.
      std::cout << "GLTF_TRIANGLE_EDGES_CHANGED_PIXELS " << changedPixels << '\n';
    }
    else
    {
      g_app->display();
    }
    g_app->guiNewFrame();
    g_app->guiWindow();
    g_app->guiRender();
    const GLenum displayError = glGetError();
    if (displayError != GL_NO_ERROR)
    {
      throw std::runtime_error("Smoke test OpenGL display error: " + std::to_string(displayError));
    }
    delete g_app;
    g_app = nullptr;
    ilShutDown();
    glfwDestroyWindow(window);
    return APP_EXIT_SUCCESS;
  }

  //
  // Main loop
  //
  double fpsIntervalStart = glfwGetTime();
  unsigned int fpsFrameCount = 0;
  while (!glfwWindowShouldClose(window))
  {
    glfwPollEvents(); // Render continuously.

    glfwGetFramebufferSize(window, &widthClient, &heightClient);
    g_app->reshape(widthClient, heightClient);
    
    const auto benchmarkMode = g_app->getBenchmarkMode();
    if (benchmarkMode == Application::BenchmarkMode::FPS)
    {
      timeRender.start();
    }

    if (g_app->render()) // OptiX rendering. Returns true when there is a new image which is not the case while picking.
    {
      g_app->update();
    }
    g_app->guiNewFrame();
    //g_app->guiReferenceManual(); // The ImGui "Programming Manual" as example code.
    g_app->guiWindow();
    g_app->guiEventHandler(); // SPACE to toggle the GUI windows and all mouse tracking via GuiState.
    g_app->display();         // OpenGL display always required to lay the background for the GUI.
    g_app->guiRender();       // Render all ImGUI elements at last.

    glfwSwapBuffers(window);

    if (benchmarkMode == Application::BenchmarkMode::FPS)
    {
      // Wait for the OpenGL SwapBuffers() to have finished. 
      // Use --novsync; if the driver still limits FPS to the monitor refresh rate,
      // disable VSYNC for this application inside the NVIDIA Control Panel.
      // Never benchmark graphics performance with VSYNC enabled!
      glFinish();

      const auto milliseconds = timeRender.getElapsedMilliseconds();

      g_app->setBenchmarkValue(1000.0f / milliseconds); // Convert ms/frame to frames/second.
    }

    ++fpsFrameCount;
    const double now = glfwGetTime();
    const double elapsed = now - fpsIntervalStart;
    if (elapsed >= 1.0)
    {
      const std::string title = getWindowTitle(g_app->getAssetPath(), fpsFrameCount / elapsed);
      glfwSetWindowTitle(window, title.c_str());
      fpsFrameCount = 0;
      fpsIntervalStart = now;
    }

    // Instead of glfwPollEvents() this would only render when an event is happening.
    // This requires glfwPostEmptyEvent() when ending an action to prevent GUI lagging one frame behind.
    //glfwWaitEvents();
  }

  delete g_app;

  ilShutDown();

  return APP_EXIT_SUCCESS;
}


int main(int argc, char *argv[])
{
  glfwSetErrorCallback(error_callback);

  if (!glfwInit())
  {
    error_callback(APP_ERROR_GLFW_INIT, "GLFW failed to initialize.");
    return APP_ERROR_GLFW_INIT;
  }

  int result = APP_ERROR_UNKNOWN;

  Options options;
  
  if (options.parseCommandLine(argc, argv))
  {
    try
    {
      result = runApp(options);
    }
    catch(std::exception& e)
    {
      std::cerr << "ERROR: Caught exception in main(): " << e.what() << "\n";
    }
  }

  glfwTerminate();

  if (options.getSmokeTest() && result == APP_EXIT_SUCCESS)
  {
    std::cout << "GLTF_SMOKE_TEST_OK" << std::endl;
  }

  return result;
}
