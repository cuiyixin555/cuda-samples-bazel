// MIT License
//
// Copyright (c) 2025 CUI Xin (崔 欣)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#ifndef SAMPLES_CPP_0_INTRODUCTION_SIMPLECUDA2GL_GLX_WINDOW_H_
#define SAMPLES_CPP_0_INTRODUCTION_SIMPLECUDA2GL_GLX_WINDOW_H_
#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <GL/glx.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <cuda_gl_interop.h>
#include <iostream>

namespace glx_window {
inline bool cuda_check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}
class Window {
 public:
  ~Window() {
    if (display && context) {
      glXMakeCurrent(display, None, nullptr);
      glXDestroyContext(display, context);
    }
    if (display && window) XDestroyWindow(display, window);
    if (display && colormap) XFreeColormap(display, colormap);
    if (display) XCloseDisplay(display);
  }
  bool open(const char* title, int width, int height) {
    display = XOpenDisplay(nullptr);
    if (!display) { std::cerr << "No X display available\n"; return false; }
    int attributes[] = {GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8,
                        GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, None};
    XVisualInfo* visual = glXChooseVisual(display, DefaultScreen(display), attributes);
    if (!visual) { std::cerr << "No suitable GLX visual\n"; return false; }
    colormap = XCreateColormap(display, RootWindow(display, visual->screen), visual->visual, AllocNone);
    XSetWindowAttributes settings{};
    settings.colormap = colormap;
    settings.event_mask = ExposureMask | KeyPressMask | StructureNotifyMask;
    window = XCreateWindow(display, RootWindow(display, visual->screen), 0, 0, width, height,
                           0, visual->depth, InputOutput, visual->visual,
                           CWColormap | CWEventMask, &settings);
    context = glXCreateContext(display, visual, nullptr, True);
    XFree(visual);
    if (!window || !context || !glXMakeCurrent(display, window, context)) {
      std::cerr << "Cannot create GLX window/context\n"; return false;
    }
    XStoreName(display, window, title);
    close_atom = XInternAtom(display, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(display, window, &close_atom, 1);
    XMapWindow(display, window);
    XFlush(display);
    this->width = width;
    this->height = height;
    return true;
  }
  bool events(char& key) {
    key = 0;
    while (XPending(display)) {
      XEvent event;
      XNextEvent(display, &event);
      if (event.type == ClientMessage && static_cast<Atom>(event.xclient.data.l[0]) == close_atom) return false;
      if (event.type == DestroyNotify) { window = 0; return false; }
      if (event.type == ConfigureNotify) { width = event.xconfigure.width; height = event.xconfigure.height; }
      if (event.type == KeyPress) {
        char text[8]{};
        KeySym symbol;
        const int length = XLookupString(&event.xkey, text, sizeof(text), &symbol, nullptr);
        if (symbol == XK_Escape) return false;
        if (length > 0) key = text[0];
      }
    }
    return true;
  }
  void draw(GLuint pbo, int image_width, int image_height) {
    glViewport(0, 0, width, height);
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glRasterPos2f(-1.0f, -1.0f);
    glPixelZoom(static_cast<float>(width) / image_width, static_cast<float>(height) / image_height);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glDrawPixels(image_width, image_height, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glXSwapBuffers(display, window);
  }
  int width = 0, height = 0;
 private:
  Display* display = nullptr;
  ::Window window = 0;
  GLXContext context = nullptr;
  Colormap colormap = 0;
  Atom close_atom = 0;
};
inline int select_cuda_device() {
  unsigned int count = 0;
  int device = 0;
  const cudaError_t status = cudaGLGetDevices(&count, &device, 1, cudaGLDeviceListAll);
  if (status == cudaErrorNoDevice || status == cudaErrorNotSupported || (status == cudaSuccess && count == 0)) {
    std::cerr << "SKIP: no CUDA device interoperates with the current GL context\n";
    return 77;
  }
  if (!cuda_check(status, "cudaGLGetDevices") || !cuda_check(cudaSetDevice(device), "cudaSetDevice")) return 1;
  return 0;
}
inline bool gl_check(const char* operation) {
  const GLenum error = glGetError();
  if (error == GL_NO_ERROR) return true;
  std::cerr << operation << " failed with OpenGL error " << error << '\n';
  return false;
}
class Pbo {
 public:
  ~Pbo() { release(); }
  bool create(std::size_t bytes) {
    glGenBuffers(1, &id);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, id);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, bytes, nullptr, GL_STREAM_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    return gl_check("OpenGL PBO creation") &&
           cuda_check(cudaGraphicsGLRegisterBuffer(&resource, id, cudaGraphicsRegisterFlagsWriteDiscard),
                      "cudaGraphicsGLRegisterBuffer");
  }
  bool map(void** pointer, std::size_t* bytes) {
    if (!cuda_check(cudaGraphicsMapResources(1, &resource), "cudaGraphicsMapResources")) return false;
    mapped = true;
    return cuda_check(cudaGraphicsResourceGetMappedPointer(pointer, bytes, resource),
                      "cudaGraphicsResourceGetMappedPointer");
  }
  bool unmap() {
    if (!mapped) return true;
    if (!cuda_check(cudaGraphicsUnmapResources(1, &resource), "cudaGraphicsUnmapResources")) return false;
    mapped = false;
    return true;
  }
  bool release() {
    bool ok = unmap();
    if (resource) {
      ok = cuda_check(cudaGraphicsUnregisterResource(resource), "cudaGraphicsUnregisterResource") && ok;
      resource = nullptr;
    }
    if (id) { glDeleteBuffers(1, &id); id = 0; ok = gl_check("glDeleteBuffers") && ok; }
    return ok;
  }
  GLuint id = 0;
 private:
  cudaGraphicsResource* resource = nullptr;
  bool mapped = false;
};
}  // namespace glx_window
#endif  // SAMPLES_CPP_0_INTRODUCTION_SIMPLECUDA2GL_GLX_WINDOW_H_
