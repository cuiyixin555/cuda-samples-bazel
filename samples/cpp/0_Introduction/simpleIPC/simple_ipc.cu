/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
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
#include "simple_ipc.h"
#include <cuda_runtime.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <spawn.h>
#include <unistd.h>
#include <signal.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

extern char** environ;
namespace {
constexpr int kMaxDevices = 8;
constexpr int kBytes = (1 << 20) + 3;
struct Packet {
  int count = 0;
  int id = 0;
  int devices[kMaxDevices]{};
  cudaIpcMemHandle_t memory[kMaxDevices]{};
  cudaIpcEventHandle_t events[kMaxDevices]{};
};
bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}
bool transfer(int fd, void* buffer, std::size_t bytes, bool sending) {
  char* ptr = static_cast<char*>(buffer);
  while (bytes) {
    const ssize_t n = sending ? send(fd, ptr, bytes, MSG_NOSIGNAL) : recv(fd, ptr, bytes, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      std::cerr << (sending ? "send" : "recv") << " failed: "
                << (n == 0 ? "peer closed connection" : std::strerror(errno)) << '\n';
      return false;
    }
    ptr += n;
    bytes -= static_cast<std::size_t>(n);
  }
  return true;
}
__global__ void fill(char* ptr, char value) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kBytes) ptr[i] = value;
}

int child(int fd) {
  Packet packet;
  if (!transfer(fd, &packet, sizeof(packet), false) ||
      packet.count < 1 || packet.count > kMaxDevices || packet.id < 0 || packet.id >= packet.count ||
      !check(cudaSetDevice(packet.devices[packet.id]), "cudaSetDevice(child)")) return EXIT_FAILURE;
  std::vector<void*> pointers(packet.count, nullptr);
  std::vector<cudaEvent_t> events(packet.count, nullptr);
  cudaStream_t stream = nullptr;
  bool ok = check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  for (int i = 0; ok && i < packet.count; ++i) {
    ok = check(cudaIpcOpenMemHandle(&pointers[i], packet.memory[i], cudaIpcMemLazyEnablePeerAccess),
               "cudaIpcOpenMemHandle") &&
         check(cudaIpcOpenEventHandle(&events[i], packet.events[i]), "cudaIpcOpenEventHandle");
  }
  for (int stage = 0; ok && stage < packet.count; ++stage) {
    int command = -1;
    ok = transfer(fd, &command, sizeof(command), false) && command == stage;
    if (!ok) { std::cerr << "Invalid or missing IPC stage\n"; break; }
    const int buffer = (stage + packet.id) % packet.count;
    ok = check(cudaStreamWaitEvent(stream, events[buffer], 0), "cudaStreamWaitEvent");
    if (ok) {
      fill<<<(kBytes + 255) / 256, 256, 0, stream>>>(static_cast<char*>(pointers[buffer]),
                                                       static_cast<char>(packet.id));
      ok = check(cudaGetLastError(), "fill") &&
           check(cudaEventRecord(events[buffer], stream), "cudaEventRecord");
    }
    int response = ok ? 0 : 1;
    if (!transfer(fd, &response, sizeof(response), true)) ok = false;
  }
  if (ok) {
    int command = -1;
    ok = transfer(fd, &command, sizeof(command), false) && command == packet.count;
    if (!ok) std::cerr << "Invalid or missing IPC verification command\n";
  }
  if (ok) {
    std::vector<char> output(kBytes);
    ok = check(cudaStreamWaitEvent(stream, events[packet.id], 0), "cudaStreamWaitEvent(final)") &&
         check(cudaMemcpyAsync(output.data(), pointers[packet.id], kBytes, cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync") &&
         check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    const char expected = static_cast<char>((packet.id + 1) % packet.count);
    for (int i = 0; ok && i < kBytes; ++i) {
      if (output[i] != expected) {
        std::cerr << "Process " << packet.id << " mismatch at " << i << '\n';
        ok = false;
      }
    }
  }
  if (stream) ok = check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(cleanup)") && ok;
  for (int i = 0; i < packet.count; ++i) {
    if (events[i]) ok = check(cudaEventDestroy(events[i]), "cudaEventDestroy(child)") && ok;
    if (pointers[i]) ok = check(cudaIpcCloseMemHandle(pointers[i]), "cudaIpcCloseMemHandle") && ok;
  }
  if (stream) ok = check(cudaStreamDestroy(stream), "cudaStreamDestroy") && ok;
  int response = ok ? 0 : 1;
  if (!transfer(fd, &response, sizeof(response), true)) ok = false;
  close(fd);
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

struct ParentResources {
  Packet packet;
  void* pointers[kMaxDevices]{};
  cudaEvent_t events[kMaxDevices]{};
  int sockets[kMaxDevices];
  pid_t pids[kMaxDevices]{};
  ParentResources() { for (int& socket : sockets) socket = -1; }
  ~ParentResources() { release(); }
  bool release() {
    bool ok = true;
    for (int i = 0; i < packet.count; ++i) {
      if (sockets[i] >= 0) { close(sockets[i]); sockets[i] = -1; }
    }
    for (int i = 0; i < packet.count; ++i) {
      if (pids[i] > 0) {
        int status = 0;
        pid_t result;
        do { result = waitpid(pids[i], &status, 0); } while (result < 0 && errno == EINTR);
        if (result < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
          std::cerr << "IPC child " << i << " failed\n"; ok = false;
        }
        pids[i] = 0;
      }
    }
    for (int i = 0; i < packet.count; ++i) {
      if (!check(cudaSetDevice(packet.devices[i]), "cudaSetDevice(cleanup)")) { ok = false; continue; }
      if (events[i]) { ok = check(cudaEventDestroy(events[i]), "cudaEventDestroy(parent)") && ok; events[i] = nullptr; }
      if (pointers[i]) { ok = check(cudaFree(pointers[i]), "cudaFree(parent)") && ok; pointers[i] = nullptr; }
    }
    return ok;
  }
};

int parent() {
  int count = 0;
  if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount")) return EXIT_FAILURE;
  ParentResources r;
  for (int i = 0; i < count && r.packet.count < kMaxDevices; ++i) {
    cudaDeviceProp prop{};
    int mode = 0;
    if (!check(cudaGetDeviceProperties(&prop, i), "cudaGetDeviceProperties") ||
        !check(cudaDeviceGetAttribute(&mode, cudaDevAttrComputeMode, i), "cudaDeviceGetAttribute"))
      return EXIT_FAILURE;
    if (!prop.unifiedAddressing || mode != cudaComputeModeDefault) continue;
    bool compatible = true;
    for (int j = 0; j < r.packet.count; ++j) {
      int ab = 0, ba = 0;
      if (!check(cudaDeviceCanAccessPeer(&ab, i, r.packet.devices[j]), "cudaDeviceCanAccessPeer") ||
          !check(cudaDeviceCanAccessPeer(&ba, r.packet.devices[j], i), "cudaDeviceCanAccessPeer"))
        return EXIT_FAILURE;
      if (!ab || !ba) { compatible = false; break; }
    }
    if (compatible) r.packet.devices[r.packet.count++] = i;
  }
  if (!r.packet.count) { std::cout << "SKIP: no compatible CUDA IPC devices\n"; return 77; }
  for (int i = 0; i < r.packet.count; ++i) {
    if (!check(cudaSetDevice(r.packet.devices[i]), "cudaSetDevice(parent)") ||
        !check(cudaMalloc(&r.pointers[i], kBytes), "cudaMalloc")) return EXIT_FAILURE;
    const cudaError_t ipc_status = cudaIpcGetMemHandle(&r.packet.memory[i], r.pointers[i]);
    if (ipc_status == cudaErrorNotSupported) {
      std::cout << "SKIP: CUDA IPC memory handles are unsupported\n"; return 77;
    }
    if (!check(ipc_status, "cudaIpcGetMemHandle") ||
        !check(cudaEventCreateWithFlags(&r.events[i], cudaEventDisableTiming | cudaEventInterprocess),
               "cudaEventCreateWithFlags") ||
        !check(cudaIpcGetEventHandle(&r.packet.events[i], r.events[i]), "cudaIpcGetEventHandle") ||
        !check(cudaEventRecord(r.events[i]), "cudaEventRecord(parent)")) return EXIT_FAILURE;
  }
  for (int i = 0; i < r.packet.count; ++i) {
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) != 0) {
      std::cerr << "socketpair failed: " << std::strerror(errno) << '\n'; return EXIT_FAILURE;
    }
    posix_spawn_file_actions_t actions;
    int status = posix_spawn_file_actions_init(&actions);
    if (status == 0) {
      status = posix_spawn_file_actions_adddup2(&actions, pair[1], 3);
      if (status == 0 && pair[1] != 3) status = posix_spawn_file_actions_addclose(&actions, pair[1]);
      if (status == 0) {
        char arg0[] = "simple_ipc_demo", arg1[] = "--ipc-child";
        char* argv[] = {arg0, arg1, nullptr};
        status = posix_spawn(&r.pids[i], "/proc/self/exe", &actions, nullptr, argv, environ);
      }
      const int destroy_status = posix_spawn_file_actions_destroy(&actions);
      if (status == 0 && destroy_status != 0) status = destroy_status;
    }
    close(pair[1]);
    if (status != 0) {
      close(pair[0]);
      std::cerr << "posix_spawn failed: " << std::strerror(status) << '\n'; return EXIT_FAILURE;
    }
    r.sockets[i] = pair[0];
    r.packet.id = i;
    if (!transfer(r.sockets[i], &r.packet, sizeof(r.packet), true)) return EXIT_FAILURE;
  }
  for (int stage = 0; stage < r.packet.count; ++stage) {
    for (int i = 0; i < r.packet.count; ++i)
      if (!transfer(r.sockets[i], &stage, sizeof(stage), true)) return EXIT_FAILURE;
    for (int i = 0; i < r.packet.count; ++i) {
      int response = -1;
      if (!transfer(r.sockets[i], &response, sizeof(response), false) || response != 0) {
        std::cerr << "IPC stage failed\n"; return EXIT_FAILURE;
      }
    }
  }
  int verify = r.packet.count;
  for (int i = 0; i < r.packet.count; ++i)
    if (!transfer(r.sockets[i], &verify, sizeof(verify), true)) return EXIT_FAILURE;
  for (int i = 0; i < r.packet.count; ++i) {
    int response = -1;
    if (!transfer(r.sockets[i], &response, sizeof(response), false) || response != 0) {
      std::cerr << "IPC verification failed\n"; return EXIT_FAILURE;
    }
  }
  const int processes = r.packet.count;
  const bool ok = r.release();
  if (ok) std::cout << "Verified IPC memory and event exchange across " << processes << " process(es)\n";
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
}  // namespace
namespace simple_ipc {
int run_demo(bool child_process) { return child_process ? child(3) : parent(); }
}
