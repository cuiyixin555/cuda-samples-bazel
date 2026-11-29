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
 * PURPOSE ARE DISCLAIMED.
 */
#include "streamOrderedAllocationIPC.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#if defined(__linux__)
#include <cerrno>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace streamOrderedAllocationIPC {
namespace {
constexpr int kElementCount = 1 << 16;
struct IpcPacket {
  cudaMemPoolPtrExportData allocation;
  int device;
};

__global__ void write_values(int* values, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) values[index] = index * 3 + 7;
}

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

#if defined(__linux__)
bool send_packet(int socket_fd, const IpcPacket& packet, int handle_fd) {
  iovec payload{const_cast<IpcPacket*>(&packet), sizeof(packet)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
  msghdr message{};
  message.msg_iov = &payload;
  message.msg_iovlen = 1;
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  cmsghdr* header = CMSG_FIRSTHDR(&message);
  header->cmsg_level = SOL_SOCKET;
  header->cmsg_type = SCM_RIGHTS;
  header->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(header), &handle_fd, sizeof(handle_fd));
  const ssize_t sent = sendmsg(socket_fd, &message, MSG_NOSIGNAL);
  if (sent != static_cast<ssize_t>(sizeof(packet))) {
    std::cerr << "sendmsg(memory-pool handle) failed\n";
    return false;
  }
  return true;
}

bool receive_packet(int socket_fd, IpcPacket& packet, int& handle_fd) {
  iovec payload{&packet, sizeof(packet)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
  msghdr message{};
  message.msg_iov = &payload;
  message.msg_iovlen = 1;
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  const ssize_t received = recvmsg(socket_fd, &message, 0);
  if (received != static_cast<ssize_t>(sizeof(packet)) ||
      (message.msg_flags & (MSG_CTRUNC | MSG_TRUNC)) != 0) {
    std::cerr << "recvmsg(memory-pool handle) failed or received a truncated packet\n";
    return false;
  }
  for (cmsghdr* header = CMSG_FIRSTHDR(&message); header; header = CMSG_NXTHDR(&message, header)) {
    if (header->cmsg_level == SOL_SOCKET && header->cmsg_type == SCM_RIGHTS &&
        header->cmsg_len == CMSG_LEN(sizeof(int))) {
      std::memcpy(&handle_fd, CMSG_DATA(header), sizeof(handle_fd));
      return true;
    }
  }
  std::cerr << "No shareable memory-pool handle received\n";
  return false;
}

bool send_status(int socket_fd, int status) {
  const ssize_t sent = send(socket_fd, &status, sizeof(status), MSG_NOSIGNAL);
  return sent == static_cast<ssize_t>(sizeof(status));
}
#endif
}  // namespace

int run_child(int socket_fd) {
#if !defined(__linux__)
  (void)socket_fd;
  return EXIT_FAILURE;
#else
  IpcPacket packet{};
  int handle_fd = -1;
  bool ok = receive_packet(socket_fd, packet, handle_fd);
  cudaMemPool_t imported_pool = nullptr;
  cudaStream_t stream = nullptr;
  int* imported_pointer = nullptr;
  if (ok) ok = check(cudaSetDevice(packet.device), "cudaSetDevice(child)");
  if (ok) {
    ok = check(cudaMemPoolImportFromShareableHandle(
                   &imported_pool, reinterpret_cast<void*>(static_cast<intptr_t>(handle_fd)),
                   cudaMemHandleTypePosixFileDescriptor, 0),
               "cudaMemPoolImportFromShareableHandle");
  }
  if (handle_fd >= 0) close(handle_fd);
  if (ok) ok = check(cudaMemPoolImportPointer(
                         reinterpret_cast<void**>(&imported_pointer), imported_pool,
                         &packet.allocation),
                     "cudaMemPoolImportPointer");
  if (ok) ok = check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                     "cudaStreamCreate(child)");
  if (ok) {
    write_values<<<(kElementCount + 255) / 256, 256, 0, stream>>>(imported_pointer, kElementCount);
    ok = check(cudaGetLastError(), "write_values") &&
         check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(child)");
  }
  if (stream) ok = check(cudaStreamDestroy(stream), "cudaStreamDestroy(child)") && ok;
  if (imported_pool) ok = check(cudaMemPoolDestroy(imported_pool), "cudaMemPoolDestroy(child)") && ok;
  const int result = ok ? 0 : 1;
  if (!send_status(socket_fd, result)) ok = false;
  close(socket_fd);
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
#endif
}

int run_demo() {
#if !defined(__linux__)
  std::puts("SKIP: POSIX memory-pool IPC requires Linux (exit 77)");
  return 77;
#else
  int devices = 0, supported = 0, handles = 0;
  if (!check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount")) return EXIT_FAILURE;
  if (devices < 1) {
    std::puts("SKIP: no CUDA device for memory-pool IPC (exit 77)");
    return 77;
  }
  if (!check(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, 0),
             "cudaDevAttrMemoryPoolsSupported") ||
      !check(cudaDeviceGetAttribute(&handles, cudaDevAttrMemoryPoolSupportedHandleTypes, 0),
             "cudaDevAttrMemoryPoolSupportedHandleTypes")) return EXIT_FAILURE;
  if (!supported || !(handles & cudaMemHandleTypePosixFileDescriptor)) {
    std::puts("SKIP: POSIX file-descriptor memory-pool IPC is unavailable (exit 77)");
    return 77;
  }

  cudaMemPoolProps properties{};
  properties.allocType = cudaMemAllocationTypePinned;
  properties.handleTypes = cudaMemHandleTypePosixFileDescriptor;
  properties.location.type = cudaMemLocationTypeDevice;
  properties.location.id = 0;
  cudaMemPool_t pool = nullptr;
  cudaStream_t stream = nullptr;
  int* allocation = nullptr;
  int exported_fd = -1;
  int sockets[2] = {-1, -1};
  pid_t child_pid = 0;
  bool ok = check(cudaSetDevice(0), "cudaSetDevice(parent)") &&
            check(cudaMemPoolCreate(&pool, &properties), "cudaMemPoolCreate") &&
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate(parent)") &&
            check(cudaMallocFromPoolAsync(&allocation, kElementCount * sizeof(int), pool, stream),
                  "cudaMallocFromPoolAsync") &&
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(allocation)");
  if (ok) {
    cudaMemPoolPtrExportData export_data{};
    ok = check(cudaMemPoolExportPointer(&export_data, allocation), "cudaMemPoolExportPointer");
    IpcPacket packet{export_data, 0};
    if (ok) {
      void* exported_handle = nullptr;
      const cudaError_t export_status = cudaMemPoolExportToShareableHandle(
          &exported_handle, pool, cudaMemHandleTypePosixFileDescriptor, 0);
      if (export_status == cudaErrorNotSupported) {
        std::puts("SKIP: driver does not export POSIX memory-pool handles (exit 77)");
        ok = false;
      } else {
        ok = check(export_status, "cudaMemPoolExportToShareableHandle");
        if (ok) exported_fd = static_cast<int>(reinterpret_cast<intptr_t>(exported_handle));
      }
    }
    if (ok && socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sockets) != 0) {
      std::perror("socketpair");
      ok = false;
    }
    if (ok) {
      posix_spawn_file_actions_t actions;
      int spawn_status = posix_spawn_file_actions_init(&actions);
      const bool actions_initialized = spawn_status == 0;
      const int child_socket = (sockets[0] > sockets[1] ? sockets[0] : sockets[1]) + 1;
      if (spawn_status == 0)
        spawn_status = posix_spawn_file_actions_adddup2(&actions, sockets[1], child_socket);
      if (spawn_status == 0)
        spawn_status = posix_spawn_file_actions_addclose(&actions, sockets[0]);
      if (spawn_status == 0)
        spawn_status = posix_spawn_file_actions_addclose(&actions, sockets[1]);
      if (spawn_status == 0) {
        char arg0[] = "streamOrderedAllocationIPC_demo";
        char arg1[] = "--ipc-child";
        char arg2[16];
        std::snprintf(arg2, sizeof(arg2), "%d", child_socket);
        char* argv[] = {arg0, arg1, arg2, nullptr};
        spawn_status = posix_spawn(&child_pid, "/proc/self/exe", &actions, nullptr, argv, environ);
      }
      if (actions_initialized) {
        const int destroy_status = posix_spawn_file_actions_destroy(&actions);
        if (spawn_status == 0 && destroy_status != 0) spawn_status = destroy_status;
      }
      if (spawn_status != 0) {
        std::cerr << "posix_spawn failed: " << std::strerror(spawn_status) << '\n';
        ok = false;
      }
    }
    if (sockets[1] >= 0) { close(sockets[1]); sockets[1] = -1; }
    if (ok) ok = send_packet(sockets[0], packet, exported_fd);
    if (exported_fd >= 0) { close(exported_fd); exported_fd = -1; }
    if (ok) {
      int child_status = 1;
      const ssize_t received = recv(sockets[0], &child_status, sizeof(child_status), 0);
      if (received != static_cast<ssize_t>(sizeof(child_status)) || child_status != 0) {
        std::cerr << "IPC child failed to write shared pool allocation\n";
        ok = false;
      }
    }
  }
  if (sockets[0] >= 0) { close(sockets[0]); sockets[0] = -1; }
  if (child_pid > 0) {
    int status = 0;
    pid_t waited;
    do { waited = waitpid(child_pid, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      std::cerr << "IPC child process exited unsuccessfully\n";
      ok = false;
    }
  }
  std::vector<int> result(kElementCount);
  if (ok) {
    ok = check(cudaMemcpyAsync(result.data(), allocation, result.size() * sizeof(int),
                               cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync(result)") &&
         check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(result)");
  }
  for (int i = 0; ok && i < kElementCount; ++i) {
    if (result[i] != i * 3 + 7) {
      std::cerr << "IPC allocation mismatch at " << i << ": " << result[i] << '\n';
      ok = false;
    }
  }
  if (allocation) {
    ok = check(cudaFreeAsync(allocation, stream), "cudaFreeAsync") && ok;
    ok = check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(free)") && ok;
  }
  if (stream) ok = check(cudaStreamDestroy(stream), "cudaStreamDestroy(parent)") && ok;
  if (pool) ok = check(cudaMemPoolDestroy(pool), "cudaMemPoolDestroy(parent)") && ok;
  if (ok) std::puts("streamOrderedAllocationIPC PASSED (parent/child shareable pool and allocation)");
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
#endif
}
}
