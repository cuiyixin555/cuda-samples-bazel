/* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include "dmabufInterop.h"

#if defined(__linux__)
#include <cuda.h>
#include <cuda_runtime.h>

#include <spawn.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int kElements = 4096;
constexpr int kPatternBase = 0x1000;
constexpr unsigned kThreads = 256;

struct ExportedBuffer {
    void *base = nullptr;
    void *aligned = nullptr;
    int fd = -1;
    size_t size = 0;
};

std::string driverError(CUresult status)
{
    const char *name = nullptr;
    const char *description = nullptr;
    cuGetErrorName(status, &name);
    cuGetErrorString(status, &description);
    return std::string(name ? name : "CUDA error") + ": " +
           (description ? description : "no description");
}

bool check(CUresult status, const char *operation)
{
    if (status == CUDA_SUCCESS) return true;
    std::fprintf(stderr, "%s: %s\n", operation, driverError(status).c_str());
    return false;
}

__global__ void writePattern(int *data, int base, int count)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) data[index] = base + index;
}

size_t alignUp(size_t value, size_t alignment)
{
    return ((value + alignment - 1) / alignment) * alignment;
}

bool exportHostBuffer(size_t byteCount, ExportedBuffer *buffer)
{
    const long pageSize = sysconf(_SC_PAGESIZE);
    if (pageSize <= 0) {
        std::fprintf(stderr, "cannot query the system page size\n");
        return false;
    }
    buffer->size = alignUp(byteCount, static_cast<size_t>(pageSize));
    if (!check(cuMemAllocHost(&buffer->base, buffer->size + static_cast<size_t>(pageSize)),
               "allocate page-locked host memory")) return false;
    const uintptr_t base = reinterpret_cast<uintptr_t>(buffer->base);
    buffer->aligned = reinterpret_cast<void *>(alignUp(base, static_cast<size_t>(pageSize)));
    if (!check(cuMemGetHandleForAddressRange(&buffer->fd,
                                            reinterpret_cast<CUdeviceptr>(buffer->aligned),
                                            buffer->size,
                                            CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                            0),
               "export host allocation as dma-buf")) return false;
    return true;
}

bool importBuffer(int fd, size_t size, CUexternalMemory *memory, CUdeviceptr *pointer)
{
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC memoryDesc{};
    memoryDesc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD;
    memoryDesc.handle.fd = fd;
    memoryDesc.size = size;
    if (!check(cuImportExternalMemory(memory, &memoryDesc), "import dma-buf")) return false;

    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bufferDesc{};
    bufferDesc.size = size;
    if (!check(cuExternalMemoryGetMappedBuffer(pointer, *memory, &bufferDesc), "map imported dma-buf")) {
        cuDestroyExternalMemory(*memory);
        *memory = nullptr;
        return false;
    }
    return true;
}

bool verify(int *devicePointer)
{
    std::vector<int> values(kElements);
    const cudaError_t status = cudaMemcpy(values.data(),
                                          devicePointer,
                                          values.size() * sizeof(int),
                                          cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) {
        std::fprintf(stderr, "read imported buffer: %s\n", cudaGetErrorString(status));
        return false;
    }
    for (int i = 0; i < kElements; ++i) {
        if (values[i] != kPatternBase + i) {
            std::fprintf(stderr, "data mismatch at %d: %d != %d\n", i, values[i], kPatternBase + i);
            return false;
        }
    }
    return true;
}

bool writeAndSync(int *devicePointer)
{
    const unsigned blocks = (kElements + kThreads - 1) / kThreads;
    writePattern<<<blocks, kThreads>>>(devicePointer, kPatternBase, kElements);
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        std::fprintf(stderr, "write kernel: %s\n", cudaGetErrorString(status));
        return false;
    }
    return true;
}

bool sendFd(int socket, int fd)
{
    char payload = 'F';
    iovec iov{&payload, sizeof(payload)};
    char control[CMSG_SPACE(sizeof(int))]{};
    msghdr message{};
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    cmsghdr *header = CMSG_FIRSTHDR(&message);
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_RIGHTS;
    header->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(header), &fd, sizeof(fd));
    return sendmsg(socket, &message, 0) == 1;
}

int recvFd(int socket)
{
    char payload = 0;
    iovec iov{&payload, sizeof(payload)};
    char control[CMSG_SPACE(sizeof(int))]{};
    msghdr message{};
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    if (recvmsg(socket, &message, 0) != 1 || (message.msg_flags & (MSG_CTRUNC | MSG_TRUNC))) return -1;
    cmsghdr *header = CMSG_FIRSTHDR(&message);
    if (!header || header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS ||
        header->cmsg_len != CMSG_LEN(sizeof(int))) return -1;
    int fd = -1;
    std::memcpy(&fd, CMSG_DATA(header), sizeof(fd));
    return fd;
}

bool transferByte(int socket, char *byte, bool writeByte)
{
    while (true) {
        const ssize_t transferred = writeByte ? write(socket, byte, 1) : read(socket, byte, 1);
        if (transferred == 1) return true;
        if (transferred < 0 && errno == EINTR) continue;
        return false;
    }
}

int runSameProcess(int device)
{
    if (cudaSetDevice(device) != cudaSuccess) return 1;
    ExportedBuffer producer{};
    CUexternalMemory external = nullptr;
    CUdeviceptr imported = 0;
    bool success = false;
    do {
        if (!exportHostBuffer(kElements * sizeof(int), &producer)) break;
        std::printf("  exported page-aligned %zu-byte pinned allocation\n", producer.size);
        if (!writeAndSync(static_cast<int *>(producer.aligned))) break;
        if (!importBuffer(producer.fd, producer.size, &external, &imported)) break;
        success = verify(reinterpret_cast<int *>(imported));
        std::printf("  same-process imported view: %s\n", success ? "PASS" : "FAIL");
    } while (false);
    if (external) cuDestroyExternalMemory(external);
    if (producer.fd >= 0) close(producer.fd);
    if (producer.base) cuMemFreeHost(producer.base);
    return success ? 0 : 1;
}

int childProducer(int socket, int device)
{
    char go = 0;
    if (!transferByte(socket, &go, false) || go != 'G') {
        close(socket);
        return 0;
    }
    if (!check(cuInit(0), "initialize producer driver") || cudaSetDevice(device) != cudaSuccess) return 1;

    ExportedBuffer producer{};
    bool success = false;
    if (exportHostBuffer(kElements * sizeof(int), &producer) &&
        writeAndSync(static_cast<int *>(producer.aligned)) &&
        sendFd(socket, producer.fd)) {
        std::printf("  child producer wrote and exported the buffer\n");
        char ack = 0;
        success = transferByte(socket, &ack, false) && ack == 'A';
    }
    if (producer.fd >= 0) close(producer.fd);
    if (producer.base) cuMemFreeHost(producer.base);
    close(socket);
    return success ? 0 : 1;
}

int spawnProducer(const char *executable, int sockets[2], pid_t *child)
{
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) {
        std::perror("socketpair");
        return -1;
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addclose(&actions, sockets[0]);
    char socketArg[24];
    std::snprintf(socketArg, sizeof(socketArg), "%d", sockets[1]);
    char *args[] = {const_cast<char *>(executable), const_cast<char *>("--child"), socketArg, nullptr};
    const int status = posix_spawnp(child, executable, &actions, nullptr, args, ::environ);
    posix_spawn_file_actions_destroy(&actions);
    if (status != 0) {
        errno = status;
        std::perror("posix_spawn");
        close(sockets[0]);
        close(sockets[1]);
        return -1;
    }
    close(sockets[1]);
    sockets[1] = -1;
    return 0;
}

int runCrossProcess(int socket)
{
    char go = 'G';
    if (!transferByte(socket, &go, true)) return 1;
    const int fd = recvFd(socket);
    if (fd < 0) {
        std::fprintf(stderr, "could not receive dma-buf descriptor\n");
        return 1;
    }

    const size_t pageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t size = alignUp(kElements * sizeof(int), pageSize);
    CUexternalMemory external = nullptr;
    CUdeviceptr imported = 0;
    const bool importedOk = importBuffer(fd, size, &external, &imported);
    const bool verified = importedOk && verify(reinterpret_cast<int *>(imported));
    std::printf("  parent imported view: %s\n", verified ? "PASS" : "FAIL");
    if (external) cuDestroyExternalMemory(external);
    close(fd);
    char ack = verified ? 'A' : 'E';
    transferByte(socket, &ack, true);
    return verified ? 0 : 1;
}

bool waitForChild(pid_t child)
{
    int status = 0;
    if (waitpid(child, &status, 0) < 0) {
        std::perror("waitpid");
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}
}  // namespace

int runDmaBufInteropSample(int argc, char **argv)
{
    if (argc == 3 && std::strcmp(argv[1], "--child") == 0) {
        return childProducer(std::atoi(argv[2]), 0);
    }

    int sockets[2] = {-1, -1};
    pid_t child = -1;
    if (spawnProducer(argv[0], sockets, &child) != 0) return 1;
    if (!check(cuInit(0), "initialize CUDA Driver API")) {
        close(sockets[0]);
        waitForChild(child);
        return 1;
    }
    int deviceCount = 0;
    if (!check(cuDeviceGetCount(&deviceCount), "query CUDA devices")) {
        close(sockets[0]);
        waitForChild(child);
        return 1;
    }
    if (deviceCount == 0) {
        std::fprintf(stderr, "SKIP: no CUDA device is present\n");
        close(sockets[0]);
        waitForChild(child);
        return 77;
    }

    int producerSupported = 0;
    int consumerSupported = 0;
    CUdevice device = 0;
    if (!check(cuDeviceGet(&device, 0), "get CUDA device") ||
        !check(cuDeviceGetAttribute(&producerSupported,
                                    CU_DEVICE_ATTRIBUTE_HOST_ALLOC_DMA_BUF_SUPPORTED,
                                    device),
               "query dma-buf export support") ||
        !check(cuDeviceGetAttribute(&consumerSupported,
                                   CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED,
                                   device),
               "query dma-buf import support")) {
        close(sockets[0]);
        waitForChild(child);
        return 1;
    }
    if (!producerSupported || !consumerSupported) {
        std::fprintf(stderr, "SKIP: device 0 lacks CUDA dma-buf export or import support\n");
        close(sockets[0]);
        waitForChild(child);
        return 77;
    }

    cudaDeviceProp properties{};
    cudaGetDeviceProperties(&properties, 0);
    std::printf("Device 0: %s (compute %d.%d)\n", properties.name, properties.major, properties.minor);
    std::printf("Same-process export/import\n");
    int result = runSameProcess(0);
    if (result == 0) {
        std::printf("Cross-process export/import\n");
        result = runCrossProcess(sockets[0]);
    }
    close(sockets[0]);
    if (!waitForChild(child)) result = 1;
    if (result == 0) std::printf("PASS: dma-buf same-process and IPC paths\n");
    return result;
}

#else
int runDmaBufInteropSample(int, char **)
{
    std::fprintf(stderr, "SKIP: Linux dma-buf is unavailable on this platform\n");
    return 77;
}
#endif
