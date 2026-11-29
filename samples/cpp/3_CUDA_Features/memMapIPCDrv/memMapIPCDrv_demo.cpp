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
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "memMapIPCDrv.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <fcntl.h>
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
constexpr size_t kBytes = 4U << 20;
constexpr unsigned char kPattern = 0x5a;

bool check(CUresult status, const char *operation)
{
    if (status == CUDA_SUCCESS) return true;
    const char *name = nullptr;
    const char *description = nullptr;
    cuGetErrorName(status, &name);
    cuGetErrorString(status, &description);
    std::fprintf(stderr,
                 "%s: %s (%s)\n",
                 operation,
                 name ? name : "CUDA error",
                 description ? description : "no description");
    return false;
}

bool writeByte(int socket, char value)
{
    while (true) {
        const ssize_t sent = write(socket, &value, 1);
        if (sent == 1) return true;
        if (sent < 0 && errno == EINTR) continue;
        return false;
    }
}

bool readByte(int socket, char *value)
{
    while (true) {
        const ssize_t received = read(socket, value, 1);
        if (received == 1) return true;
        if (received < 0 && errno == EINTR) continue;
        return false;
    }
}

bool sendDescriptor(int socket, int fd)
{
    char payload = 'M';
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

int receiveDescriptor(int socket)
{
    char payload = 0;
    iovec iov{&payload, sizeof(payload)};
    char control[CMSG_SPACE(sizeof(int))]{};
    msghdr message{};
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    const ssize_t received = recvmsg(socket, &message, 0);
    if (received != 1 || (message.msg_flags & (MSG_CTRUNC | MSG_TRUNC))) return -1;
    cmsghdr *header = CMSG_FIRSTHDR(&message);
    if (!header || header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS ||
        header->cmsg_len != CMSG_LEN(sizeof(int))) return -1;
    int fd = -1;
    std::memcpy(&fd, CMSG_DATA(header), sizeof(fd));
    return fd;
}

bool setupPrimaryContext(int deviceId, CUdevice *device, CUcontext *context)
{
    if (!check(cuDeviceGet(device, deviceId), "get CUDA device") ||
        !check(cuDevicePrimaryCtxRetain(context, *device), "retain primary context") ||
        !check(cuCtxSetCurrent(*context), "set current primary context")) return false;
    return cudaSetDevice(deviceId) == cudaSuccess;
}

int childMain(int socket, int deviceId, size_t bytes, size_t granularity)
{
    CUdevice device = 0;
    CUcontext context = nullptr;
    CUmemGenericAllocationHandle allocation = 0;
    CUdeviceptr address = 0;
    int importedFd = -1;
    int result = 1;

    if (!check(cuInit(0), "initialize child driver") ||
        !setupPrimaryContext(deviceId, &device, &context)) goto done;
    importedFd = receiveDescriptor(socket);
    if (importedFd < 0) {
        std::fprintf(stderr, "child did not receive an allocation descriptor\n");
        goto done;
    }
    if (!check(cuMemImportFromShareableHandle(&allocation,
                                             reinterpret_cast<void *>(static_cast<uintptr_t>(importedFd)),
                                             CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),
               "import shared allocation")) goto done;
    close(importedFd);
    importedFd = -1;
    if (!check(cuMemAddressReserve(&address, bytes, granularity, 0, 0), "reserve child address") ||
        !check(cuMemMap(address, bytes, 0, allocation, 0), "map shared allocation")) goto done;
    if (!check(cuMemRelease(allocation), "release imported allocation")) goto done;
    allocation = 0;
    {
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = deviceId;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (!check(cuMemSetAccess(address, bytes, &access, 1), "set child access")) goto done;
    }
    if (launchMemMapIpcFill(reinterpret_cast<unsigned char *>(address), bytes, kPattern) != cudaSuccess) {
        std::fprintf(stderr, "child fill kernel failed\n");
        goto done;
    }
    result = 0;

done:
    if (result == 0) writeByte(socket, 'D');
    else writeByte(socket, 'E');
    if (address) {
        cuMemUnmap(address, bytes);
        cuMemAddressFree(address, bytes);
    }
    if (allocation) cuMemRelease(allocation);
    if (importedFd >= 0) close(importedFd);
    if (context) cuDevicePrimaryCtxRelease(device);
    close(socket);
    return result;
}
}  // namespace

int runMemMapIpcSample(int argc, char **argv)
{
    if (argc == 5 && std::strcmp(argv[1], "--child") == 0) {
        const int socket = std::atoi(argv[2]);
        const int device = std::atoi(argv[3]);
        const size_t bytes = static_cast<size_t>(std::strtoull(argv[4], nullptr, 10));
        cuInit(0);
        CUdevice cuDevice = 0;
        if (!check(cuDeviceGet(&cuDevice, device), "get child device")) return 1;
        CUmemAllocationProp properties{};
        properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        properties.location.id = device;
        properties.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        size_t granularity = 0;
        if (!check(cuMemGetAllocationGranularity(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                   "query child granularity")) return 1;
        return childMain(socket, device, bytes, granularity);
    }

    if (!check(cuInit(0), "initialize CUDA Driver API")) return 1;
    int deviceCount = 0;
    if (!check(cuDeviceGetCount(&deviceCount), "query CUDA devices")) return 1;
    if (deviceCount == 0) {
        std::fprintf(stderr, "SKIP: no CUDA device is present\n");
        return 77;
    }

    constexpr int deviceId = 0;
    CUdevice device = 0;
    CUcontext context = nullptr;
    if (!check(cuDeviceGet(&device, deviceId), "get CUDA device")) return 1;
    int vmmSupported = 0;
    int fdSupported = 0;
    if (!check(cuDeviceGetAttribute(&vmmSupported,
                                   CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
                                   device),
               "query VMM support") ||
        !check(cuDeviceGetAttribute(&fdSupported,
                                   CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
                                   device),
               "query POSIX handle support")) return 1;
    if (!vmmSupported || !fdSupported) {
        std::fprintf(stderr, "SKIP: device %d lacks VMM or POSIX shareable-handle support\n", deviceId);
        return 77;
    }
    if (!setupPrimaryContext(deviceId, &device, &context)) return 1;

    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    properties.location.id = deviceId;
    properties.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t granularity = 0;
    CUmemGenericAllocationHandle allocation = 0;
    CUdeviceptr address = 0;
    size_t bytes = 0;
    int exportFd = -1;
    int sockets[2] = {-1, -1};
    pid_t child = -1;
    int result = 1;
    if (!check(cuMemGetAllocationGranularity(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
               "query allocation granularity")) goto cleanup;
    bytes = ((kBytes + granularity - 1) / granularity) * granularity;
    if (!check(cuMemCreate(&allocation, bytes, &properties, 0), "create shareable allocation") ||
        !check(cuMemAddressReserve(&address, bytes, granularity, 0, 0), "reserve parent address") ||
        !check(cuMemMap(address, bytes, 0, allocation, 0), "map parent allocation")) goto cleanup;
    {
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = deviceId;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (!check(cuMemSetAccess(address, bytes, &access, 1), "set parent access")) goto cleanup;
    }
    if (!check(cuMemExportToShareableHandle(&exportFd,
                                            allocation,
                                            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                            0),
               "export allocation")) goto cleanup;
    fcntl(exportFd, F_SETFD, FD_CLOEXEC);

    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) {
        std::perror("socketpair");
        goto cleanup;
    }
    {
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addclose(&actions, sockets[0]);
        char socketText[24];
        char deviceText[24];
        char bytesText[32];
        std::snprintf(socketText, sizeof(socketText), "%d", sockets[1]);
        std::snprintf(deviceText, sizeof(deviceText), "%d", deviceId);
        std::snprintf(bytesText, sizeof(bytesText), "%zu", bytes);
        char *childArgs[] = {
            argv[0], const_cast<char *>("--child"), socketText, deviceText, bytesText, nullptr};
        const int spawnStatus = posix_spawnp(&child, argv[0], &actions, nullptr, childArgs, ::environ);
        posix_spawn_file_actions_destroy(&actions);
        if (spawnStatus != 0) {
            errno = spawnStatus;
            std::perror("posix_spawn");
            goto cleanup;
        }
    }
    close(sockets[1]);
    sockets[1] = -1;
    if (!sendDescriptor(sockets[0], exportFd)) {
        std::perror("send allocation descriptor");
        goto cleanup;
    }
    {
        char childStatus = 0;
        if (!readByte(sockets[0], &childStatus) || childStatus != 'D') {
            std::fprintf(stderr, "child process failed to update shared memory\n");
            goto cleanup;
        }
    }
    {
        std::vector<unsigned char> host(bytes);
        if (!check(cuMemcpyDtoH(host.data(), address, bytes), "read shared allocation")) goto cleanup;
        for (size_t i = 0; i < host.size(); ++i) {
            if (host[i] != kPattern) {
                std::fprintf(stderr, "shared-memory mismatch at %zu: %u\n", i, host[i]);
                goto cleanup;
            }
        }
    }
    result = 0;
    std::printf("PASS: child process mapped and filled %zu shared device bytes\n", bytes);

cleanup:
    if (sockets[0] >= 0) close(sockets[0]);
    if (sockets[1] >= 0) close(sockets[1]);
    if (exportFd >= 0) close(exportFd);
    if (child > 0) {
        int status = 0;
        if (waitpid(child, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) result = 1;
    }
    if (address) {
        cuMemUnmap(address, bytes);
        cuMemAddressFree(address, bytes);
    }
    if (allocation) cuMemRelease(allocation);
    if (context) cuDevicePrimaryCtxRelease(device);
    return result;
}

int main(int argc, char **argv)
{
    return runMemMapIpcSample(argc, argv);
}
