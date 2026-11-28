# vectorAdd_nvrtc

NVRTC compiles the kernel from the `.cu` source at runtime to a CUBIN targeting
device 0. The CUDA Driver API loads it, launches vector addition and verifies
all 50,000 results. NVRTC diagnostics are shown on compilation failure.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`), its `lib64/stubs`
driver link library and NVRTC, and a compatible GPU and NVIDIA driver. The
runtime linker must find the real `libcuda.so.1` and toolkit `libnvrtc`; never
put the toolkit stubs directory on `LD_LIBRARY_PATH`.

```bash
bazel build //samples/cpp/0_Introduction/vectorAdd_nvrtc:vector_add_nvrtc_demo_executable
demo=./bazel-bin/samples/cpp/0_Introduction/vectorAdd_nvrtc/vector_add_nvrtc_demo
source=samples/cpp/0_Introduction/vectorAdd_nvrtc/vector_add_nvrtc.cu
"$demo" "$source"
sh samples/cpp/0_Introduction/vectorAdd_nvrtc/vector_add_nvrtc_test.sh "$demo" "$source"
```
