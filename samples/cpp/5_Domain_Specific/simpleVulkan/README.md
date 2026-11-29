# simpleVulkan

Vulkan/CUDA external vertex-buffer and semaphore interoperability requires Vulkan window integration (including GLFW), which this headless build does not provide. This target is an explicit unsupported interop placeholder, not a graphics test; it always prints SKIP and exits 77, even if graphics libraries are installed. No CUDA/graphics sharing is exercised.

Build with `bazel build //samples/cpp/5_Domain_Specific/simpleVulkan:simpleVulkan_demo_executable`; run with `bazel run //samples/cpp/5_Domain_Specific/simpleVulkan:simpleVulkan_demo_executable`.
