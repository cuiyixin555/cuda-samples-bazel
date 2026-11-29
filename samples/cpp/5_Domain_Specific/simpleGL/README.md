# simpleGL

CUDA/OpenGL vertex-buffer interoperability requires an OpenGL context and freeglut; this headless build does not provide window integration. This target is an explicit unsupported interop placeholder, not a graphics test; it always prints SKIP and exits 77, even if graphics libraries are installed. No CUDA/graphics sharing is exercised.

Build with `bazel build //samples/cpp/5_Domain_Specific/simpleGL:simpleGL_demo_executable`; run with `bazel run //samples/cpp/5_Domain_Specific/simpleGL:simpleGL_demo_executable`.
