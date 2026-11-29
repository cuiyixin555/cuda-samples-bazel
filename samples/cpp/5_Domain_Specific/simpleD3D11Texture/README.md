# simpleD3D11Texture

Direct3D 11 2D, 3D, and cube texture interoperability requires Windows and D3D11; this headless build does not provide that platform integration. This target is an explicit unsupported interop placeholder, not a graphics test; it always prints SKIP and exits 77, even if graphics libraries are installed. No CUDA/graphics sharing is exercised.

Build with `bazel build //samples/cpp/5_Domain_Specific/simpleD3D11Texture:simpleD3D11Texture_demo_executable`; run with `bazel run //samples/cpp/5_Domain_Specific/simpleD3D11Texture:simpleD3D11Texture_demo_executable`.
