# simpleD3D11

Direct3D 11 external-memory and keyed-mutex interoperability requires Windows and D3D11; this headless build does not provide that platform integration. This target is an explicit unsupported interop placeholder, not a graphics test; it always prints SKIP and exits 77, even if graphics libraries are installed. No CUDA/graphics sharing is exercised.

Build with `bazel build //samples/cpp/5_Domain_Specific/simpleD3D11:simpleD3D11_demo_executable`; run with `bazel run //samples/cpp/5_Domain_Specific/simpleD3D11:simpleD3D11_demo_executable`.
