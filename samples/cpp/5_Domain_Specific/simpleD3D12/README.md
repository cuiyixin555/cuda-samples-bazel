# simpleD3D12

Direct3D 12 external-memory and fence interoperability requires Windows and D3D12; this headless build does not provide that platform integration. This target is an explicit unsupported interop placeholder, not a graphics test; it always prints SKIP and exits 77, even if graphics libraries are installed. No CUDA/graphics sharing is exercised.

Build with `bazel build //samples/cpp/5_Domain_Specific/simpleD3D12:simpleD3D12_demo_executable`; run with `bazel run //samples/cpp/5_Domain_Specific/simpleD3D12:simpleD3D12_demo_executable`.
