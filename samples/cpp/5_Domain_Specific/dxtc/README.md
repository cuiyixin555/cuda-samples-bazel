# dxtc

Encode each 4×4 synthetic RGB block into an eight-byte DXT1 color block. This compact min/max endpoint encoder illustrates block-parallel compression; exact encoded bytes are compared with a CPU reference.

It is a teaching implementation, not the upstream sample’s high-quality exhaustive-permutation compressor. Dimensions must be multiples of four.

Build and run with `bazel run //samples/cpp/5_Domain_Specific/dxtc:dxtc_demo_executable`.
