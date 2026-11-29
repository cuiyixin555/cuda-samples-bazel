# Device-side `new` and `delete`

The CUDA kernels allocate a polymorphic vector on the device heap, populate it
from one thread per block, consume its entries concurrently, and delete it from
device code. Two additional tests use placement `new` to construct vectors in
shared memory, including one with a user-defined element type. Host checks
confirm each expected value and empty result.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/newdelete:newdelete_demo_executable`.
