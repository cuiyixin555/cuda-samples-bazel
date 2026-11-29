# NV12toBGRandResize

Convert packed NV12 luma/chroma data to planar BGR while resizing with nearest-neighbor sampling. A synthetic even-sized NV12 frame is checked byte-for-byte against a host conversion reference.

The upstream sample demonstrates batch conversion/resizing for inference pipelines; this headless version uses one compact frame and a nearest-neighbor resize.

Build and run with `bazel run //samples/cpp/5_Domain_Specific/NV12toBGRandResize:nv12_to_bgr_and_resize_demo_executable`.
