# Quadtree Construction through CUDA Dynamic Parallelism

The root node partitions deterministic 2-D points into four quadrant ranges, writes the reordered points into a ping-pong buffer, and launches child blocks to process each quadrant. Each node stops at a configured depth or when its point count is small. This compact implementation keeps the per-node partition serial to emphasize device-side recursive tree construction rather than a high-throughput spatial index.

After all nested launches finish, the host checks node ranges, leaf bounds, and that every original point occurs exactly once. A CUDA device with compute capability 3.5 or later is required; Bazel enables relocatable device code and links `cudadevrt`.

Build with `bazel build //samples/cpp/3_CUDA_Features/cdpQuadtree:cdpQuadtree_demo_executable`; run `bazel-bin/samples/cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree_demo`.
