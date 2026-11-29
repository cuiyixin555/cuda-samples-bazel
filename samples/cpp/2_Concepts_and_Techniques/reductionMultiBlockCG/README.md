# reductionMultiBlockCG

Demonstrates one-pass reduction using a cooperative kernel grid.

```bash
bazel build //samples/cpp/2_Concepts_and_Techniques/reductionMultiBlockCG:reduction_multi_block_cg_demo_executable
./bazel-bin/samples/cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG_demo
```

Cooperative launches require a supported GPU and the cooperative-launch
device capability. Unsupported capability exits 77.
