# threadMigration

Demonstrates independent host threads attaching to CUDA device contexts and
launching the same kernel. Pass 1 through 15 threads per device.

Returns exit 77 if no CUDA device is available.
