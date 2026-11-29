# convolutionFFT2D

Perform a two-dimensional circular convolution using CUFFT complex transforms and pointwise spectral multiplication. The 16×16 GPU result is checked against direct spatial convolution. CUFFT is linked by the Bazel target.

Circular boundaries are intentional for this compact FFT demonstration; no image files are required.

Build and run with `bazel run //samples/cpp/5_Domain_Specific/convolutionFFT2D:convolution_fft_2d_demo_executable`.
