# imageDenoising

Headless CUDA implementation of adaptive KNN-style image denoising. It generates
a deterministic noisy grayscale image, applies a 7x7 neighborhood filter on the
GPU, and validates kernel execution. Interactive BMP/OpenGL modes from the
original are not substituted for the CUDA filtering path.

Returns exit 77 if no CUDA device is available.
