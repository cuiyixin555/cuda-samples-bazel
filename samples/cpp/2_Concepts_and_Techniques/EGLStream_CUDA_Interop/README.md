# EGLStream_CUDA_Interop

Creates an EGLStream, connects CUDA as both producer and consumer, transfers a
pitched RGBA frame through the stream, and verifies the returned bytes. It
returns exit 77 when the active EGL implementation lacks `EGL_KHR_stream` or
no CUDA device or CUDA EGLStream endpoint support is present. No host-memory
substitute is used.
