# EGLStream_CUDA_CrossGPU

This target currently checks EGL initialization, CUDA device count, and
`-crossdev`'s two-device prerequisite. It does not yet implement EGLStream
frame exchange or cross-device transfer. It returns exit 77 when EGLStream
support or the required devices are unavailable, and explicitly reports the
missing transfer implementation when platform prerequisites are met. It does
not substitute host-memory transfer.
