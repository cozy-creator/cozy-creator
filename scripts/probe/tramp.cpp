// The shim as it is in the tree, in a library that lies beside cuDNN like the kernel library.
#include "../crates/strassen-kernels/csrc/shims/cudnn_dlopen_trampoline.cpp"
extern "C" __attribute__((visibility("default"))) size_t open_cudnn() { return cudnnGetVersion(); }
