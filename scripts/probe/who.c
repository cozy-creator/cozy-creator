/* A process like an executor: loads the shim, has cuDNN open its own parts through its own functions, then asks for every part by every
   name cuDNN's code has, and for NVRTC. Prints NVIDIA's libraries that are open; with "strict", any from outside argv[2] is an error. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
int main(int c, char **v) {
    void *s = dlopen(v[1], RTLD_NOW | RTLD_LOCAL);
    if (!s) return printf("  FAILS %s\n", dlerror()), 1;
    printf("  cuDNN %zu\n", ((size_t(*)(void))dlsym(s, "open_cudnn"))());
    void *d = dlopen("libcudnn.so.9", RTLD_NOW | RTLD_NOLOAD), *p = 0;
    const char *f[] = {"cudnnCreateTensorDescriptor", "cudnnCreateConvolutionDescriptor", "cudnnCreateActivationDescriptor", "cudnnCreatePoolingDescriptor", "cudnnCreateOpTensorDescriptor"};
    for (int i = 0; i < 5; i++) { int (*g)(void **) = d ? dlsym(d, f[i]) : 0; if (g) g(&p); else printf("  no %s\n", f[i]); }
    if (c > 3 && strstr(v[3], "names")) {
        const char *part[] = {"libcudnn_graph.so", "libcudnn_ops.so", "libcudnn_cnn.so", "libcudnn_heuristic.so", "libcudnn_engines_precompiled.so", "libcudnn_engines_runtime_compiled.so", "libcudnn_engines_tensor_ir.so"}; /* not _ext and _adv: no function the kernels call is in them */
        const char *ver[] = {".9.29.0", ".9.29", ".9"}; char n[256];
        for (int i = 0; i < 7; i++) for (int k = 0; k < 3; k++) { snprintf(n, sizeof n, "%s%s", part[i], ver[k]); if (dlopen(n, RTLD_LAZY | RTLD_LOCAL)) break; }
        for (const char **q = (const char *[]){"libnvrtc.so.13", "libnvrtc-builtins.so.13.2", "libcublas.so.13", "libcublasLt.so.13", "libcudart.so.13", 0}; *q; q++) if (!dlopen(*q, RTLD_LAZY | RTLD_LOCAL)) printf("  FAILS %s\n", dlerror());
    }
    char l[4096], last[4096] = ""; FILE *m = fopen("/proc/self/maps", "r"); int in = 0, out = 0;
    while (fgets(l, sizeof l, m)) {
        char *a = strchr(l, '/'); if (!a || strcmp(a, last) == 0 || !(strstr(a, "libcudnn") || strstr(a, "libnvrtc") || strstr(a, "libcublas") || strstr(a, "libcudart"))) continue;
        strcpy(last, a); if (strncmp(a, v[2], strlen(v[2])) == 0) in++; else { out++; printf("  FROM ELSEWHERE %s", a); }
    }
    printf("  %d of NVIDIA's libraries open from Cozy's folder, %d from elsewhere\n", in, out);
    return out != 0;
}
