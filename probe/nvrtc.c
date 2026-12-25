/* Compiles a kernel with the libnvrtc at argv[1], which has to find libnvrtc-builtins itself. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <stdio.h>
typedef void *prog;
int main(int c, char **v) {
    void *h = dlopen(v[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) return printf("  FAILS %s\n", dlerror()), 1;
    int (*create)(prog *, const char *, const char *, int, const char *const *, const char *const *) = dlsym(h, "nvrtcCreateProgram");
    int (*compile)(prog, int, const char *const *) = dlsym(h, "nvrtcCompileProgram");
    int (*size)(prog, size_t *) = dlsym(h, "nvrtcGetCUBINSize");
    prog p; const char *opt[] = {"--gpu-architecture=sm_89"}; size_t n = 0;
    create(&p, "__global__ void k(float *x) { x[blockIdx.x] = sqrtf(x[blockIdx.x]) + sinf(x[0]); }", "k.cu", 0, 0, 0);
    int e = compile(p, 1, opt);
    size(p, &n);
    struct link_map *m; dlinfo(h, RTLD_DI_LINKMAP, &m);
    for (; m; m = m->l_next) if (m->l_name && __builtin_strstr(m->l_name, "nvrtc")) printf("  loaded %s\n", m->l_name);
    printf("  compile returned %d, %zu bytes of machine code\n", e, n);
    return e;
}
