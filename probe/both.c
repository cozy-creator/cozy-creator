/* Opens argv[1] (the shim) if it isn't "-", then compiles a kernel with the libnvrtc at argv[2]. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
typedef void *prog;
int main(int c, char **v) {
    if (strcmp(v[1], "-")) {
        void *s = dlopen(v[1], RTLD_NOW | RTLD_LOCAL);
        if (!s) return printf("  FAILS %s\n", dlerror()), 1;
        printf("  cuDNN %zu\n", ((size_t(*)(void))dlsym(s, "open_cudnn"))());
    }
    void *h = dlopen(v[2], RTLD_NOW | RTLD_LOCAL);
    if (!h) return printf("  FAILS %s\n", dlerror()), 1;
    int (*create)(prog *, const char *, const char *, int, const char *const *, const char *const *) = dlsym(h, "nvrtcCreateProgram");
    int (*compile)(prog, int, const char *const *) = dlsym(h, "nvrtcCompileProgram");
    int (*size)(prog, size_t *) = dlsym(h, "nvrtcGetCUBINSize");
    prog p; const char *opt[] = {"--gpu-architecture=sm_89"}; size_t n = 0;
    create(&p, "__global__ void k(float *x) { x[blockIdx.x] = sqrtf(x[blockIdx.x]) + sinf(x[0]); }", "k.cu", 0, 0, 0);
    int e = compile(p, 1, opt);
    size(p, &n);
    char l[4096]; FILE *m = fopen("/proc/self/maps", "r"), *o = stdout; char last[4096] = "";
    while (fgets(l, sizeof l, m)) { char *f = strchr(l, '/'); if (f && strstr(f, "nvrtc") && strcmp(f, last)) { strcpy(last, f); fprintf(o, "  open %s", f); } }
    printf("  compile returned %d, %zu bytes of machine code\n", e, n);
    return e;
}
