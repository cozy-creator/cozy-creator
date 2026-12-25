#include <dlfcn.h>
#include <stdio.h>
int main(int argc, char **argv) {
    int bad = 0;
    for (int i = 1; i < argc; i++) {
        void *h = dlopen(argv[i], RTLD_NOW | RTLD_LOCAL);
        if (h) printf("  loads   %s\n", argv[i]);
        else { bad = 1; printf("  FAILS   %s: %s\n", argv[i], dlerror()); }
    }
    return bad;
}
