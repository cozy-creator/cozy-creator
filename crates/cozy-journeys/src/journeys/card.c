// NVIDIA's two driver libraries (NVML and CUDA) as J8's rental finds them: one card, which can be listed and opened and computes
// nothing. It doesn't state its generation, so the engine fetches no gigabytes of libraries for it.
#include <string.h>
typedef unsigned long long u64;
struct pci { char old[16]; unsigned domain, bus, device, id, subsystem; char bus_id[32]; };
struct memory { unsigned version; u64 total, reserved, free, used; };
static int text(char *to, unsigned length, const char *is) { strncpy(to, is, length); return 0; }

int nvmlInit_v2(void) { return 0; }
int nvmlShutdown(void) { return 0; }
const char *nvmlErrorString(int code) { return "not in the journey's card"; }
int nvmlDeviceGetCount_v2(unsigned *count) { *count = 1; return 0; }
int nvmlSystemGetDriverVersion(char *to, unsigned length) { return text(to, length, "580.95.05"); }
int nvmlDeviceGetHandleByIndex_v2(unsigned index, void **device) { *device = (void *)1; return index ? 2 : 0; }
int nvmlDeviceGetHandleByUUID(const char *uuid, void **device) { *device = (void *)1; return 0; }
int nvmlDeviceGetIndex(void *device, unsigned *index) { *index = 0; return 0; }
int nvmlDeviceGetName(void *device, char *to, unsigned length) { return text(to, length, "NVIDIA GeForce RTX 4090"); }
int nvmlDeviceGetUUID(void *device, char *to, unsigned length) { return text(to, length, "GPU-00000000-0000-0000-0000-000000000001"); }
int nvmlDeviceGetPciInfo_v3(void *of, struct pci *pci) {
    memset(pci, 0, sizeof *pci);
    strcpy(pci->old, "0000:01:00.0");
    strcpy(pci->bus_id, "00000000:01:00.0");
    pci->bus = 1;
    return 0;
}
int nvmlDeviceGetMemoryInfo_v2(void *device, struct memory *memory) {
    memory->total = 24ull << 30, memory->reserved = 0, memory->used = 1ull << 30, memory->free = 23ull << 30;
    return 0;
}

int cuInit(unsigned flags) { return 0; }
int cuDeviceGetByPCIBusId(int *device, const char *bus_id) { *device = 0; return 0; }
int cuDeviceGetAttribute(int *value, int attribute, int device) { *value = 0; return 0; }
