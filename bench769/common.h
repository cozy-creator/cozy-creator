#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>
#define CK(x) do { int e_ = int(x); if (e_) { printf("%s:%d %s: error %d (%s)\n", __FILE__, __LINE__, #x, e_, cudaGetErrorString(cudaError_t(e_))); fflush(stdout); exit(1); } } while (0)

// NVML through dlopen: the card's clock and power every 10 ms while a row runs.
struct Watch {
    using Dev = void*; Dev dev = nullptr;
    int (*clock)(Dev, int, unsigned*) = nullptr; int (*power)(Dev, unsigned*) = nullptr; int (*reasons)(Dev, unsigned long long*) = nullptr;
    struct Util { unsigned gpu, memory; }; int (*util)(Dev, Util*) = nullptr;
    std::atomic<bool> on{false}, quit{false}; std::thread th; double mhz = 0, watt = 0, mem = 0; long n = 0; unsigned long long why = 0;
    Watch() {
        void* l = dlopen("libnvidia-ml.so.1", RTLD_NOW); if (!l) { printf("no NVML\n"); return; }
        auto init = (int (*)())dlsym(l, "nvmlInit_v2"); auto get = (int (*)(unsigned, Dev*))dlsym(l, "nvmlDeviceGetHandleByIndex_v2");
        clock = (decltype(clock))dlsym(l, "nvmlDeviceGetClockInfo"); power = (decltype(power))dlsym(l, "nvmlDeviceGetPowerUsage");
        reasons = (decltype(reasons))dlsym(l, "nvmlDeviceGetCurrentClocksThrottleReasons"); util = (decltype(util))dlsym(l, "nvmlDeviceGetUtilizationRates");
        if (init() || get(0, &dev)) { printf("NVML refuses\n"); dev = nullptr; return; }
        th = std::thread([this] { while (!quit) { if (on) { unsigned c = 0, p = 0; unsigned long long r = 0; Util u{}; clock(dev, 1, &c); power(dev, &p); if (reasons) reasons(dev, &r); if (util) util(dev, &u); if (on) { mhz += c; watt += p / 1000.0; mem += u.memory; why |= r; ++n; } } std::this_thread::sleep_for(std::chrono::milliseconds(10)); } });
    }
    ~Watch() { quit = true; if (th.joinable()) th.join(); }
    void start() { mhz = watt = mem = 0; n = 0; why = 0; on = true; }
    void stop() { on = false; if (n) { mhz /= n; watt /= n; mem /= n; } }
};
extern Watch* watch;
struct Row { double ms, mhz, watt, mem; unsigned long long why; };
// Median of batches of about 40 ms over `seconds`, after a warm-up of a third of it.
inline Row timed(const std::function<void()>& f, double seconds = 0.9) {
    using C = std::chrono::steady_clock; auto since = [](C::time_point a) { return std::chrono::duration<double, std::milli>(C::now() - a).count(); };
    f(); CK(cudaDeviceSynchronize()); auto a = C::now(); f(); CK(cudaDeviceSynchronize()); f(); f(); CK(cudaDeviceSynchronize());
    int per = std::max(1, int(40.0 / std::max(0.002, since(a) / 3))); a = C::now();
    while (since(a) < seconds * 333) { for (int i = 0; i < per; ++i) f(); CK(cudaDeviceSynchronize()); }
    std::vector<double> v; watch->start(); a = C::now();
    while (since(a) < seconds * 1000 || v.size() < 3) { auto b = C::now(); for (int i = 0; i < per; ++i) f(); CK(cudaDeviceSynchronize()); v.push_back(since(b) / per); }
    watch->stop(); std::sort(v.begin(), v.end()); return {v[v.size() / 2], watch->mhz, watch->watt, watch->mem, watch->why};
}
template <class T> T* dev(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
