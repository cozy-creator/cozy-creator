# cr-583 on Windows: which cuDNN a program gets that asks for it by name, with another one in System32 and on PATH.
import ctypes, os, shutil, subprocess, sys
from ctypes import wintypes
pkg, how = sys.argv[1], sys.argv[2]
k = ctypes.WinDLL('kernel32', use_last_error=True)
k.LoadLibraryExW.restype = k.GetProcAddress.restype = ctypes.c_void_p
k.LoadLibraryExW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p, wintypes.DWORD]
k.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
k.GetModuleFileNameW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR, wintypes.DWORD]
if 'dir' in how: assert k.SetDllDirectoryW(pkg)
names = ['cudnn64_9.dll', 'cudnn_graph64_9.dll', 'cudnn_ops64_9.dll', 'cudnn_cnn64_9.dll', 'cudnn_heuristic64_9.dll', 'cudnn_engines_precompiled64_9.dll', 'cudnn_engines_runtime_compiled64_9.dll', 'cudnn_engines_tensor_ir64_9.dll', 'nvrtc64_130_0.dll', 'cublasLt64_13.dll']
bad = 0
for n in names:
    h = k.LoadLibraryExW(n, None, 0)
    if not h: print('   ', n, 'FAILS', ctypes.get_last_error()); bad += 1; continue
    b = ctypes.create_unicode_buffer(1024); k.GetModuleFileNameW(h, b, 1024)
    ours = os.path.normcase(b.value).startswith(os.path.normcase(pkg)); bad += not ours
    print('   ', n, "Cozy's" if ours else 'FROM ELSEWHERE ' + b.value)
    if n == 'cudnn64_9.dll':
        f = k.GetProcAddress(h, b'cudnnGetVersion'); print('    version', ctypes.CFUNCTYPE(ctypes.c_size_t)(f)() if f else None)
print('  ', len(names) - bad, 'of', len(names), "from Cozy's package"); sys.exit(0)
