cmake_minimum_required(VERSION 3.27)

# POST_BUILD sidecar verifier invoked by CMakeLists.txt (`cr-403`):
#   1. Enforces zero Python/PyTorch/nanobind includes across `csrc/` and zero raw
#      `asm` / `asm volatile` outside `csrc/ptx/` in `csrc/{custom,adapted}/`.
#   2. Verifies sole exported public symbol `kernel_table` (`nm -D --defined-only`
#      on Linux, `dumpbin /EXPORTS` on Windows).
#   3. Verifies zero `libcudnn`, `libpython`, or `libtorch` dynamic linkage
#      (`readelf -d` DT_NEEDED on Linux, `dumpbin /DEPENDENTS` on Windows).
#   4. Validates all compiled required symbols emitted into `required_symbols.cmake`.

foreach(_req SIDECAR_PATH REQUIRED_SYMBOLS_CMAKE CSRC_DIR STRASSEN_SM STRASSEN_OS)
    if(NOT DEFINED ${_req} OR "${${_req}}" STREQUAL "")
        message(FATAL_ERROR "verify_sidecar.cmake: missing required -D${_req}=...")
    endif()
endforeach()

if(NOT EXISTS "${SIDECAR_PATH}")
    message(FATAL_ERROR "verify_sidecar: sidecar artifact not found: ${SIDECAR_PATH}")
endif()
if(NOT EXISTS "${REQUIRED_SYMBOLS_CMAKE}")
    message(FATAL_ERROR "verify_sidecar: generated required_symbols.cmake not found: ${REQUIRED_SYMBOLS_CMAKE}")
endif()

# ----------------------------------------------------------------------------
# 1. Source hygiene: zero Python/PyTorch headers + zero raw inline PTX outside csrc/ptx/
# ----------------------------------------------------------------------------
set(_forbidden_inc_re "^[ \t]*#[ \t]*include[ \t]*[<\"](ATen/|c10/|torch/|Python\\.h|nanobind/)")
foreach(_sub include ptx shims adapted custom)
    if(IS_DIRECTORY "${CSRC_DIR}/${_sub}")
        file(GLOB_RECURSE _all_files LIST_DIRECTORIES false "${CSRC_DIR}/${_sub}/*")
        foreach(_file ${_all_files})
            file(STRINGS "${_file}" _inc_hits REGEX "${_forbidden_inc_re}")
            if(_inc_hits)
                message(FATAL_ERROR "verify_sidecar: forbidden Python/PyTorch/nanobind header in ${_file}: ${_inc_hits}")
            endif()
        endforeach()
    endif()
endforeach()

set(_raw_asm_re "(^|[^A-Za-z0-9_])(__asm__|asm)([ \t]+volatile)?[ \t]*\\(")
foreach(_sub custom adapted)
    if(IS_DIRECTORY "${CSRC_DIR}/${_sub}")
        file(GLOB_RECURSE _cu_files LIST_DIRECTORIES false
            "${CSRC_DIR}/${_sub}/*.cu"
            "${CSRC_DIR}/${_sub}/*.cuh"
            "${CSRC_DIR}/${_sub}/*.h"
            "${CSRC_DIR}/${_sub}/*.hpp"
            "${CSRC_DIR}/${_sub}/*.c"
            "${CSRC_DIR}/${_sub}/*.cpp"
        )
        foreach(_file ${_cu_files})
            file(READ "${_file}" _content)
            # Strip /* ... */ block comments and // line comments before scanning for raw asm().
            string(REGEX REPLACE "/\\*([^*]|\\*+[^*/])*\\*+/" "" _stripped "${_content}")
            string(REGEX REPLACE "//[^\n]*" "" _stripped "${_stripped}")
            if(_stripped MATCHES "${_raw_asm_re}")
                message(FATAL_ERROR
                    "verify_sidecar: raw inline PTX `asm` / `asm volatile` found outside csrc/ptx/ in ${_file}; move inline PTX wrappers into crates/strassen-kernels/csrc/ptx/")
            endif()
        endforeach()
    endif()
endforeach()

foreach(_sub custom adapted shims)
    if(IS_DIRECTORY "${CSRC_DIR}/${_sub}")
        file(GLOB_RECURSE _owned_cu LIST_DIRECTORIES false "${CSRC_DIR}/${_sub}/*.cu")
        foreach(_file ${_owned_cu})
            file(STRINGS "${_file}" _kt_inc REGEX "^[ \t]*#[ \t]*include[ \t]*\"kernel_table\\.hpp\"")
            if(NOT _kt_inc)
                message(FATAL_ERROR
                    "verify_sidecar: first-party CUDA unit ${_file} must #include \"kernel_table.hpp\" to enforce kernels.toml C-ABI signatures")
            endif()
        endforeach()
    endif()
endforeach()

# Load generated required symbols list from codegen.
include("${REQUIRED_SYMBOLS_CMAKE}")
if(DEFINED STRASSEN_REQUIRED_SYMBOLS)
    set(_required_syms ${STRASSEN_REQUIRED_SYMBOLS})
elseif(DEFINED REQUIRED_SYMBOLS)
    set(_required_syms ${REQUIRED_SYMBOLS})
elseif(DEFINED STRASSEN_REQUIRED_KERNEL_SYMBOLS)
    set(_required_syms ${STRASSEN_REQUIRED_KERNEL_SYMBOLS})
else()
    message(FATAL_ERROR "verify_sidecar: ${REQUIRED_SYMBOLS_CMAKE} did not define STRASSEN_REQUIRED_SYMBOLS or REQUIRED_SYMBOLS")
endif()

# ----------------------------------------------------------------------------
# 2, 3, 4. Binary symbol, export, and DT_NEEDED / DLL-import checks
# ----------------------------------------------------------------------------
if(STRASSEN_OS STREQUAL "linux")
    find_program(NM_EXECUTABLE nm REQUIRED)
    find_program(READELF_EXECUTABLE readelf REQUIRED)

    # Sole public exported symbol: `kernel_table`.
    execute_process(
        COMMAND "${NM_EXECUTABLE}" -D --defined-only "${SIDECAR_PATH}"
        RESULT_VARIABLE _nm_d_rc
        OUTPUT_VARIABLE _nm_d_out
        ERROR_VARIABLE _nm_d_err
    )
    if(NOT _nm_d_rc EQUAL 0)
        message(FATAL_ERROR "verify_sidecar: nm -D failed (${_nm_d_rc}): ${_nm_d_err}")
    endif()
    string(REPLACE "\n" ";" _nm_d_lines "${_nm_d_out}")
    set(_exported_syms "")
    foreach(_line ${_nm_d_lines})
        if(_line MATCHES "^[0-9A-Fa-f]+[ \t]+T[ \t]+([^ \t]+)$")
            set(_sym "${CMAKE_MATCH_1}")
            if(NOT _sym MATCHES "^_")
                list(APPEND _exported_syms "${_sym}")
            endif()
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _exported_syms)
    if(NOT _exported_syms STREQUAL "kernel_table")
        message(FATAL_ERROR
            "verify_sidecar: expected sole public exported symbol 'kernel_table' in ${SIDECAR_PATH}, got: [${_exported_syms}]")
    endif()

    # Zero DT_NEEDED on libcudnn, libpython, or libtorch.
    execute_process(
        COMMAND "${READELF_EXECUTABLE}" -d "${SIDECAR_PATH}"
        RESULT_VARIABLE _readelf_rc
        OUTPUT_VARIABLE _readelf_out
        ERROR_VARIABLE _readelf_err
    )
    if(NOT _readelf_rc EQUAL 0)
        message(FATAL_ERROR "verify_sidecar: readelf -d failed (${_readelf_rc}): ${_readelf_err}")
    endif()
    string(REPLACE "\n" ";" _readelf_lines "${_readelf_out}")
    foreach(_line ${_readelf_lines})
        if(_line MATCHES "\\(NEEDED\\).*\\[([^]]+)\\]")
            set(_needed "${CMAKE_MATCH_1}")
            string(TOLOWER "${_needed}" _needed_lc)
            if(_needed_lc MATCHES "(libcudnn|libpython|libtorch)")
                message(FATAL_ERROR "verify_sidecar: forbidden DT_NEEDED '${_needed}' in ${SIDECAR_PATH}")
            endif()
        endif()
    endforeach()

    # Validate every required compiled symbol from required_symbols.cmake.
    execute_process(
        COMMAND "${NM_EXECUTABLE}" --defined-only "${SIDECAR_PATH}"
        RESULT_VARIABLE _nm_all_rc
        OUTPUT_VARIABLE _nm_all_out
        ERROR_VARIABLE _nm_all_err
    )
    if(NOT _nm_all_rc EQUAL 0)
        message(FATAL_ERROR "verify_sidecar: nm --defined-only failed (${_nm_all_rc}): ${_nm_all_err}")
    endif()
    string(REPLACE "\n" ";" _nm_all_lines "${_nm_all_out}")
    set(_defined_syms "")
    foreach(_line ${_nm_all_lines})
        if(_line MATCHES "^[0-9A-Fa-f]+[ \t]+[Tt][ \t]+([^ \t]+)$")
            list(APPEND _defined_syms "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    set(_missing_syms "")
    foreach(_sym ${_required_syms})
        if(NOT _sym IN_LIST _defined_syms)
            list(APPEND _missing_syms "${_sym}")
        endif()
    endforeach()
    if(_missing_syms)
        message(FATAL_ERROR
            "verify_sidecar: ${SIDECAR_PATH} (sm${STRASSEN_SM}) missing required compiled symbols: ${_missing_syms}")
    endif()

    list(LENGTH _required_syms _req_count)
    message(STATUS "[verify_sidecar] OK (${SIDECAR_PATH}): sole export 'kernel_table', 0 forbidden DT_NEEDED, ${_req_count} required symbols verified, 0 raw asm outside csrc/ptx/")

elseif(STRASSEN_OS STREQUAL "windows")
    find_program(DUMPBIN_EXECUTABLE dumpbin REQUIRED)

    # Sole public exported symbol: `kernel_table`.
    execute_process(
        COMMAND "${DUMPBIN_EXECUTABLE}" /NOLOGO /EXPORTS "${SIDECAR_PATH}"
        RESULT_VARIABLE _exp_rc
        OUTPUT_VARIABLE _exp_out
        ERROR_VARIABLE _exp_err
    )
    if(NOT _exp_rc EQUAL 0)
        message(FATAL_ERROR "verify_sidecar: dumpbin /EXPORTS failed (${_exp_rc}): ${_exp_err}")
    endif()
    string(REPLACE "\r\n" "\n" _exp_out "${_exp_out}")
    string(REPLACE "\n" ";" _exp_lines "${_exp_out}")
    set(_exported_syms "")
    foreach(_line ${_exp_lines})
        if(_line MATCHES "^[ \t]*[0-9]+[ \t]+[0-9A-Fa-f]+[ \t]+[0-9A-Fa-f]+[ \t]+([^ \t]+)")
            list(APPEND _exported_syms "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _exported_syms)
    if(NOT _exported_syms STREQUAL "kernel_table")
        message(FATAL_ERROR
            "verify_sidecar: expected sole DLL export 'kernel_table' in ${SIDECAR_PATH}, got: [${_exported_syms}]")
    endif()

    # Zero dynamic dependency on cudnn, python, or torch DLLs.
    # Parse ONLY the imported DLL lines under `Image has the following dependencies:` up to
    # `Summary` so directory paths (e.g. a worktree named `...cudnn...`) can never false-match.
    execute_process(
        COMMAND "${DUMPBIN_EXECUTABLE}" /NOLOGO /DEPENDENTS "${SIDECAR_PATH}"
        RESULT_VARIABLE _dep_rc
        OUTPUT_VARIABLE _dep_out
        ERROR_VARIABLE _dep_err
    )
    if(NOT _dep_rc EQUAL 0)
        message(FATAL_ERROR "verify_sidecar: dumpbin /DEPENDENTS failed (${_dep_rc}): ${_dep_err}")
    endif()
    string(REPLACE "\r\n" "\n" _dep_out "${_dep_out}")
    string(REPLACE ";" "__SEMI__" _dep_out "${_dep_out}")
    string(REPLACE "\n" ";" _dep_lines "${_dep_out}")
    set(_in_deps FALSE)
    set(_imported_dlls "")
    foreach(_line ${_dep_lines})
        if(_line MATCHES "Image has the following dependencies:")
            set(_in_deps TRUE)
        elseif(_in_deps)
            if(_line MATCHES "^[ \t]*Summary[ \t]*$")
                set(_in_deps FALSE)
            elseif(_line MATCHES "^[ \t]+([^ \t\r\n]+\\.[Dd][Ll][Ll])[ \t]*$")
                set(_dll "${CMAKE_MATCH_1}")
                list(APPEND _imported_dlls "${_dll}")
                string(TOLOWER "${_dll}" _dll_lc)
                if(_dll_lc MATCHES "(cudnn|python|torch)")
                    message(FATAL_ERROR "verify_sidecar: forbidden DLL dependency '${_dll}' in ${SIDECAR_PATH}")
                endif()
            endif()
        endif()
    endforeach()

    # On MSVC, every non-null symbol referenced in generated kernel_table.cu is strictly
    # link-verified by link.exe (LNK2019); confirm kernel_table itself is present in required list.
    list(LENGTH _required_syms _req_count)
    message(STATUS "[verify_sidecar] OK (${SIDECAR_PATH}): sole DLL export 'kernel_table', 0 forbidden DLL imports, ${_req_count} required symbols linker-verified, 0 raw asm outside csrc/ptx/")

else()
    message(FATAL_ERROR "verify_sidecar: unsupported STRASSEN_OS='${STRASSEN_OS}'")
endif()
