cmake_minimum_required(VERSION 3.26)

# Enforceable per-kernel `ptxas` register-spill budget gate invoked via `RULE_LAUNCH_COMPILE`
# (`cr-403` / `cr-414`):
#   1. Executes the underlying compiler command passed after `--`.
#   2. Preserves stdout/stderr diagnostics verbatim and fails immediately if the compiler fails.
#   3. Parses `nvcc --ptxas-options=-v` records (`Compiling entry function ...` /
#      `Function properties for ...` + `<S> bytes spill stores, <L> bytes spill loads`).
#   4. Consumes `STRASSEN_SPILL_ALLOWANCES` (`<kernel>=<max_bytes>`) generated from `strassen_kernels_abi.h`
#      plus optional regex patterns from `SPILL_ALLOWLIST_TXT` (`scripts/ci/kernel-spill-allowlist.txt`).
#   5. Fails the build if ANY kernel or device function exceeds its declared spill budget
#      (default budget: 0 bytes spill stores, 0 bytes spill loads).

set(_cmd "")
set(_after_sep FALSE)
math(EXPR _last_idx "${CMAKE_ARGC} - 1")
foreach(_i RANGE 0 ${_last_idx})
    set(_arg "${CMAKE_ARGV${_i}}")
    if(_after_sep)
        list(APPEND _cmd "${_arg}")
    elseif(_arg STREQUAL "--")
        set(_after_sep TRUE)
    endif()
endforeach()

if(NOT _cmd)
    message(FATAL_ERROR "check_ptxas_spills.cmake: missing compiler command after `--`")
endif()

execute_process(
    COMMAND ${_cmd}
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE _err
)

if(NOT "${_out}" STREQUAL "")
    message(STATUS "${_out}")
endif()
if(NOT "${_err}" STREQUAL "")
    # Print stderr diagnostics directly (avoids Windows 32 KiB CreateProcess limit on large ptxas logs).
    message("${_err}")
endif()

if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "check_ptxas_spills.cmake: compiler exited with status ${_rc}")
endif()

# Only inspect logs that actually contain `ptxas info` diagnostics.
set(_combined "${_out}\n${_err}")
if(NOT _combined MATCHES "ptxas info")
    return()
endif()

# Load generated per-kernel spill budgets from `required_symbols.cmake` (`strassen_kernels_abi.h`).
set(_budget_names "")
set(_budget_vals "")
if(DEFINED SPILL_ALLOWANCES_CMAKE AND EXISTS "${SPILL_ALLOWANCES_CMAKE}")
    include("${SPILL_ALLOWANCES_CMAKE}")
    if(DEFINED STRASSEN_SPILL_ALLOWANCES)
        foreach(_item ${STRASSEN_SPILL_ALLOWANCES})
            if(_item MATCHES "^([^=]+)=([0-9]+)$")
                list(APPEND _budget_names "${CMAKE_MATCH_1}")
                list(APPEND _budget_vals "${CMAKE_MATCH_2}")
            endif()
        endforeach()
    endif()
endif()

# Load optional ERE allowlist regexes (`scripts/ci/kernel-spill-allowlist.txt`).
set(_allow_regexes "")
if(DEFINED SPILL_ALLOWLIST_TXT AND EXISTS "${SPILL_ALLOWLIST_TXT}")
    file(STRINGS "${SPILL_ALLOWLIST_TXT}" _raw_allow)
    foreach(_line ${_raw_allow})
        string(STRIP "${_line}" _line)
        if(NOT _line STREQUAL "" AND NOT _line MATCHES "^#")
            list(APPEND _allow_regexes "${_line}")
        endif()
    endforeach()
endif()

find_program(_cxxfilt_exe c++filt)

function(_sk_check_kernel_spill raw_name arch stores loads out_violations_var)
    if(stores EQUAL 0 AND loads EQUAL 0)
        return()
    endif()

    set(_display_name "${raw_name}")
    if(_cxxfilt_exe)
        execute_process(
            COMMAND "${_cxxfilt_exe}" "${raw_name}"
            OUTPUT_VARIABLE _demangled
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(NOT "${_demangled}" STREQUAL "")
            set(_display_name "${_demangled}")
        endif()
    endif()

    # Check explicit regex allowlist (supports bounded `<regex>=<max_bytes>` ceilings as well as
    # legacy bare `<regex>` entries).
    set(_budget 0)
    foreach(_re ${_allow_regexes})
        if(_re MATCHES "^(.+)=([0-9]+)$")
            set(_pat "${CMAKE_MATCH_1}")
            set(_cap "${CMAKE_MATCH_2}")
            if(raw_name MATCHES "${_pat}" OR _display_name MATCHES "${_pat}")
                if(_cap GREATER _budget)
                    set(_budget "${_cap}")
                endif()
            endif()
        elseif(raw_name MATCHES "${_re}" OR _display_name MATCHES "${_re}")
            return()
        endif()
    endforeach()

    # Resolve declared `max_spill_bytes` from `strassen_kernels_abi.h` (default: 0).
    list(LENGTH _budget_names _num_budgets)
    if(_num_budgets GREATER 0)
        math(EXPR _last_b "${_num_budgets} - 1")
        foreach(_bi RANGE 0 ${_last_b})
            list(GET _budget_names ${_bi} _bname)
            list(GET _budget_vals ${_bi} _bval)
            if(raw_name STREQUAL "${_bname}" OR _display_name MATCHES "(^|[^A-Za-z0-9_])${_bname}([^A-Za-z0-9_]|$)")
                if(_bval GREATER _budget)
                    set(_budget "${_bval}")
                endif()
            endif()
        endforeach()
    endif()

    if(stores GREATER _budget OR loads GREATER _budget)
        set(_cur "${${out_violations_var}}")
        list(APPEND _cur
            "${_display_name} (${arch}): ${stores}B spill stores, ${loads}B spill loads (max_spill_bytes=${_budget})")
        set(${out_violations_var} "${_cur}" PARENT_SCOPE)
    endif()
endfunction()

# Parse `ptxas info` records line-by-line.
string(REPLACE "\r\n" "\n" _combined "${_combined}")
string(REPLACE ";" "__SEMI__" _combined "${_combined}")
string(REPLACE "\n" ";" _lines "${_combined}")

set(_cur_name "")
set(_cur_arch "unknown")
set(_cur_stores 0)
set(_cur_loads 0)
set(_have_cur FALSE)
set(_prop_name "")
set(_violations "")

foreach(_line ${_lines})
    string(REPLACE "__SEMI__" ";" _line "${_line}")

    if(_line MATCHES "ptxas info[ \t]*:[ \t]*Compiling entry function '([^']+)' for '([^']+)'")
        if(_have_cur)
            _sk_check_kernel_spill("${_cur_name}" "${_cur_arch}" "${_cur_stores}" "${_cur_loads}" _violations)
        endif()
        set(_cur_name "${CMAKE_MATCH_1}")
        set(_cur_arch "${CMAKE_MATCH_2}")
        set(_cur_stores 0)
        set(_cur_loads 0)
        set(_have_cur TRUE)
        set(_prop_name "")
    elseif(_line MATCHES "ptxas info[ \t]*:[ \t]*Function properties for[ \t]+([^ \t]+)")
        set(_prop_name "${CMAKE_MATCH_1}")
    elseif(_line MATCHES "([0-9]+)[ \t]+bytes spill stores,[ \t]*([0-9]+)[ \t]+bytes spill loads")
        set(_st "${CMAKE_MATCH_1}")
        set(_ld "${CMAKE_MATCH_2}")
        if(NOT "${_prop_name}" STREQUAL "")
            _sk_check_kernel_spill("${_prop_name}" "${_cur_arch}" "${_st}" "${_ld}" _violations)
            set(_prop_name "")
        elseif(_have_cur)
            if(_st GREATER _cur_stores)
                set(_cur_stores "${_st}")
            endif()
            if(_ld GREATER _cur_loads)
                set(_cur_loads "${_ld}")
            endif()
        else()
            _sk_check_kernel_spill("<unknown>" "${_cur_arch}" "${_st}" "${_ld}" _violations)
        endif()
    endif()
endforeach()

if(_have_cur)
    _sk_check_kernel_spill("${_cur_name}" "${_cur_arch}" "${_cur_stores}" "${_cur_loads}" _violations)
endif()

if(_violations)
    string(JOIN "\n  - " _msg ${_violations})
    message(FATAL_ERROR
        "check_ptxas_spills.cmake: register spill budget exceeded (declare justified max_spill_bytes in strassen_kernels_abi.h or fix spills):\n  - ${_msg}")
endif()
