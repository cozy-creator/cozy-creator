# Pinned upstream checkouts, for the kernels of the card and of the processor. Needs REPO_ROOT.

# Parse a pinned 40-hex commit SHA from `UPSTREAM-PINS.toml` for `[pins.<pin_name>]`.
function(sk_read_upstream_pin pin_name out_var)
    set(_pins_file "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../UPSTREAM-PINS.toml")
    if(NOT EXISTS "${_pins_file}")
        message(FATAL_ERROR "Missing ${_pins_file}")
    endif()
    file(STRINGS "${_pins_file}" _lines)
    set(_in_sec FALSE)
    set(_sha "")
    foreach(_line ${_lines})
        if(_line MATCHES "^\\[pins\\.([^]]+)\\]")
            if("${CMAKE_MATCH_1}" STREQUAL "${pin_name}")
                set(_in_sec TRUE)
            else()
                set(_in_sec FALSE)
            endif()
        elseif(_line MATCHES "^\\[")
            set(_in_sec FALSE)
        elseif(_in_sec AND _line MATCHES "^[ \t]*commit[ \t]*=[ \t]*\"([0-9a-fA-F]+)\"")
            string(LENGTH "${CMAKE_MATCH_1}" _sha_len)
            if(_sha_len EQUAL 40)
                set(_sha "${CMAKE_MATCH_1}")
                break()
            endif()
        endif()
    endforeach()
    if("${_sha}" STREQUAL "")
        message(FATAL_ERROR "UPSTREAM-PINS.toml missing 40-hex commit pin for [pins.${pin_name}]")
    endif()
    string(TOLOWER "${_sha}" _sha)
    set(${out_var} "${_sha}" PARENT_SCOPE)
endfunction()

find_program(_sk_git_exe git)

# Resolve pinned upstream checkouts ONLY from explicit `-D<VAR>` / `$ENV{<VAR>}` or repo-local
# `third_party/` (zero world-writable `/tmp` or ambient `/opt` fallbacks), and verify `git HEAD`
# matches the exact 40-hex commit SHA pinned in `UPSTREAM-PINS.toml` whenever `.git` exists.
macro(sk_require_dep var pin_name sentinel default_rel_dir)
    if(NOT ${var})
        if(EXISTS "${REPO_ROOT}/${default_rel_dir}/${sentinel}")
            set(${var} "${REPO_ROOT}/${default_rel_dir}")
        endif()
    endif()
    if(NOT ${var} OR NOT EXISTS "${${var}}/${sentinel}")
        message(FATAL_ERROR
            "${var}='${${var}}' missing ${sentinel} (checkout pinned [pins.${pin_name}] into ${REPO_ROOT}/${default_rel_dir} or pass explicit -D${var}=<path>)")
    endif()
    sk_read_upstream_pin("${pin_name}" "_expected_sha_${pin_name}")
    if(EXISTS "${${var}}/.git")
        if(NOT _sk_git_exe)
            message(FATAL_ERROR "git is required to verify ${var}='${${var}}' against UPSTREAM-PINS.toml (${_expected_sha_${pin_name}})")
        endif()
        execute_process(
            COMMAND "${_sk_git_exe}" -c "safe.directory=${${var}}" -C "${${var}}" rev-parse HEAD
            RESULT_VARIABLE _git_rc
            OUTPUT_VARIABLE _actual_sha
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_VARIABLE _git_err
        )
        if(NOT _git_rc EQUAL 0)
            message(FATAL_ERROR "Failed to inspect git HEAD of ${var}='${${var}}': ${_git_err}")
        endif()
        string(TOLOWER "${_actual_sha}" _actual_sha)
        if(NOT _actual_sha STREQUAL "${_expected_sha_${pin_name}}")
            message(FATAL_ERROR
                "${var}='${${var}}' HEAD '${_actual_sha}' does not match UPSTREAM-PINS.toml [pins.${pin_name}] commit '${_expected_sha_${pin_name}}'")
        endif()
    endif()
endmacro()
