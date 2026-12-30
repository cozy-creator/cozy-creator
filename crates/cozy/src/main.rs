//! The `cozy` binary dispatches to its roles: CLI verbs, `calcifer`, `machine serve`,
//! the hidden `__gpu_worker` GPU worker subcommand (`#4429`), and the hidden
//! `__cozy_wasm_gpu_worker` process-isolated custom-GPU-kernel worker (`#4591`).
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

/// mimalloc gives back what any thread freed, on every OS. glibc's malloc kept each thread's frees in that thread's arena: in one
/// Calcifer, web-scale's 5,000-asset project three times left 2,389 MB resident after its last delete, 62 MB of it in use (cl-822).
/// Counted, so Calcifer says what its code holds, which its resident memory doesn't (cl-826).
#[global_allocator]
static ALLOCATOR: platform::heap::Counted<mimalloc::MiMalloc> = platform::heap::Counted(mimalloc::MiMalloc);

fn main() -> std::process::ExitCode {
    build_stamp::hand_down();
    // Every role may hold a prompt, a passphrase or a project's data: none writes a core, nor what it starts (cl-1585).
    let _ = platform::private_exec::limit_own_cores();
    if let Some(code) = project_mount::run_supervisor() { std::process::exit(code); }
    let mut raw_args = std::env::args_os();
    let _exe = raw_args.next();
    let mut peek_args = raw_args.peekable();
    // Incoming upgrade bridge (`xs-301`): all outbound callers invoke `__gpu_worker`, while
    // accepting incoming `__cozy_runtime` preserves direct upgrades from already-installed
    // `v0.1.0` binaries. On any GPU host, `v0.1.0` runs
    // `<candidate> __cozy_runtime --print-kernel-pins` (and `--check-sidecar-abi`) before
    // swapping (`cozy update`, `cozy machine update`, and RC auto-update) and refuses the swap
    // with `kernel_pins_probe_failed` without it. Retire this arm once direct upgrades from
    // `v0.1.0` are no longer supported (e.g., `v0.2.0`).
    if peek_args.peek().is_some_and(|arg| {
        matches!(
            arg.to_str(),
            Some(gpu_worker::MULTI_CALL_SUBCOMMAND | "__cozy_runtime")
        )
    }) {
        let _ = peek_args.next();
        return gpu_worker::run_from_args(peek_args);
    }
    if peek_args
        .peek()
        .is_some_and(|arg| arg.to_str() == Some(gpu_worker::WASM_GPU_WORKER_SUBCOMMAND))
    {
        let _ = peek_args.next();
        return gpu_worker::run_wasm_gpu_worker_from_args(peek_args);
    }
    // Where this cozy started from, before an update can rename another build over it (cl-981); `machine serve` says a failure.
    let _ = platform::exe::record(api::version());
    // This binary embeds `gpu-worker` behind `__gpu_worker`, so Engine may fall back to it when no standalone override exists (#4429).
    runtime::enable_multi_call_runtime();
    // Built-in manifests and typed `Request::spawn` child calls share the one verified
    // `OperationDescriptor::schema_hash` the runtime's own registry generates.
    api::builtins::schema_hashes_from(gpu_worker::builtin_schema_hashes);
    // A request that its package refuses ends before anything is downloaded for it (cr-760).
    api::builtins::asked_through(gpu_worker::refuses);
    let args: Vec<std::ffi::OsString> = peek_args.collect();
    let words: Vec<&std::ffi::OsString> = args.iter().filter(|arg| *arg != "--json" && !api::env::is_cleaned_mark(arg)).collect();
    match words.as_slice() {
        [role] if *role == "calcifer" => calcifer::serve::main(),
        [role, flag, dir] if *role == "calcifer" && *flag == "--home" => {
            calcifer::serve::main_with_home(Some(std::path::PathBuf::from(dir)), false)
        }
        // How the cozy before an update tries this one (cl-978); not for people.
        [role, once, flag, dir] if *role == "calcifer" && *once == "--once" && *flag == "--home" => calcifer::serve::once(std::path::PathBuf::from(dir)),
        [role, rest @ ..] if *role == "calcifer" => {
            println!("Run the local controller. Cozy starts it automatically; use `cozy doctor` for repairs.");
            match rest.iter().all(|arg| *arg == "--help" || *arg == "-h") {
                true => std::process::ExitCode::SUCCESS,
                false => std::process::ExitCode::FAILURE,
            }
        }
        [noun, role, rest @ ..] if *noun == "machine" && *role == "serve" => {
            machine(std::iter::once(*role).chain(rest.iter().copied()).cloned())
        }
        // The machine's own process opening its GPUs (cl-977); not for people.
        [noun, role, rest @ ..] if *noun == "machine" && *role == "probe-gpus" => runtime::serve::probe_gpus(rest.iter().copied().cloned()),
        _ => cli::main(calcifer::notices()),
    }
}

/// `machine serve`'s arguments, from `serve` on.
fn machine(args: impl Iterator<Item = std::ffi::OsString>) -> std::process::ExitCode {
    runtime::serve::main(args)
}
