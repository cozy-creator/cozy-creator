use std::env;

fn main() {
    // TensorFS version in PEP 440 spelling (`0.29.0.dev0`, etc.).
    let version = env::var("CARGO_PKG_VERSION").unwrap();
    let version = match version.split_once("-dev") {
        Some((release, rest)) => {
            let (number, local) = rest
                .split_once('+')
                .map_or((rest, String::new()), |(number, local)| {
                    (number, format!("+{local}"))
                });
            format!(
                "{release}.dev{}{local}",
                number.trim_start_matches('.').parse::<u64>().unwrap_or(0)
            )
        }
        None => version,
    };
    println!("cargo:rustc-env=TENSORFS_VERSION={version}");
    println!("cargo:rerun-if-changed=build.rs");
}
