//! The complete ordered list of built-in packages. Each module supplies a
//! typed SPEC. A model crate can back several packages with independent paths.
//! Unlisted files never become public by accident.
macro_rules! packages {
    ($($(#[$attr:meta])* $name:ident),+ $(,)?) => {
        $($(#[$attr])* pub mod $name;)+

        /// Ordered registry for all built-in packages.
        pub const CATALOG: &[&crate::ModelSpec] = &[$(&$name::SPEC),+];

        const _: () = {
            $(let _ = crate::checked($name::SPEC);)+
        };
    };
}

packages! {
    anima,
    birefnet,
    #[path = "../packages/color_match.rs"]
    color_match,
    face_identity,
    fibo_2,
    flux_2,
    #[path = "../packages/flux_3_klein.rs"]
    flux_3_klein,
    hidream_o1,
    hunyuan_image_3,
    hy_nomas,
    ideogram_4_6,
    kandinsky_6,
    krea_2,
    ltx_2_5,
    minimax_h3,
    minimax_h3_image,
    moss_image,
    orbit,
    p_h3_image,
    qwen_image_2,
    relayvsr,
    rmbg_3,
    sdxl,
    upscale_models,
    qwen3,
    qwen3_5,
    qwen3_6,
    qwen4,
}
