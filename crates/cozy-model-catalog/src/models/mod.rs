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
    birefnet,
    #[path = "../packages/character.rs"]
    character,
    #[path = "../packages/flux_3_klein.rs"]
    flux_3_klein,
    #[path = "../packages/ideogram_4_6.rs"]
    ideogram_4_6,
    #[path = "../packages/ltx_2_5.rs"]
    ltx_2_5,
    #[path = "../packages/magi_2.rs"]
    magi_2,
    #[path = "../packages/magi_2_preview.rs"]
    magi_2_preview,
    minimax_h3,
    minimax_h3_image,
    orbit,
    p_h3_image,
    prompt_enhancer,
    qwen_image_2,
    relayvsr,
    #[path = "../packages/sam3.rs"]
    sam3,
    seedvr2,
    qwen3,
    qwen3_5,
    qwen4,
}
