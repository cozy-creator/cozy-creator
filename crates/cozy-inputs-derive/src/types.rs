use syn::{GenericArgument, PathArguments, Type};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LeafType {
    String,
    Bool,
    SignedInt,
    UnsignedInt,
    Float,
    Prompt,
    AspectRatio,
    ImageFormat,
    StagedMedia,
    MapStringToF64List,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ClassifiedType {
    pub(crate) is_option: bool,
    pub(crate) is_vec: bool,
    pub(crate) leaf: LeafType,
}

impl ClassifiedType {
    pub(crate) fn is_numeric_int(self) -> bool {
        matches!(self.leaf, LeafType::SignedInt | LeafType::UnsignedInt)
    }

    pub(crate) fn is_float(self) -> bool {
        matches!(self.leaf, LeafType::Float)
    }

    pub(crate) fn is_string(self) -> bool {
        matches!(self.leaf, LeafType::String)
    }

    pub(crate) fn is_staged_media(self) -> bool {
        matches!(self.leaf, LeafType::StagedMedia)
    }

    pub(crate) fn is_prompt(self) -> bool {
        matches!(self.leaf, LeafType::Prompt) && !self.is_vec
    }
}

pub(crate) fn classify_type(ty: &Type) -> ClassifiedType {
    let ty = unwrap_group(ty);
    if let Some(inner) = extract_single_generic_arg(ty, "Option") {
        let mut classified = classify_inner(inner);
        classified.is_option = true;
        return classified;
    }
    classify_inner(ty)
}

/// Unwrap outer `Option<...>` and/or `Vec<...>` wrappers to return the underlying leaf type.
pub(crate) fn extract_leaf_type(ty: &Type) -> &Type {
    let ty = unwrap_group(ty);
    let ty = extract_single_generic_arg(ty, "Option")
        .map(unwrap_group)
        .unwrap_or(ty);
    extract_single_generic_arg(ty, "Vec")
        .map(unwrap_group)
        .unwrap_or(ty)
}

fn classify_inner(ty: &Type) -> ClassifiedType {
    let ty = unwrap_group(ty);
    if let Some(inner) = extract_single_generic_arg(ty, "Vec") {
        let leaf = classify_leaf(unwrap_group(inner));
        return ClassifiedType {
            is_option: false,
            is_vec: true,
            leaf,
        };
    }
    ClassifiedType {
        is_option: false,
        is_vec: false,
        leaf: classify_leaf(ty),
    }
}

fn classify_leaf(ty: &Type) -> LeafType {
    let ty = unwrap_group(ty);
    let Type::Path(tp) = ty else {
        return LeafType::Other;
    };
    let Some(seg) = tp.path.segments.last() else {
        return LeafType::Other;
    };
    match seg.ident.to_string().as_str() {
        "String" => LeafType::String,
        "bool" => LeafType::Bool,
        "i8" | "i16" | "i32" | "i64" | "isize" => LeafType::SignedInt,
        "u8" | "u16" | "u32" | "u64" | "usize" => LeafType::UnsignedInt,
        "f32" | "f64" => LeafType::Float,
        "PromptInput" => LeafType::Prompt,
        "AspectRatio" => LeafType::AspectRatio,
        "ImageFormat" => LeafType::ImageFormat,
        "StagedMedia" => LeafType::StagedMedia,
        "BTreeMap" | "HashMap" => {
            if is_string_to_float_vec_map(seg) {
                LeafType::MapStringToF64List
            } else {
                LeafType::Other
            }
        }
        _ => LeafType::Other,
    }
}

fn is_string_to_float_vec_map(seg: &syn::PathSegment) -> bool {
    let PathArguments::AngleBracketed(args) = &seg.arguments else {
        return false;
    };
    if args.args.len() != 2 {
        return false;
    }
    let (Some(GenericArgument::Type(k)), Some(GenericArgument::Type(v))) =
        (args.args.first(), args.args.iter().nth(1))
    else {
        return false;
    };
    if classify_leaf(k) != LeafType::String {
        return false;
    }
    let Some(elem) = extract_single_generic_arg(unwrap_group(v), "Vec") else {
        return false;
    };
    classify_leaf(elem) == LeafType::Float
}

fn extract_single_generic_arg<'a>(ty: &'a Type, wrapper: &str) -> Option<&'a Type> {
    let Type::Path(tp) = ty else {
        return None;
    };
    let seg = tp.path.segments.last()?;
    if seg.ident != wrapper {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &seg.arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    match args.args.first()? {
        GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

fn unwrap_group(mut ty: &Type) -> &Type {
    while let Type::Group(g) = ty {
        ty = &g.elem;
    }
    ty
}
