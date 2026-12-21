use super::*;

#[test]
fn state_write_requires_the_declared_geometry_dtype_and_layout() {
    let shape = [1, 2, 2, 1];
    let declared = TensorDesc::new(shape, DType::Bf16, Layout::Nchw);
    for incoming in [
        TensorDesc::new([1, 1, 2, 2], DType::Bf16, Layout::Nchw),
        TensorDesc::new(shape, DType::F32, Layout::Nchw),
        TensorDesc::contiguous(shape, DType::Bf16),
    ] {
        let attempt = Net::record(
            &[("x", incoming.clone())],
            &MemoryWeightResolver::new(),
            |net, xs| {
                let h = net.declare_state("history", StateKind::RecurrentState, declared.clone());
                Ok(net.state_out("write", xs[0], h)?.0)
            },
        );
        assert!(
            matches!(attempt, Err(AuthorError::InvalidShape { .. })),
            "{incoming:?}"
        );
    }
}

#[test]
fn valid_state_in_a_submodule_advances_only_its_own_version() {
    let desc = TensorDesc::contiguous(vec![2, 3], DType::F32);
    Net::record(
        &[("x", desc.clone())],
        &MemoryWeightResolver::new(),
        |net, xs| {
            let a = net.declare_state("a", StateKind::PrefixReuse, desc.clone());
            let b = net.declare_state("b", StateKind::PrefixReuse, desc);
            let initial = net.state_version(a)?;
            let (value, update) = net.sub("layer").state_out("write", xs[0], a)?;
            assert_eq!(update.version, initial + 1);
            assert_eq!(net.state_in(a)?, update);
            assert_eq!(net.state_version(b)?, initial);
            Ok(value)
        },
    )
    .unwrap();
}

#[test]
fn attention_reads_dependencies_but_cannot_invent_new_state_values() {
    let d = TensorDesc::contiguous(vec![1, 1, 1, 64], DType::Bf16);
    Net::record(&[("x", d)], &MemoryWeightResolver::new(), |net, xs| {
        let params = || AttentionParams {
            heads: 1,
            kv_heads: 1,
            head_dim: 64,
            mask: crate::exec::AttentionMask::Dense,
            scale: None,
        };
        let history = net.declare_state(
            "history",
            StateKind::RecurrentState,
            TensorDesc::contiguous(vec![1], DType::F32),
        );
        let x = xs[0];
        let rejected = net.attention_with_state("bad", x, x, x, params(), &[], &[history]);
        assert!(matches!(rejected, Err(AuthorError::InvalidOp { .. })));
        assert_eq!(net.state_version(history)?, 0);
        let prefix = net.declare_state("k", StateKind::PrefixReuse, net.desc(x)?);
        let (k, version) = net.state_out("store", x, prefix)?;
        let y = net.attention_with_state("ok", x, k, x, params(), &[prefix], &[])?;
        assert_eq!(net.state_in(prefix)?, version);
        Ok(y)
    })
    .unwrap();
}
