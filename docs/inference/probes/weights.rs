
#[test]
fn audit_equal_size_linear_shape() {
    let expected = DimVec::from_slice(&[2048, 24]).unwrap();
    let result = validate_checkpoint_tensor_numel(
        "linear.weight", &[24, 2048], &expected, "BF16", DType::Bf16,
    );
    println!("Reversed linear dimensions passed element-count helper = {}", result.is_ok());
    assert!(result.is_ok());
}
