//! Native cross-implementation interoperability tests proving byte-for-byte parity between
//! pure-Rust `cozy-web-crypto` (WASM-compatible), `aws-lc-rs`, and `project-vault`.
#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use aws_lc_rs::{
    kem::{Ciphertext as AwsKemCiphertext, DecapsulationKey as AwsDecapKey, EncapsulationKey as AwsEncapKey, ML_KEM_1024},
    signature::{KeyPair as _, ML_DSA_65, ML_DSA_65_SIGNING, PqdsaKeyPair, UnparsedPublicKey},
};
use cozy_web_crypto::{
    Argon2Params, BundleCredential, DEFAULT_ARGON2_ITERATIONS, DEFAULT_ARGON2_LANES,
    DEFAULT_ARGON2_MEMORY_KIB, EphemeralStoreOpen, Error, ML_DSA_65_PUBLIC_KEY_BYTES,
    ML_DSA_65_SIGNATURE_BYTES, ML_KEM_1024_CIPHERTEXT_BYTES, ML_KEM_1024_PUBLIC_KEY_BYTES,
    OwnerBundleFile, OwnerBundlePlaintext, OwnerKeys, RecoveryKey, SecretString, StoreKey,
    StoreKeyContext, WrappedStoreSlot, create_bundle, create_bundle_with_params,
    decapsulate_ephemeral_store_open_with_shared_secret, dsa_public_key_from_seed,
    kem_public_key_from_seed, mlkem1024_decapsulate, mlkem1024_encapsulate, rotate_passphrase,
    rotate_passphrase_with_params, rotate_recovery_key, session_challenge_transcript,
    sign_session_challenge, unlock_with_passphrase, unlock_with_recovery,
    unwrap_and_reencapsulate_store_key, verify_session_challenge,
    wrap_store_key_with_shared_secret,
};

#[test]
fn mldsa65_bidirectional_interop_and_seed_parity_with_aws_lc_rs() {
    let seed = [0x5Au8; 32];
    let fqdn = "studio-node-01.cozyvm.net";
    let machine_fp = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let challenge = [0xC3u8; 32];

    // 1. Seed -> public key parity (exact 1952-byte FIPS 204 ML-DSA-65 public key match!).
    let web_pk = dsa_public_key_from_seed(&seed);
    let aws_kp = PqdsaKeyPair::from_seed(&ML_DSA_65_SIGNING, &seed).unwrap();
    let aws_pk = aws_kp.public_key().as_ref();
    assert_eq!(web_pk.len(), ML_DSA_65_PUBLIC_KEY_BYTES);
    assert_eq!(
        web_pk.as_slice(),
        aws_pk,
        "ML-DSA-65 seed derivation must match aws-lc-rs byte-for-byte"
    );

    // 2. Sign in cozy-web-crypto -> verify in aws-lc-rs ML_DSA_65.
    let transcript = session_challenge_transcript(fqdn, machine_fp, &challenge).unwrap();
    let web_sig = sign_session_challenge(&seed, fqdn, machine_fp, &challenge).unwrap();
    assert_eq!(web_sig.len(), ML_DSA_65_SIGNATURE_BYTES);
    UnparsedPublicKey::new(&ML_DSA_65, aws_pk)
        .verify(&transcript, &web_sig)
        .expect("aws-lc-rs must verify signature produced by cozy-web-crypto");

    // Wrong transcript fails verification in aws-lc-rs.
    let wrong_transcript =
        session_challenge_transcript("other.cozyvm.net", machine_fp, &challenge).unwrap();
    assert!(
        UnparsedPublicKey::new(&ML_DSA_65, aws_pk)
            .verify(&wrong_transcript, &web_sig)
            .is_err()
    );

    // 3. Sign in aws-lc-rs ML_DSA_65 -> verify in cozy-web-crypto.
    let mut aws_sig = vec![0u8; ML_DSA_65_SIGNATURE_BYTES];
    let sig_len = aws_kp.sign(&transcript, &mut aws_sig).unwrap();
    aws_sig.truncate(sig_len);
    assert_eq!(aws_sig.len(), ML_DSA_65_SIGNATURE_BYTES);
    verify_session_challenge(&web_pk, fqdn, machine_fp, &challenge, &aws_sig)
        .expect("cozy-web-crypto must verify signature produced by aws-lc-rs");

    // Domain separation rejects mismatched fqdn, fingerprint, and challenge against aws-lc-rs sig.
    assert_eq!(
        verify_session_challenge(&web_pk, "wrong.cozyvm.net", machine_fp, &challenge, &aws_sig)
            .unwrap_err(),
        Error::InvalidSignature
    );
    assert_eq!(
        verify_session_challenge(&web_pk, fqdn, "sha256:deadbeef", &challenge, &aws_sig)
            .unwrap_err(),
        Error::InvalidSignature
    );
    let mut bad_challenge = challenge;
    bad_challenge[31] ^= 0x01;
    assert_eq!(
        verify_session_challenge(&web_pk, fqdn, machine_fp, &bad_challenge, &aws_sig).unwrap_err(),
        Error::InvalidSignature
    );
}

#[test]
fn mlkem1024_bidirectional_interop_with_aws_lc_rs() {
    // Direction A: keypair in cozy-web-crypto -> encapsulate in aws-lc-rs -> decapsulate in cozy-web-crypto.
    let web_seed = [0xA5u8; 64];
    let web_ek_bytes = kem_public_key_from_seed(&web_seed);
    assert_eq!(web_ek_bytes.len(), ML_KEM_1024_PUBLIC_KEY_BYTES);

    let aws_ek = AwsEncapKey::new(&ML_KEM_1024, &web_ek_bytes).unwrap();
    let (aws_ct, aws_ss) = aws_ek.encapsulate().unwrap();
    assert_eq!(aws_ct.as_ref().len(), ML_KEM_1024_CIPHERTEXT_BYTES);

    let web_ss = mlkem1024_decapsulate(&web_seed, aws_ct.as_ref()).unwrap();
    assert_eq!(
        web_ss.as_slice(),
        aws_ss.as_ref(),
        "ML-KEM-1024 decapsulation in cozy-web-crypto must match aws-lc-rs shared secret"
    );

    // Direction B: keypair in aws-lc-rs -> encapsulate in cozy-web-crypto -> decapsulate in aws-lc-rs.
    let aws_dk = AwsDecapKey::generate(&ML_KEM_1024).unwrap();
    let aws_ek_bytes = aws_dk.encapsulation_key().unwrap().key_bytes().unwrap();
    assert_eq!(aws_ek_bytes.as_ref().len(), ML_KEM_1024_PUBLIC_KEY_BYTES);

    let (web_ct, web_ss2) = mlkem1024_encapsulate(aws_ek_bytes.as_ref()).unwrap();
    assert_eq!(web_ct.len(), ML_KEM_1024_CIPHERTEXT_BYTES);

    let aws_ss2 = aws_dk
        .decapsulate(AwsKemCiphertext::from(web_ct.as_slice()))
        .unwrap();
    assert_eq!(
        web_ss2.as_slice(),
        aws_ss2.as_ref(),
        "ML-KEM-1024 encapsulation in cozy-web-crypto must decapsulate identically in aws-lc-rs"
    );
}

#[test]
fn one_rtt_xs303_store_open_exchange_end_to_end_with_aws_lc_rs_vm() {
    let owner_kem_seed = [0x77u8; 64];
    let owner_kem_pk = kem_public_key_from_seed(&owner_kem_seed);
    let ctx = StoreKeyContext {
        account_id: "acct_9901",
        workspace_id: "ws_4402",
        store_id: "proj_7703",
        machine_identity_fp: "sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210",
    };

    for project_salt in [None, Some(b"project-passphrase-hkdf-salt-v1!".as_slice())] {
        let original_k_s = StoreKey::generate().unwrap();

        // Step 1: Server/desktop using aws-lc-rs encapsulates K_S to owner's KEM_owner_pk.
        let aws_owner_ek = AwsEncapKey::new(&ML_KEM_1024, &owner_kem_pk).unwrap();
        let (slot_kem_ct, slot_ss) = aws_owner_ek.encapsulate().unwrap();
        let slot_ss_arr: [u8; 32] = slot_ss.as_ref().try_into().unwrap();
        let wrapped_slot = wrap_store_key_with_shared_secret(
            &original_k_s,
            slot_kem_ct.as_ref(),
            &slot_ss_arr,
            &ctx,
            project_salt,
        )
        .unwrap();
        let slot_wire = wrapped_slot.to_bytes().unwrap();

        // Step 2: Live VM generates one-time ephemeral ML-KEM-1024 keypair in aws-lc-rs.
        let vm_ephemeral_dk = AwsDecapKey::generate(&ML_KEM_1024).unwrap();
        let vm_ephemeral_pk = vm_ephemeral_dk
            .encapsulation_key()
            .unwrap()
            .key_bytes()
            .unwrap();

        // Step 3: Browser (cozy-web-crypto pure Rust) unwraps K_S and re-encapsulates to VM pk.
        let open = unwrap_and_reencapsulate_store_key(
            &owner_kem_seed,
            &WrappedStoreSlot::from_bytes(&slot_wire).unwrap(),
            &ctx,
            project_salt,
            vm_ephemeral_pk.as_ref(),
        )
        .unwrap();
        let open_wire = open.to_bytes().unwrap();
        let parsed_open = EphemeralStoreOpen::from_bytes(&open_wire).unwrap();

        // Step 4: Live VM (aws-lc-rs) decapsulates ML-KEM-1024 ciphertext and recovers exact K_S.
        let open_kem_ct = parsed_open.kem_ciphertext_bytes().unwrap();
        let vm_ss = vm_ephemeral_dk
            .decapsulate(AwsKemCiphertext::from(open_kem_ct.as_slice()))
            .unwrap();
        let vm_ss_arr: [u8; 32] = vm_ss.as_ref().try_into().unwrap();
        let recovered_k_s = decapsulate_ephemeral_store_open_with_shared_secret(
            vm_ephemeral_pk.as_ref(),
            &vm_ss_arr,
            &parsed_open,
            &ctx,
        )
        .unwrap();
        assert_eq!(recovered_k_s.as_bytes(), original_k_s.as_bytes());

        // Replay to a second VM's ephemeral keypair fails closed.
        let other_vm_dk = AwsDecapKey::generate(&ML_KEM_1024).unwrap();
        let other_vm_pk = other_vm_dk
            .encapsulation_key()
            .unwrap()
            .key_bytes()
            .unwrap();
        let other_ss = other_vm_dk
            .decapsulate(AwsKemCiphertext::from(open_kem_ct.as_slice()))
            .unwrap();
        let other_ss_arr: [u8; 32] = other_ss.as_ref().try_into().unwrap();
        assert_eq!(
            decapsulate_ephemeral_store_open_with_shared_secret(
                other_vm_pk.as_ref(),
                &other_ss_arr,
                &parsed_open,
                &ctx,
            )
            .unwrap_err(),
            Error::Unwrap
        );
    }
}

#[test]
fn recovery_key_format_is_byte_compatible_with_project_vault() {
    // Generated by cozy-web-crypto -> accepted verbatim by project-vault::RecoverySecret::parse.
    let web_key = RecoveryKey::generate().unwrap();
    let pv_parsed = project_vault::RecoverySecret::parse(project_vault::SecretString::from(
        web_key.expose().to_owned(),
    ))
    .expect("project-vault must parse cozy-web-crypto RecoveryKey");
    assert_eq!(pv_parsed.expose(), web_key.expose());

    // Generated by project-vault -> accepted verbatim by cozy-web-crypto::RecoveryKey::parse.
    let created = project_vault::Keybag::create(
        "interop-proj",
        project_vault::SecretString::from("test-passphrase".to_owned()),
    )
    .unwrap();
    let web_parsed = RecoveryKey::parse(created.recovery_secret.expose())
        .expect("cozy-web-crypto must parse project-vault RecoverySecret");
    assert_eq!(web_parsed.expose(), created.recovery_secret.expose());
}

#[test]
fn production_64mib_owner_bundle_roundtrip_rotation_and_redaction() {
    let pin = Some("sha256:11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff".to_owned());
    let (bundle, recovery, created) =
        create_bundle("correct horse battery staple", pin.clone()).unwrap();

    // Verify default browser-safe Argon2id parameters (64 MiB, t=4, p=1).
    let params = bundle.passphrase_kdf_params();
    assert_eq!(params.memory_kib, DEFAULT_ARGON2_MEMORY_KIB);
    assert_eq!(params.iterations, DEFAULT_ARGON2_ITERATIONS);
    assert_eq!(params.lanes, DEFAULT_ARGON2_LANES);

    // JSON serialization round-trip under strict 16 KiB cap.
    let json = bundle.to_bytes().unwrap();
    let reloaded = OwnerBundleFile::from_bytes(&json).unwrap();
    assert_eq!(reloaded, bundle);

    // Passphrase unlock & recovery unlock recover byte-identical keys.
    let by_pass = unlock_with_passphrase(&reloaded, "correct horse battery staple").unwrap();
    let by_rec = unlock_with_recovery(&reloaded, &recovery).unwrap();
    assert_eq!(by_pass.mk_owner(), created.mk_owner());
    assert_eq!(by_pass.dsa_owner_seed(), created.dsa_owner_seed());
    assert_eq!(by_pass.kem_owner_seed(), created.kem_owner_seed());
    assert_eq!(by_pass.dsa_public_key(), created.dsa_public_key());
    assert_eq!(by_pass.kem_public_key(), created.kem_public_key());
    assert_eq!(by_pass.known_workspace_pin(), pin.as_deref());
    assert_eq!(by_rec.mk_owner(), created.mk_owner());
    assert_eq!(by_rec.dsa_public_key(), created.dsa_public_key());
    assert_eq!(by_rec.kem_public_key(), created.kem_public_key());

    // Wrong passphrase fails closed.
    assert_eq!(
        unlock_with_passphrase(&reloaded, "wrong passphrase").unwrap_err(),
        Error::Unlock
    );

    // Passphrase rotation via recovery key keeps identical DSA_owner_pk & KEM_owner_pk.
    let rotated = rotate_passphrase(
        &reloaded,
        BundleCredential::Recovery(&recovery),
        "new rotated workspace passphrase",
    )
    .unwrap();
    assert_eq!(rotated.dsa_public_key, reloaded.dsa_public_key);
    assert_eq!(rotated.kem_public_key, reloaded.kem_public_key);
    assert_eq!(rotated.dsa_key_id, reloaded.dsa_key_id);
    assert_eq!(
        unlock_with_passphrase(&rotated, "correct horse battery staple").unwrap_err(),
        Error::Unlock
    );
    let after_rot = unlock_with_passphrase(&rotated, "new rotated workspace passphrase").unwrap();
    assert_eq!(after_rot.dsa_public_key(), created.dsa_public_key());
    assert_eq!(after_rot.kem_public_key(), created.kem_public_key());
    assert_eq!(after_rot.mk_owner(), created.mk_owner());

    // Recovery rotation keeps passphrase working and invalidates the old recovery key.
    let (rec_rotated, new_recovery) =
        rotate_recovery_key(&rotated, BundleCredential::Recovery(&recovery)).unwrap();
    assert_eq!(
        unlock_with_recovery(&rec_rotated, &recovery).unwrap_err(),
        Error::Unlock
    );
    let via_new_rec = unlock_with_recovery(&rec_rotated, &new_recovery).unwrap();
    assert_eq!(via_new_rec.mk_owner(), created.mk_owner());

    // Verify Debug output never leaks raw secret hex or credentials.
    let mk_hex = hex::encode(created.mk_owner());
    let dsa_seed_hex = hex::encode(created.dsa_owner_seed());
    let kem_seed_hex = hex::encode(created.kem_owner_seed());
    let debug_keys = format!("{created:?}");
    let debug_pt = format!("{:?}", created.plaintext());
    let debug_rec = format!("{recovery:?}");
    let debug_secret = format!("{:?}", SecretString::new("super-secret-value"));
    for secret in [&mk_hex, &dsa_seed_hex, &kem_seed_hex] {
        assert!(!debug_keys.contains(secret));
        assert!(!debug_pt.contains(secret));
    }
    assert!(!debug_rec.contains(recovery.expose()));
    assert!(!debug_secret.contains("super-secret-value"));

    // Fail-closed validation checks: unknown fields, wrong version, oversized bundle, tampered ciphertext.
    let mut unknown_field: serde_json::Value = serde_json::from_slice(&json).unwrap();
    unknown_field["unexpected"] = serde_json::json!(true);
    assert!(matches!(
        OwnerBundleFile::from_bytes(&serde_json::to_vec(&unknown_field).unwrap()),
        Err(Error::Format(_))
    ));

    let mut wrong_version: serde_json::Value = serde_json::from_slice(&json).unwrap();
    wrong_version["version"] = serde_json::json!(2);
    assert_eq!(
        OwnerBundleFile::from_bytes(&serde_json::to_vec(&wrong_version).unwrap()).unwrap_err(),
        Error::Unsupported
    );

    let oversized = vec![b' '; cozy_web_crypto::MAX_OWNER_BUNDLE_BYTES + 1];
    assert!(matches!(
        OwnerBundleFile::from_bytes(&oversized),
        Err(Error::Format(_))
    ));

    // Flipping a bit in recovery ciphertext fails AEAD authentication closed.
    let mut tampered = reloaded.clone();
    let mut ct_bytes = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        &tampered.recovery_slot.ciphertext,
    )
    .unwrap();
    ct_bytes[0] ^= 0x01;
    tampered.recovery_slot.ciphertext =
        base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &ct_bytes);
    assert_eq!(
        unlock_with_recovery(&tampered, &recovery).unwrap_err(),
        Error::Unlock
    );
}

#[test]
fn mlkem1024_rejects_invalid_public_keys_and_tampered_ciphertexts() {
    // FIPS 203 encapsulation key modulus check rejects all-0xFF bytes (coeffs >= q=3329).
    let invalid_ek = [0xFFu8; ML_KEM_1024_PUBLIC_KEY_BYTES];
    assert_eq!(
        mlkem1024_encapsulate(&invalid_ek).unwrap_err(),
        Error::InvalidKemPublicKey
    );
    assert_eq!(
        mlkem1024_encapsulate(&[0u8; ML_KEM_1024_PUBLIC_KEY_BYTES - 1]).unwrap_err(),
        Error::InvalidKemPublicKey
    );

    // Tampered ML-KEM-1024 ciphertext triggers implicit rejection -> AES-GCM unwrap fails closed.
    let owner_seed = [0x88u8; 64];
    let owner_pk = kem_public_key_from_seed(&owner_seed);
    let ctx = StoreKeyContext {
        account_id: "acct_tamper",
        workspace_id: "ws_tamper",
        store_id: "store_tamper",
        machine_identity_fp: "sha256:0000111122223333444455556666777788889999aaaabbbbccccddddeeeeffff",
    };
    let k_s = StoreKey::generate().unwrap();
    let mut slot = cozy_web_crypto::wrap_store_key_for_owner(&k_s, &owner_pk, &ctx, None).unwrap();
    let mut kem_ct = slot.kem_ciphertext_bytes().unwrap();
    kem_ct[42] ^= 0x40;
    slot.kem_ciphertext = base64::Engine::encode(
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        &kem_ct,
    );
    assert_eq!(
        cozy_web_crypto::unwrap_store_key(&owner_seed, &slot, &ctx, None).unwrap_err(),
        Error::Unwrap
    );

    // Future version envelopes with extra fields return Error::Unsupported (not Format).
    let future_v2 = br#"{"version": 2, "future_field": true}"#;
    assert_eq!(
        WrappedStoreSlot::from_bytes(future_v2).unwrap_err(),
        Error::Unsupported
    );
    assert_eq!(
        EphemeralStoreOpen::from_bytes(future_v2).unwrap_err(),
        Error::Unsupported
    );
}

#[test]
fn zeroize_on_drop_kem_modulus_validation_and_argon2_param_preservation() {
    fn assert_zeroize_on_drop<T: zeroize::ZeroizeOnDrop>() {}
    assert_zeroize_on_drop::<OwnerKeys>();
    assert_zeroize_on_drop::<OwnerBundlePlaintext>();
    assert_zeroize_on_drop::<RecoveryKey>();
    assert_zeroize_on_drop::<StoreKey>();
    assert_zeroize_on_drop::<SecretString>();

    // Custom stronger Argon2id params are preserved by `rotate_passphrase` (no silent downgrade).
    let custom_params = Argon2Params {
        memory_kib: DEFAULT_ARGON2_MEMORY_KIB,
        iterations: 5,
        lanes: 1,
    };
    let (bundle, recovery, created) =
        create_bundle_with_params("strong-pw-1", None, custom_params).unwrap();
    assert_eq!(bundle.passphrase_kdf_params(), custom_params);

    // Outer `kem_public_key` with invalid FIPS 203 modulus bytes is rejected by `from_bytes` pre-unlock.
    let mut bad_kem_bundle = bundle.clone();
    bad_kem_bundle.kem_public_key = base64::Engine::encode(
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        [0xFFu8; ML_KEM_1024_PUBLIC_KEY_BYTES],
    );
    assert_eq!(
        OwnerBundleFile::from_bytes(&serde_json::to_vec(&bad_kem_bundle).unwrap()).unwrap_err(),
        Error::InvalidKemPublicKey
    );

    // `rotate_passphrase` keeps `iterations = 5` instead of downgrading to default `4`.
    let rotated = rotate_passphrase(
        &bundle,
        BundleCredential::Recovery(&recovery),
        "strong-pw-2",
    )
    .unwrap();
    assert_eq!(rotated.passphrase_kdf_params(), custom_params);
    assert_eq!(
        unlock_with_passphrase(&rotated, "strong-pw-2")
            .unwrap()
            .mk_owner(),
        created.mk_owner()
    );

    // `rotate_passphrase_with_params` applies validated updates and rejects out-of-bounds params.
    let updated_params = Argon2Params {
        memory_kib: DEFAULT_ARGON2_MEMORY_KIB,
        iterations: 3,
        lanes: 2,
    };
    let upgraded = rotate_passphrase_with_params(
        &rotated,
        BundleCredential::Recovery(&recovery),
        "strong-pw-3",
        updated_params,
    )
    .unwrap();
    assert_eq!(upgraded.passphrase_kdf_params(), updated_params);
    assert_eq!(
        unlock_with_passphrase(&upgraded, "strong-pw-3")
            .unwrap()
            .mk_owner(),
        created.mk_owner()
    );
    assert!(matches!(
        rotate_passphrase_with_params(
            &upgraded,
            BundleCredential::Recovery(&recovery),
            "strong-pw-4",
            Argon2Params {
                memory_kib: 1024,
                iterations: 1,
                lanes: 1,
            },
        ),
        Err(Error::Format(_))
    ));

    // Overlong pasted recovery key fails closed without buffer reallocation.
    let overlong = format!("cozy1-{}", "a".repeat(200));
    assert_eq!(
        RecoveryKey::parse(&overlong).unwrap_err(),
        Error::InvalidRecoveryKey
    );
}
