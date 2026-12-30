//! Optional `wasm-bindgen` bindings keeping plaintext key material strictly inside volatile
//! WebAssembly linear memory.
use wasm_bindgen::prelude::*;
use zeroize::Zeroizing;

use crate::{
    BundleCredential, Error, OwnerBundleFile, OwnerKeys, RecoveryKey, StoreKeyContext,
    WrappedStoreSlot, create_bundle, rotate_passphrase, sign_session_challenge,
    unlock_with_passphrase, unlock_with_recovery, unwrap_and_reencapsulate_store_key,
};

fn to_js_err(err: Error) -> JsValue {
    JsValue::from_str(&err.to_string())
}

/// Result of creating a new encrypted workspace bundle in browser WASM.
///
/// Dropping this handle zeroizes the recovery key and any untaken session from WASM linear memory.
#[wasm_bindgen]
pub struct WasmCreatedBundle {
    bundle_json: String,
    recovery_key: RecoveryKey,
    session: Option<WasmOwnerSession>,
}

#[wasm_bindgen]
impl WasmCreatedBundle {
    /// Serialized `owner.bundle.v1.json` ciphertext document safe to upload and persist.
    #[wasm_bindgen(getter)]
    pub fn bundle_json(&self) -> String {
        self.bundle_json.clone()
    }

    /// One-time 256-bit `cozy1-...` recovery key for the user backup ceremony.
    #[wasm_bindgen(getter)]
    pub fn recovery_key(&self) -> String {
        self.recovery_key.expose().to_owned()
    }

    /// Transfers the unlocked volatile-RAM session handle out of this creation result.
    pub fn take_session(&mut self) -> Result<WasmOwnerSession, JsValue> {
        self.session
            .take()
            .ok_or_else(|| JsValue::from_str("session already taken"))
    }
}

/// Unlocked owner key session held strictly inside volatile WASM linear memory.
///
/// Call [`Self::lock`] on lock, logout, or browser `pagehide` to drop and zeroize all secret key
/// material immediately.
#[wasm_bindgen]
pub struct WasmOwnerSession {
    keys: Option<OwnerKeys>,
}

#[wasm_bindgen]
impl WasmOwnerSession {
    /// Creates a new `owner.bundle.v1.json` with `Argon2id(64 MiB, t=4, p=1)` and returns the
    /// ciphertext bundle, one-time recovery key, and active session.
    pub fn create(
        passphrase: String,
        known_workspace_pin: Option<String>,
    ) -> Result<WasmCreatedBundle, JsValue> {
        let passphrase = Zeroizing::new(passphrase);
        let (bundle, recovery_key, keys) =
            create_bundle(&passphrase, known_workspace_pin).map_err(to_js_err)?;
        let bundle_bytes = bundle.to_bytes().map_err(to_js_err)?;
        let bundle_json = String::from_utf8(bundle_bytes)
            .map_err(|_| JsValue::from_str("invalid UTF-8 bundle"))?;
        Ok(WasmCreatedBundle {
            bundle_json,
            recovery_key,
            session: Some(WasmOwnerSession { keys: Some(keys) }),
        })
    }

    /// Unlocks `owner.bundle.v1.json` using the workspace passphrase.
    pub fn unlock_with_passphrase(
        bundle_json: &str,
        passphrase: String,
    ) -> Result<WasmOwnerSession, JsValue> {
        let passphrase = Zeroizing::new(passphrase);
        let bundle = OwnerBundleFile::from_bytes(bundle_json.as_bytes()).map_err(to_js_err)?;
        let keys = unlock_with_passphrase(&bundle, &passphrase).map_err(to_js_err)?;
        Ok(WasmOwnerSession { keys: Some(keys) })
    }

    /// Unlocks `owner.bundle.v1.json` using a 256-bit `cozy1-...` recovery key.
    pub fn unlock_with_recovery(
        bundle_json: &str,
        recovery_key: String,
    ) -> Result<WasmOwnerSession, JsValue> {
        let recovery_key = Zeroizing::new(recovery_key);
        let bundle = OwnerBundleFile::from_bytes(bundle_json.as_bytes()).map_err(to_js_err)?;
        let parsed = RecoveryKey::parse(&recovery_key).map_err(to_js_err)?;
        let keys = unlock_with_recovery(&bundle, &parsed).map_err(to_js_err)?;
        Ok(WasmOwnerSession { keys: Some(keys) })
    }

    /// Returns true while key material is unlocked in volatile WASM RAM.
    #[wasm_bindgen(getter)]
    pub fn is_unlocked(&self) -> bool {
        self.keys.is_some()
    }

    /// Drops and zeroizes all unlocked secret key material from WASM RAM immediately.
    pub fn lock(&mut self) {
        self.keys = None;
    }

    /// Raw 1952-byte FIPS 204 `ML-DSA-65` public verifying key.
    pub fn dsa_public_key(&self) -> Result<Vec<u8>, JsValue> {
        Ok(self.require_keys()?.dsa_public_key().to_vec())
    }

    /// Raw 1568-byte FIPS 203 `ML-KEM-1024` public encapsulation key.
    pub fn kem_public_key(&self) -> Result<Vec<u8>, JsValue> {
        Ok(self.require_keys()?.kem_public_key().to_vec())
    }

    /// Compact `ML-DSA-65` key identifier (`"mldsa65:<16 hex>"`).
    pub fn dsa_key_id(&self) -> Result<String, JsValue> {
        Ok(self.require_keys()?.dsa_key_id().to_owned())
    }

    /// Signs a Studio session PoP challenge with `ML-DSA-65`.
    pub fn sign_session_challenge(
        &self,
        fqdn: &str,
        machine_identity_fp: &str,
        challenge: &[u8],
    ) -> Result<Vec<u8>, JsValue> {
        let keys = self.require_keys()?;
        sign_session_challenge(keys.dsa_owner_seed(), fqdn, machine_identity_fp, challenge)
            .map_err(to_js_err)
    }

    /// Performs the 1-RTT store key unwrap and re-encapsulation to a VM's one-time
    /// `ephemeral_mlkem1024_pk`, returning serialized `EphemeralStoreOpen` JSON.
    #[allow(clippy::too_many_arguments)]
    pub fn unwrap_and_reencapsulate_store_key(
        &self,
        wrapped_slot_json: &str,
        account_id: &str,
        workspace_id: &str,
        store_id: &str,
        machine_identity_fp: &str,
        project_salt: Option<Vec<u8>>,
        ephemeral_mlkem1024_pk: &[u8],
    ) -> Result<String, JsValue> {
        let project_salt = project_salt.map(Zeroizing::new);
        let keys = self.require_keys()?;
        let slot =
            WrappedStoreSlot::from_bytes(wrapped_slot_json.as_bytes()).map_err(to_js_err)?;
        let ctx = StoreKeyContext {
            account_id,
            workspace_id,
            store_id,
            machine_identity_fp,
        };
        let open = unwrap_and_reencapsulate_store_key(
            keys.kem_owner_seed(),
            &slot,
            &ctx,
            project_salt.as_deref().map(Vec::as_slice),
            ephemeral_mlkem1024_pk,
        )
        .map_err(to_js_err)?;
        let bytes = open.to_bytes().map_err(to_js_err)?;
        String::from_utf8(bytes).map_err(|_| JsValue::from_str("invalid UTF-8 store open"))
    }

    fn require_keys(&self) -> Result<&OwnerKeys, JsValue> {
        self.keys
            .as_ref()
            .ok_or_else(|| JsValue::from_str("owner session is locked"))
    }
}

/// Validates syntax and checksum of a `cozy1-...` recovery key without unlocking anything.
#[wasm_bindgen]
pub fn validate_recovery_key(input: String) -> bool {
    let input = Zeroizing::new(input);
    RecoveryKey::parse(&input).is_ok()
}

/// Rotates the passphrase slot of `owner.bundle.v1.json` using the current passphrase.
#[wasm_bindgen]
pub fn rotate_bundle_passphrase_with_passphrase(
    bundle_json: &str,
    old_passphrase: String,
    new_passphrase: String,
) -> Result<String, JsValue> {
    let old_passphrase = Zeroizing::new(old_passphrase);
    let new_passphrase = Zeroizing::new(new_passphrase);
    let bundle = OwnerBundleFile::from_bytes(bundle_json.as_bytes()).map_err(to_js_err)?;
    let rotated = rotate_passphrase(
        &bundle,
        BundleCredential::Passphrase(&old_passphrase),
        &new_passphrase,
    )
    .map_err(to_js_err)?;
    let bytes = rotated.to_bytes().map_err(to_js_err)?;
    String::from_utf8(bytes).map_err(|_| JsValue::from_str("invalid UTF-8 bundle"))
}

/// Rotates the passphrase slot of `owner.bundle.v1.json` using a `cozy1-...` recovery key.
#[wasm_bindgen]
pub fn rotate_bundle_passphrase_with_recovery(
    bundle_json: &str,
    recovery_key: String,
    new_passphrase: String,
) -> Result<String, JsValue> {
    let recovery_key = Zeroizing::new(recovery_key);
    let new_passphrase = Zeroizing::new(new_passphrase);
    let bundle = OwnerBundleFile::from_bytes(bundle_json.as_bytes()).map_err(to_js_err)?;
    let parsed = RecoveryKey::parse(&recovery_key).map_err(to_js_err)?;
    let rotated =
        rotate_passphrase(&bundle, BundleCredential::Recovery(&parsed), &new_passphrase)
            .map_err(to_js_err)?;
    let bytes = rotated.to_bytes().map_err(to_js_err)?;
    String::from_utf8(bytes).map_err(|_| JsValue::from_str("invalid UTF-8 bundle"))
}
