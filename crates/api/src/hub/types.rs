//! The documents cozy sends to and reads from the Hub, named as `api/openapi.yaml` names them, with
//! the fields cozy uses. The Hub and cozy are released apart, so an answer is read leniently (owner,
//! 2026-10-23): a field this does not know is ignored, a missing string, number, bool, list or map
//! is its empty value, a `null` list or map is empty, and a wrong shape names its field. A missing
//! object refuses, by name.
use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use zeroize::Zeroizing;

mod opt_zeroizing_string {
    use super::*;

    pub(super) fn serialize<S: Serializer>(
        val: &Option<Zeroizing<String>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        val.as_deref().serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Zeroizing<String>>, D::Error> {
        let opt = Option::<String>::deserialize(deserializer)?;
        Ok(opt.map(Zeroizing::new))
    }
}

/// A `null` list or map is an empty one: Go writes a nil slice as `null`.
fn null_is_empty<'de, D: Deserializer<'de>, T: Default + Deserialize<'de>>(
    d: D,
) -> Result<T, D::Error> {
    Option::<T>::deserialize(d).map(Option::unwrap_or_default)
}

/// A Hub account: its name, AuthKit user and orgs.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct Account {
    pub name: String,
    /// The AuthKit user it is.
    pub user_id: String,
    /// The orgs it is a member of.
    #[serde(deserialize_with = "null_is_empty")]
    pub orgs: Vec<String>,
    /// A platform admin, whose runs read every model's commits (a Hub before xs-173 says nothing).
    pub admin: bool,
}

/// `GET /v1/credit` answered: the caller's credit.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct CreditResponse {
    /// None for an account whose rentals never touch credit.
    pub credit: Option<CreditStatus>,
}

/// The caller's net balance (balance less holds and debt), in micros of USD.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct CreditStatus {
    pub available_usd_micros: i64,
}

/// RFC 9728's metadata: the origin this Hub's tokens are for.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ProtectedResource {
    pub resource: String,
    /// The issuers whose tokens it takes.
    pub authorization_servers: Vec<String>,
    /// The run capability's operations it grants (`tensorhub_model_read` from xs-173's Hub).
    #[serde(deserialize_with = "null_is_empty")]
    pub authorization_details_types_supported: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct DeviceKeyEnrollment {
    pub enrollment_id: String,
    pub challenge: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct DeviceKeyChallenge {
    pub challenge_id: String,
    pub challenge: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct AuthResult {
    pub token_set: Option<TokenSet>,
    pub device_key: Option<SignedDeviceKey>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub(crate) struct TokenSet {
    pub access_token: String,
    pub token_type: String,
    pub expires_in: i64,
}

/// The token is never printed.
impl std::fmt::Debug for TokenSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenSet").field("token_type", &self.token_type).field("expires_in", &self.expires_in).finish_non_exhaustive()
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct SignedDeviceKey {
    pub id: String,
}

/// A machine's DPoP-bound token for its capability (AuthKit's jwt-bearer grant).
#[derive(Default, Deserialize)]
#[serde(default)]
pub struct WorkloadToken {
    pub access_token: String,
    pub token_type: String,
    pub expires_in: i64,
}

/// The token is never printed.
impl std::fmt::Debug for WorkloadToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkloadToken").field("token_type", &self.token_type).field("expires_in", &self.expires_in).finish_non_exhaustive()
    }
}

/// Where a machine reaches this Hub (`GET /v1/execution-environment`).
#[derive(Debug, Deserialize)]
pub struct ExecutionEnvironment {
    pub environment: Environment,
}

/// The Hub's origins and CA as a run's machine receives them, by variable name.
#[derive(Debug, Default, Deserialize)]
#[serde(default, rename_all = "SCREAMING_SNAKE_CASE")]
pub struct Environment {
    pub tensorhub_origin: String,
    pub tensorhub_public_origin: String,
    /// The CA a machine trusts for the origin when a private CA signs it (a test Hub).
    pub tensorhub_ca_der_b64url: Option<String>,
}

/// The software versions and protocol capabilities machines run (`GET /v1/software`).
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Software {
    pub protocol_version: u32,
    #[serde(deserialize_with = "null_is_empty")]
    pub min_cozy: String,
    #[serde(deserialize_with = "null_is_empty")]
    pub cozy: String,
    #[serde(deserialize_with = "null_is_empty")]
    pub executor_backend: String,
    /// The operator's pin, not the current worker image's.
    pub pinned: bool,
    #[serde(deserialize_with = "null_is_empty")]
    pub capabilities: Vec<String>,
}

/// The keys whose signatures a rental's machine accepts, for `lease_seconds` before it asks again.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct WorkerAuthorizedKeys {
    pub worker_id: String,
    /// FIPS 204 `ML-DSA-65` public keys, unpadded base64url.
    #[serde(deserialize_with = "null_is_empty")]
    pub authorized_keys: Vec<String>,
    pub lease_seconds: i64,
    /// What the machine holds its first download to (th-405). None from a Hub before it, or one this can't read: the keys
    /// stand all the same.
    #[serde(deserialize_with = "readable")]
    pub link_floor: Option<WorkerLinkFloor>,
}

/// A value this client can read, else none: never a reason to refuse the document it is in.
fn readable<'de, D: Deserializer<'de>, T: serde::de::DeserializeOwned>(d: D) -> Result<Option<T>, D::Error> {
    Ok(Option::<Value>::deserialize(d)?.and_then(|value| serde_json::from_value(value).ok()))
}

/// The floor a rental's first download is held to (th-405): past its first `warmup_seconds`, the link's pace at `mbps` or
/// more. Under it for `window_seconds`, the machine reports a [`WorkerSlowLink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct WorkerLinkFloor {
    pub mbps: u32,
    pub warmup_seconds: u32,
    pub window_seconds: u32,
}

/// What a rental's machine measured of its own host (`POST /v1/worker/rental/speed`).
#[derive(Debug, Default, Serialize)]
pub struct WorkerSpeedReport {
    pub worker_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub download: Option<WorkerDownload>,
    /// Sent alone, and answered ([`WorkerSlowLinkAnswer`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slow_link: Option<WorkerSlowLink>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu: Option<WorkerProbe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_heat: Option<WorkerGpuHeat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_power: Option<WorkerGpuPower>,
}

/// One transfer into the machine, all its streams together.
#[derive(Debug, Serialize)]
pub struct WorkerDownload {
    pub bytes: u64,
    pub seconds: f64,
}

/// A first download's stretch under the lease's [`WorkerLinkFloor`]: what the link carried over its seconds.
#[derive(Debug, Serialize)]
pub struct WorkerSlowLink {
    pub bytes: u64,
    pub seconds: f64,
}

/// The Hub's answer to a [`WorkerSlowLink`]: whether it is placing the rental on another host.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct WorkerSlowLinkAnswer {
    pub replacing: bool,
}

/// A fixed probe's wall time, the same work on every host.
#[derive(Debug, Serialize)]
pub struct WorkerProbe {
    pub probe: String,
    pub seconds: f64,
}

/// A loaded run's heat (cl-913): the share of its busy time a GPU was held back for heat (thermal or hardware slowdown), the
/// most of its GPUs', and that busy time.
#[derive(Debug, Serialize)]
pub struct WorkerGpuHeat {
    pub share: f32,
    pub seconds: f64,
}

/// A loaded run's GPU power limit (cl-1161): the limit the driver enforced and the card's default, in W, of the GPU held lowest
/// against its default, and the run's busy time.
#[derive(Debug, Serialize)]
pub struct WorkerGpuPower {
    pub power_cap_watts: u32,
    pub power_default_watts: u32,
    pub seconds: f64,
}

/// `GET /v1/models` answered: one page of matching models, and how many match.
#[derive(Debug, Deserialize)]
pub struct ModelSearch {
    #[serde(default, deserialize_with = "null_is_empty")]
    pub models: Vec<ModelSummary>,
    pub search: SearchMeta,
}

/// How many matched in all, beyond the page answered.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct SearchMeta {
    pub total: i64,
    /// Echoed by a Hub that applied authoritative model-role filtering.
    pub role: Option<String>,
}

pub use crate::calcifer::hub::{ModelExpert, ModelExpertPrompting, ModelExpertRecommended};

/// A model's row in a search, or the head of its card.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelSummary {
    pub org: String,
    pub name: String,
    pub family: Option<String>,
    /// Header-derived model role: model, lora or unknown. Absent on older Hubs.
    pub role: Option<String>,
    /// Canonical model kind from model representation v2.
    pub kind: Option<crate::model_ref::ModelKind>,
    pub created_at: String,
    /// The pinned upstream source (on a card).
    pub source: Option<String>,
    /// The org it credits (a root model) or is in (a mirror).
    pub author: Option<ModelAuthor>,
    /// What a LoRA's prompt uses, each entry one trigger kept whole (cl-971), and its recommended
    /// strength (on a card): what Calcifer runs a LoRA given without a strength at.
    #[serde(default, deserialize_with = "null_is_empty")]
    pub triggers: Vec<String>,
    pub strength: Option<f64>,
    /// Its labels, sorted: filled once from its source, then its owner's. `nsfw` marks one that makes sexual or nude images.
    #[serde(deserialize_with = "null_is_empty")]
    pub tags: Vec<String>,
    /// Optional structured expert knowledge (present on cards and `GET /v1/models?include=expert`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert: Option<ModelExpert>,
}

/// The org a model credits or is in, and whether its author has claimed it.
#[derive(Debug, Default, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelAuthor {
    pub org: String,
    /// The author's display name.
    pub name: String,
    /// True until the author claims the org.
    pub parked: bool,
    /// A parked org's line.
    pub reserved: Option<String>,
}

/// A model recorded as a mirror of `source`, and the author it credits.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ModelMirror {
    pub model: String,
    pub source: String,
    pub author: Option<ModelAuthor>,
    /// The source's handle, when it was new to the org (`site:handle`).
    pub added_handle: Option<String>,
}

/// An org as `PUT /v1/orgs/{org}` leaves it: its names, links, claim handles and models.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct OrgPage {
    pub name: String,
    pub display_name: String,
    #[serde(deserialize_with = "null_is_empty")]
    pub links: Vec<String>,
    #[serde(deserialize_with = "null_is_empty")]
    pub handles: Vec<OrgHandle>,
    pub parked: bool,
    pub reserved: Option<String>,
    #[serde(deserialize_with = "null_is_empty")]
    pub models: Vec<String>,
    #[serde(deserialize_with = "null_is_empty")]
    pub mirrors: Vec<String>,
    #[serde(deserialize_with = "null_is_empty")]
    pub admin_uploads: Vec<String>,
}

/// A claim handle: its site (hf, github or civitai) and the handle there.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct OrgHandle {
    pub site: String,
    pub handle: String,
}

/// A parked org's claim: claimed, or its code and where each handle posts it.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OrgClaim {
    pub org: String,
    pub claimed: bool,
    pub code: Option<String>,
    #[serde(deserialize_with = "null_is_empty")]
    pub proofs: Vec<OrgProof>,
    pub proven_by: Option<String>,
}

/// Where one handle posts the claim code, and what the last check of its page found.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct OrgProof {
    pub handle: String,
    pub r#where: String,
    pub checked: String,
}

/// `PATCH /v1/models/{org}/{name}`: each field given is set. `tags` replaces them; then `add_tags`, then `remove_tags`.
/// `expert` is tri-state: `None` omits it (leaves stored value unchanged), `Some(None)` sends explicit `null` to clear,
/// and `Some(Some(value))` stores the structured expert object.
#[derive(Debug, Default, Serialize)]
pub struct ModelUpdate {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub add_tags: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub remove_tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert: Option<Option<ModelExpert>>,
}

/// A model as an edit left it.
#[derive(Debug, Deserialize)]
pub struct ModelAnswer {
    pub model: ModelSummary,
    /// What the Hub clamped or cut (a display edit).
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// A model with its releases and, to its members, its checkpoints (`GET /v1/models/{org}/{name}`).
#[derive(Debug, Deserialize)]
pub struct ModelCard {
    pub model: ModelSummary,
    /// Newest first.
    #[serde(default, deserialize_with = "null_is_empty")]
    pub releases: Vec<ModelRelease>,
    /// Every checkpoint, newest first, to the model's members; empty to anyone else.
    #[serde(default, deserialize_with = "null_is_empty")]
    pub checkpoints: Vec<ModelCheckpoint>,
}

/// A published release of a model: each lane label's checkpoint.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ModelRelease {
    pub version: String,
    #[serde(default)]
    pub visibility: crate::model_ref::ReleaseVisibility,
    pub created_at: String,
    /// Published while its org was parked: not its author's.
    pub mirror: bool,
    /// Published by a platform admin where it is no member.
    pub by_admin: bool,
    #[serde(deserialize_with = "null_is_empty")]
    pub lanes: BTreeMap<String, ModelReleaseLane>,
    /// What publishing it should tell its publisher; it stands regardless.
    #[serde(deserialize_with = "null_is_empty")]
    pub warnings: Vec<String>,
}

/// One lane's checkpoint in a release: its tree, header, closure bytes and kinds.
#[derive(Debug, Deserialize)]
pub struct ModelReleaseLane {
    /// `sha256:<hex>`
    #[serde(default)]
    pub checkpoint: String,
    #[serde(default)]
    pub length: i64,
    pub header: ObjectRef,
    #[serde(default)]
    pub bytes: i64,
    #[serde(default, deserialize_with = "null_is_empty")]
    pub kinds: Vec<String>,
    #[serde(default)]
    pub provenance: Option<ModelLaneProvenance>,
}

/// One checkpoint of a model: its tree, lane, header and closure.
#[derive(Debug, Deserialize)]
pub struct ModelCheckpoint {
    /// `sha256:<hex>` of the checkpoint's tree.
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub length: i64,
    #[serde(default)]
    pub lane: String,
    pub header: ObjectRef,
    /// The checkpoint's whole closure.
    #[serde(default)]
    pub bytes: i64,
    /// Its header's schemes and dtypes (bf16, fp8.rowwise, …).
    #[serde(default, deserialize_with = "null_is_empty")]
    pub kinds: Vec<String>,
    /// The releases naming it; empty while private.
    #[serde(default, deserialize_with = "null_is_empty")]
    pub releases: Vec<String>,
    #[serde(default)]
    pub created_at: String,
    /// Uploaded by a platform admin where it is no member.
    #[serde(default)]
    pub by_admin: bool,
}

/// The recipe that wrote a checkpoint: its header's `metadata.provenance`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelLaneProvenance {
    pub package: String,
    pub release: String,
    pub recipe: String,
    /// The digest of the recipe's canonical plan.
    pub fingerprint: String,
    /// The header digest of the checkpoint it was written from.
    pub source: String,
    #[serde(deserialize_with = "null_is_empty")]
    pub plan: Map<String, Value>,
}

/// A stored object by its SHA-256 and length.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct ObjectRef {
    /// 64 lowercase hex.
    pub sha256: String,
    pub length: i64,
}

/// `GET /v1/packages` answered: the matching packages, and how many match.
#[derive(Debug, Deserialize)]
pub struct PackageSearch {
    #[serde(default, deserialize_with = "null_is_empty")]
    pub packages: Vec<PackageSummary>,
    pub search: SearchMeta,
}

/// A package's row in a search, or the head of its card.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct PackageSummary {
    pub org: String,
    pub name: String,
    pub created_at: String,
    /// Authoritative update time when the Hub provides it; not the creation date.
    pub updated_at: Option<String>,
    /// The newest committed release that is not yanked.
    pub latest_release: Option<String>,
}

/// A package and its releases (`GET /v1/packages/{org}/{name}`).
#[derive(Debug, Deserialize)]
pub struct PackageCard {
    pub package: PackageSummary,
    #[serde(default, deserialize_with = "null_is_empty")]
    pub releases: Vec<CatalogRelease>,
}

/// One of a package's releases: when it was cut and whether it is yanked.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct CatalogRelease {
    pub release: String,
    pub cut_at: Option<String>,
    pub yanked: Option<bool>,
    pub yanked_at: Option<String>,
}

/// The package `DELETE /v1/packages/{org}/{name}` deleted.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct PackageDeletion {
    /// `org/name`; the root's org is `_`.
    pub package: String,
}

/// Metadata describing a WebAssembly Component Model package artifact (`.wasm`) attached to a
/// release or install card.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct WasmArtifact {
    /// Lowercase 64-hex SHA-256 digest of `module.wasm`.
    pub sha256: String,
    /// Exact byte length of `module.wasm` (`<= 32 MiB`).
    pub length: u64,
    /// WIT contract version implemented by the component (e.g. `"cozy:package@0.3.0"`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub wit_version: String,
    /// Optional Hub download URL for `module.wasm` (empty when pushed directly via `PUT /v1/objects`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub url: String,
    /// Optional publisher signature JSON document.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<Value>,
    /// Whether this `.wasm` package bundles custom `.fatbin` / `.ptx` / `.metallib` GPU kernels
    /// requiring process-isolated execution (`cozy __cozy_wasm_gpu_worker`, `#4591`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub uses_custom_gpu_kernels: bool,
    /// Declared custom GPU kernel bundles shipped with this `.wasm` package.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_kernel_bundles: Vec<crate::custom_kernels::CustomKernelBundle>,
}

impl WasmArtifact {
    /// Fail-safe routing check: true whenever `uses_custom_gpu_kernels` is set OR any custom
    /// kernel bundle is declared.
    pub fn requires_isolated_gpu_worker(&self) -> bool {
        self.uses_custom_gpu_kernels || !self.custom_kernel_bundles.is_empty()
    }

    /// Validate custom GPU kernel manifest declarations and return the package's [`crate::custom_kernels::WasmTrustTier`].
    pub fn trust_tier(&self) -> Result<crate::custom_kernels::WasmTrustTier, String> {
        crate::custom_kernels::validate_custom_kernel_declaration(
            self.uses_custom_gpu_kernels,
            &self.custom_kernel_bundles,
        )
    }
}

/// The exact files of one release (`cozy.package/1`): its manifest, release files, and downloads.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct PackageInstallPlan {
    pub release: String,
    #[serde(deserialize_with = "null_is_empty")]
    pub downloads: Vec<PackageInstallFile>,
    /// Canonical `cozy.package/1` manifest when served directly by a `xs-247` Hub.
    #[serde(default)]
    pub manifest: Option<Value>,
    /// Legacy `package_interface` envelope (base64 JSON) for backward compatibility with older Hubs.
    pub package_interface: ExactDocument,
    /// Every file of the release, sorted by path: what `release_digest` is of (xs-196).
    #[serde(deserialize_with = "null_is_empty")]
    pub release_files: Vec<PackageReleaseFile>,
    /// Content-addressed media-typed blobs (`manifest.json`, optional `module.wasm`, optional kernels).
    #[serde(deserialize_with = "null_is_empty")]
    pub files: Vec<crate::package_manifest::ReleaseBlob>,
    /// Optional release digest served directly by `cozy.package/1` Hubs.
    #[serde(default)]
    pub release_digest: Option<String>,
    /// Optional `.wasm` package artifact descriptor for sandboxed `wasmtime` execution.
    pub wasm: Option<WasmArtifact>,
}

impl PackageInstallPlan {
    /// Resolve the `.wasm` artifact descriptor from this install plan.
    ///
    /// Reads `cozy.package/1` `files[]` first (`tensorhub#1726` `DownloadPlan`), matching
    /// `application/wasm` or `*.wasm`, then falls back to legacy `wasm` and `downloads[]`.
    pub fn resolved_wasm(&self, interface: &Value) -> Option<WasmArtifact> {
        let make_artifact = |digest: &str, length: u64, url: String| WasmArtifact {
            sha256: digest
                .trim()
                .strip_prefix("sha256:")
                .unwrap_or(digest.trim())
                .to_ascii_lowercase(),
            length,
            wit_version: interface
                .get("module")
                .and_then(|m| m.get("world"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            url,
            signature: None,
            uses_custom_gpu_kernels: crate::interface::uses_custom_gpu_kernels(interface),
            custom_kernel_bundles: crate::interface::Interface::parse(interface)
                .map(|i| i.custom_kernel_bundles)
                .unwrap_or_default(),
        };

        if let Some(blob) = self.files.iter().find(|f| {
            f.media_type == crate::package_manifest::MEDIA_TYPE_WASM
                || f.path == "module.wasm"
                || f.path.ends_with(".wasm")
        }) {
            return Some(make_artifact(
                &blob.digest,
                blob.length,
                blob.url.clone().unwrap_or_default(),
            ));
        }

        if let Some(wasm) = &self.wasm {
            return Some(wasm.clone());
        }

        self.downloads
            .iter()
            .find(|f| f.path == "module.wasm" || f.path.ends_with(".wasm"))
            .map(|f| {
                make_artifact(
                    &f.digest,
                    f.length.try_into().unwrap_or(0),
                    f.url.clone(),
                )
            })
    }

    /// Resolve the release's file list covered by `release_digest`: prefers `cozy.package/1`
    /// `files[]` when present, falling back to legacy `release_files[]`.
    pub fn resolved_release_files(&self) -> Vec<PackageReleaseFile> {
        if !self.files.is_empty() {
            return self
                .files
                .iter()
                .map(|f| PackageReleaseFile {
                    path: f.path.clone(),
                    digest: f.digest.clone(),
                    length: i64::try_from(f.length).unwrap_or(i64::MAX),
                })
                .collect();
        }
        self.release_files.clone()
    }
}

/// One file a committed package release holds: its release path, digest and length.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct PackageReleaseFile {
    pub path: String,
    pub digest: String,
    pub length: i64,
}

/// A package release's digest, as its Hub serves it on the release's card (xs-196): `sha256:` and the hex SHA-256 of one line
/// per file, in byte order of path, `<digest> <length> <bytes in path> <path>\n`. A published release never changes, so
/// neither does this.
pub fn release_digest(files: &[PackageReleaseFile]) -> String {
    use sha2::{Digest as _, Sha256};
    let mut sorted: Vec<&PackageReleaseFile> = files.iter().collect();
    sorted.sort_by(|a, b| a.path.as_bytes().cmp(b.path.as_bytes()));
    let mut hash = Sha256::new();
    for file in sorted {
        hash.update(format!("{} {} {} {}\n", file.digest, file.length, file.path.len(), file.path).as_bytes());
    }
    format!("sha256:{}", hex::encode(hash.finalize()))
}

/// One download of an install plan: its presigned URL, digest, release path and length.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct PackageInstallFile {
    pub url: String,
    pub digest: String,
    pub path: String,
    pub length: i64,
}

/// A release document's exact bytes.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ExactDocument {
    /// Standard base64.
    pub canonical_bytes: String,
}

/// One committed release: its manifest/interface, and what the package does in a line.
#[derive(Debug, Deserialize, Serialize)]
pub struct PackageRelease {
    pub release: PackageReleaseSummary,
    /// Canonical `cozy.package/1` manifest document when served by a `xs-247` Hub.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<Value>,
    #[serde(default)]
    pub package_interface: Value,
    #[serde(default)]
    pub summary: String,
    /// Content-addressed media-typed blobs carried by this release (`cozy.package/1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<crate::package_manifest::ReleaseBlob>,
    /// Its publisher's benchmarks (cl-1024) that a cozy before cl-1279 reads right: unbudgeted GPU rows, one lane a card and request;
    /// absent from a Hub before them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub benchmarks: Option<Vec<PackageBenchmark>>,
    /// Every one of them, each field whole: budgeted, every lane, CPU rows, memory (th-421). Absent from a Hub before them, where
    /// `benchmarks` is all there is. The Hub derives both from the one list a publication declares.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub benchmark_rows: Option<Vec<PackageBenchmark>>,
    /// Wasm artifact descriptor (`{url, sha256, length, wit_version, signature}`), when this release ships a `.wasm` module.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm: Option<Value>,
    /// Additional release artifacts (including `artifacts.wasm`), preserved across Hub card caching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<Value>,
    /// Optional monotonic card revision when declared at top level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// Optional RFC 3339 timestamp when declared at top level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

/// One of a release's benchmarks (cl-1024), as the Hub serves it and a publication declares it.
pub use crate::estimate::{Benchmark as PackageBenchmark, BenchmarkRanOn};

/// The release a card is of, by name.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct PackageReleaseSummary {
    pub release: String,
    /// Its files' digest (`release_digest`); empty from a Hub before xs-196.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub digest: String,
    /// Optional monotonic card revision for tie-breaking against an equal-version embedded card.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    /// RFC 3339 timestamp when the release was created on the Hub.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    /// RFC 3339 timestamp when the release was committed on the Hub.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub committed_at: Option<String>,
    /// Optional RFC 3339 timestamp when the release card was last updated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
    /// Wasm artifact descriptor when nested under `release.wasm`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm: Option<Value>,
}

/// One file a release declares before upload: its digest, length, release path, and optional media type.
#[derive(Debug, Serialize)]
pub struct PackageDeclaredFile {
    pub digest: String,
    pub length: i64,
    /// Release-relative path (`manifest.json`, `module.wasm`, `module.sigstore.json`, `kernels/...`).
    pub path: String,
    /// Media type for `cozy.package/1` content-addressed blobs (e.g. `application/vnd.cozy.package.manifest.v1+json`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
}

/// A declared release's upload grants, one per file, and the publication to finalize.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct PackageReleaseGrants {
    #[serde(deserialize_with = "null_is_empty")]
    pub files: Vec<PackageFileGrant>,
    pub publication_id: String,
}

/// One declared file's grant: already present, or where to upload it.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct PackageFileGrant {
    pub digest: String,
    pub path: String,
    /// The Hub already holds these bytes.
    pub present: bool,
    pub upload: Option<PresignedUpload>,
}

/// Where to PUT a file's bytes, and the headers the PUT must carry.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct PresignedUpload {
    pub url: String,
    #[serde(deserialize_with = "null_is_empty")]
    pub required_headers: BTreeMap<String, String>,
}

/// A yank or un-yank: `changed` false when the release already was.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct PackageYank {
    pub release: String,
    pub changed: bool,
    pub yanked_at: String,
}

/// A rental's product intent; a quote takes the same body.
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct RentalRequest {
    /// 1-32 lowercase letters, digits and hyphens, beginning with a letter.
    pub name: String,
    pub sku: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accelerator_count: Option<i64>,
    /// SHA-256 of the media token, 64 lowercase hex.
    pub media_token_sha256: String,
    /// The rental's FIPS 204 `ML-DSA-65` public key, unpadded base64url.
    pub creator_public_key: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container_disk_gb: Option<i64>,
    /// SSH into the machine as root with this key.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub development: Option<RentalDevelopment>,
    /// The price an hour agreed to: an order dearer than it rents nothing, and the refusal says the new price.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_usd_micros_per_hour: Option<i64>,
    /// Optional worker container image override (e.g. `"strassen-cu132-linux-x86"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// Optional portable regional volume ID (`Option #1` user-held volume key).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_id: Option<String>,
    /// Optional transient 512-bit user-held dm-crypt volume key (128 lowercase hex chars).
    /// Redacted in `Debug`, never logged, and never persisted to Calcifer's `state.db`.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_zeroizing_string")]
    pub user_volume_key_hex: Option<Zeroizing<String>>,
}

impl fmt::Debug for RentalRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RentalRequest")
            .field("name", &self.name)
            .field("sku", &self.sku)
            .field("provider", &self.provider)
            .field("accelerator_count", &self.accelerator_count)
            .field("media_token_sha256", &self.media_token_sha256)
            .field("creator_public_key", &self.creator_public_key)
            .field("container_disk_gb", &self.container_disk_gb)
            .field("development", &self.development)
            .field("max_usd_micros_per_hour", &self.max_usd_micros_per_hour)
            .field("image", &self.image)
            .field("volume_id", &self.volume_id)
            .field("user_volume_key_hex", &self.user_volume_key_hex.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

/// Optional body for `POST /v1/rentals/{id}/wake` carrying Option #1 portable volume credentials.
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct WakeRentalRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_id: Option<String>,
    /// Transient 512-bit user-held dm-crypt volume key (128 lowercase hex chars); redacted in `Debug`.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_zeroizing_string")]
    pub user_volume_key_hex: Option<Zeroizing<String>>,
}

impl fmt::Debug for WakeRentalRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WakeRentalRequest")
            .field("volume_id", &self.volume_id)
            .field("user_volume_key_hex", &self.user_volume_key_hex.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

/// The SSH key a development rental lets root log in with.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct RentalDevelopment {
    /// One OpenSSH public key line.
    pub ssh_public_key: String,
}

/// What a rental request costs an hour at the offer it would buy (`POST /v1/rental-quotes`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RentalQuote {
    /// The one price an hour, the machine with its disk and traffic: an order sends it back as its cap.
    #[serde(default)]
    pub price_usd_micros_per_hour: i64,
    #[serde(default)]
    pub container_disk_gb: i64,
    pub expected_price: RentalPriceEstimate,
    /// Where the quoted offer is: for an ask that named its provider, or an admin's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datacenter: Option<String>,
    /// True when the quoted offer supports Option #1 portable user-keyed regional volumes
    /// (absent / false on RunPod, Vast, and older Hubs).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub portable_volume_supported: bool,
    /// What reading the quoted request changed: a disk clamped, a name fixed.
    #[serde(default, deserialize_with = "null_is_empty", skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// The catalog: Calcifer answers it as the Hub does.
pub(crate) use crate::calcifer::{RentalPriceEstimate, RentalSku};

/// One product at one GPU count: sold here, buyable now, or why it is held (`GET /v1/rental-skus/{name}`).
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct RentalSkuStatus {
    pub known: bool,
    pub offered: bool,
    pub sku: Option<RentalSku>,
    pub last_seen_at: Option<String>,
    /// Why compatible stock is held back (cooldown, retry_in_progress).
    pub unavailable_reason: Option<String>,
    pub retry_after: Option<String>,
    /// Why the offer that frees first is held: no_capacity or failed_boot; absent from an older Hub.
    pub held_for: Option<String>,
}

/// The caller's rentals (`GET /v1/rentals`).
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct RentalListing {
    #[serde(deserialize_with = "null_is_empty")]
    pub rentals: Vec<Rental>,
}

/// One rental as its Hub answers it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Rental {
    pub rental_id: String,
    pub name: String,
    pub state: String,
    /// The product asked for.
    pub sku: Option<String>,
    /// The card asked for.
    pub requested_accelerator_model: String,
    pub accelerator_count: i64,
    pub provider: Option<String>,
    /// Where its latest attempt was bought, and that its pod mounted the datacenter's NFS drive:
    /// an admin's read, or a renter's who named the provider.
    pub datacenter: Option<String>,
    pub nfs_drive: bool,
    pub machine_name: Option<String>,
    pub worker_id: Option<String>,
    pub worker_address: Option<String>,
    /// `host:port` of its sshd, for a rental asked with an SSH key.
    pub ssh_address: Option<String>,
    /// It was asked with an SSH key: root logs in with it once it is ready.
    pub development: bool,
    pub cert_pem: Option<String>,
    pub base_worker_image_digest: String,
    /// Its one price an hour, never above the cap its order sent.
    pub hourly_rate_usd_micros: i64,
    pub spend_usd_micros: i64,
    pub spend_basis: String,
    /// What the provider billed Tensorhub for it, on the basis `provider_billed` or `estimate`:
    /// an operator's read only.
    pub provider_cost_usd_micros: Option<i64>,
    pub provider_cost_basis: Option<String>,
    pub container_disk_gb: i64,
    /// Optional portable regional volume ID attached to this rental (non-secret).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_id: Option<String>,
    pub created_at: String,
    pub ended_at: Option<String>,
    pub release_cause: Option<String>,
    pub detail: Option<String>,
    pub failure: Option<RentalFailure>,
    /// The rental runs off the continent its request came from.
    pub placement_note: Option<String>,
    pub unreachable_since: Option<String>,
    pub boot: Option<RentalBoot>,
}

/// What went wrong with the rental, by the Hub's code (`readiness.provider_lost`, …).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RentalFailure {
    pub code: String,
}

/// The current attempt's boot, while its pod is created and booted.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RentalBoot {
    pub attempt: u32,
    pub state: String,
    pub started_at: Option<String>,
    pub phase: Option<String>,
    pub activity: Option<String>,
    pub last_progress_at: Option<String>,
    pub observed_at: String,
    pub replanned_from: Option<ReplannedBoot>,
    pub pull: Option<RentalPull>,
    /// When its Hub expects it to serve, by its provider and card's recent boots from the phase it is in; none without them.
    pub expected_ready_at: Option<String>,
    /// How many boots that stands on.
    pub expected_samples: Option<u32>,
}

/// Runs reported to the Hub (`POST /v1/run-reports`, cl-1006): sent with no credential, under the random install ID this cozy made,
/// for troubleshooting and usage.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RunReports {
    pub install: String,
    pub runs: Vec<RunReport>,
}

/// One run: what ran, on what, how big, how long and how it failed. Never its inputs, outputs, names, paths, keys or messages.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct RunReport {
    /// `org/package/function`
    pub function: String,
    pub release: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub lane: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ReportedModel>,
    pub software: ReportedSoftware,
    /// `os/arch`
    #[serde(skip_serializing_if = "String::is_empty")]
    pub os: String,
    /// Distribution and kernel major.minor: `Ubuntu 24.04 (6.8)`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub os_release: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_memory_gib: Option<u32>,
    /// None: it ran on no GPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<ReportedGpu>,
    /// The GPUs it ran on.
    pub width: u32,
    pub size: ReportedSize,
    pub timing: ReportedTiming,
    /// The kernels it served, by name.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub kernels: Vec<String>,
    /// `succeeded`, `failed` or `canceled`.
    pub outcome: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub error_code: String,
    #[serde(skip_serializing_if = "ReportedFailure::is_empty")]
    pub failure: ReportedFailure,
    /// Its warnings' codes (`slow_run`, `gpu_throttled`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Far over what its function takes there (`slow_run`).
    pub slow: bool,
}

/// A model slot the run loaded: its Hub model and release, lane and precision, and the LoRAs on it (`org/name@release`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ReportedModel {
    pub slot: String,
    pub model: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub release: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub lane: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub precision: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub adapters: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ReportedSoftware {
    #[serde(skip_serializing_if = "String::is_empty")]
    pub cozy: String,
    /// External TensorHub `/v1/reports` JSON key (kept on the wire until Hub renames `ReportedSoftware`).
    #[serde(rename = "tensord", skip_serializing_if = "String::is_empty")]
    pub engine: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub runtime: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub tensorfs: String,
}

/// The machine's GPUs: as their driver names them, how many, each one's memory and the cap the machine keeps it to.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ReportedGpu {
    pub name: String,
    pub count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_gib: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit_gib: Option<u32>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub driver: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub family: String,
}

/// What the run made, in whichever measures its request has.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ReportedSize {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub megapixels: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frames: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u64>,
    /// Media duration asked.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    /// References given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refs: Option<u64>,
}

/// How long it took: its callable in all, before its first stage, its models' load onto the GPUs, its steps.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ReportedTiming {
    pub total_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lead_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step1_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steady_ms: Option<f64>,
    /// Its models were held and built before it started.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warm: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_vram_gib: Option<f64>,
}

/// How it failed: out of the GPU's memory (`device`) or the host's (`host`), and the stage it was in.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ReportedFailure {
    #[serde(skip_serializing_if = "String::is_empty")]
    pub oom: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub stage: String,
}

impl ReportedFailure {
    pub fn is_empty(&self) -> bool {
        self.oom.is_empty() && self.stage.is_empty()
    }
}

/// How many runs of a report the Hub kept.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct RunReportsKept {
    pub kept: u32,
}

/// The image pull as the provider's boot log measured it: the layers in flight, not the image.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RentalPull {
    pub observable: bool,
    pub layers_observed: i64,
    pub layers_complete: i64,
    pub download_bytes: i64,
    pub download_total_bytes: i64,
    pub download_bytes_per_second: Option<f64>,
    pub extract_bytes: i64,
    pub extract_total_bytes: i64,
    pub extract_bytes_per_second: Option<f64>,
    /// A lower bound for the layers it has seen, never when the rental is ready.
    pub remaining_seconds: Option<f64>,
}

/// The failed attempt a rental's current one replaced.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ReplannedBoot {
    pub attempt: u32,
    pub ended_at: String,
    pub failure_code: String,
}

/// One model or LoRA returned by Calcifer `GET /v1/discover`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiscoverModel {
    pub org: String,
    pub name: String,
    pub model: String,
    pub kind: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub family: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub lineage: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub summary: String,
    #[serde(deserialize_with = "null_is_empty", skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    #[serde(deserialize_with = "null_is_empty", skip_serializing_if = "Vec::is_empty")]
    pub styles: Vec<String>,
    #[serde(deserialize_with = "null_is_empty", skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(deserialize_with = "null_is_empty", skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub private: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert: Option<ModelExpert>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub created_at: String,
}

/// `GET /v1/discover` response (served locally by Calcifer from its synced catalog).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiscoverResponse {
    #[serde(skip_serializing_if = "String::is_empty")]
    pub source: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub hub: String,
    #[serde(deserialize_with = "null_is_empty")]
    pub models: Vec<DiscoverModel>,
    pub total: u32,
    pub limit: u32,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub query: String,
    #[serde(deserialize_with = "null_is_empty", skip_serializing_if = "Vec::is_empty")]
    pub guides: Vec<crate::guides::LineageGuide>,
}

#[cfg(test)]
mod model_representation_tests {
    use super::*;

    #[test]
    fn canonical_cards_preserve_checkpoint_identity() {
        let card = serde_json::json!({
            "model": {"org": "author", "name": "adapter", "kind": "lora"},
            "releases": [{"version": "1.0", "visibility": "private", "lanes": {"bf16": {
                "checkpoint": "sha256:abc", "header": {"sha256": "def", "length": 12}
            }}}],
            "checkpoints": [{"id": "sha256:abc", "lane": "bf16", "header": {"sha256": "def", "length": 12}}]
        });
        let parsed: ModelCard = serde_json::from_value(card).unwrap();
        assert_eq!(parsed.model.kind, Some(crate::model_ref::ModelKind::Lora));
        assert_eq!(parsed.checkpoints[0].id, "sha256:abc");
        assert_eq!(parsed.releases[0].visibility, crate::model_ref::ReleaseVisibility::Private);
        assert_eq!(parsed.releases[0].lanes["bf16"].checkpoint, "sha256:abc");
    }

    #[test]
    fn software_deserializes_v1_skew_fields_and_defaults_missing_or_null() {
        let full = serde_json::json!({
            "protocol_version": 1,
            "min_cozy": "0.1.0",
            "cozy": "0.1.0",
            "strassen": "strassen-v0.1.0",
            "executor_backend": "strassen",
            "pinned": true,
            "capabilities": ["remote_build", "strassen_hotswap"],
        });
        let parsed: Software = serde_json::from_value(full).unwrap();
        assert_eq!(parsed.protocol_version, 1);
        assert_eq!(parsed.min_cozy, "0.1.0");
        assert_eq!(parsed.cozy, "0.1.0");
        assert_eq!(parsed.executor_backend, "strassen");
        assert!(parsed.pinned);
        assert_eq!(parsed.capabilities, vec!["remote_build", "strassen_hotswap"]);

        // Missing or null optional/list fields default cleanly; retired fields (`runtime`,
        // `tensorfs`, `strassen`) are ignored.
        let minimal = serde_json::json!({
            "runtime": "0.49.0",
            "tensorfs": "0.29.0",
            "min_cozy": null,
            "cozy": null,
            "strassen": null,
            "executor_backend": null,
            "capabilities": null,
        });
        let fallback: Software = serde_json::from_value(minimal).unwrap();
        assert_eq!(fallback.protocol_version, 0);
        assert!(fallback.min_cozy.is_empty());
        assert!(fallback.cozy.is_empty());
        assert!(fallback.executor_backend.is_empty());
        assert!(fallback.capabilities.is_empty());
        assert!(!fallback.pinned);
    }

    #[test]
    fn rental_request_image_serde_is_wire_backward_compatible() {
        let base = RentalRequest {
            name: "rent-00112233".into(),
            sku: "rtx-5090".into(),
            ..Default::default()
        };
        let wire_none = serde_json::to_value(&base).unwrap();
        assert!(wire_none.get("image").is_none());
        let parsed_none: RentalRequest = serde_json::from_value(wire_none).unwrap();
        assert_eq!(parsed_none.image, None);

        let with_image = RentalRequest {
            image: Some("strassen-cu132-linux-x86".into()),
            ..base
        };
        let wire_some = serde_json::to_value(&with_image).unwrap();
        assert_eq!(wire_some["image"], "strassen-cu132-linux-x86");
        let parsed_some: RentalRequest = serde_json::from_value(wire_some).unwrap();
        assert_eq!(parsed_some.image.as_deref(), Some("strassen-cu132-linux-x86"));
    }

    #[test]
    fn rental_request_and_wake_volume_key_serde_backward_compat_and_redacted_debug() {
        let base = RentalRequest {
            name: "rent-00112233".into(),
            sku: "rtx-pro-6000-frac-std".into(),
            ..Default::default()
        };
        let wire_none = serde_json::to_value(&base).unwrap();
        assert!(wire_none.get("volume_id").is_none());
        assert!(wire_none.get("user_volume_key_hex").is_none());

        let secret = format!("{}{}", "ab".repeat(32), "cd".repeat(32));
        let with_vol = RentalRequest {
            volume_id: Some("vol-0123456789abcdef".into()),
            user_volume_key_hex: Some(Zeroizing::new(secret.clone())),
            ..base
        };
        let dbg = format!("{with_vol:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains(&secret[..16]), "RentalRequest Debug leaked key!");

        let wire_some = serde_json::to_value(&with_vol).unwrap();
        assert_eq!(wire_some["volume_id"], "vol-0123456789abcdef");
        assert_eq!(wire_some["user_volume_key_hex"], secret);
        let parsed: RentalRequest = serde_json::from_value(wire_some).unwrap();
        assert_eq!(parsed.volume_id.as_deref(), Some("vol-0123456789abcdef"));
        assert_eq!(parsed.user_volume_key_hex.as_deref().map(String::as_str), Some(secret.as_str()));

        let wake_empty = WakeRentalRequest::default();
        assert_eq!(serde_json::to_value(&wake_empty).unwrap(), serde_json::json!({}));

        let wake = WakeRentalRequest {
            volume_id: Some("vol-0123456789abcdef".into()),
            user_volume_key_hex: Some(Zeroizing::new(secret.clone())),
        };
        let wake_dbg = format!("{wake:?}");
        assert!(wake_dbg.contains("[REDACTED]"));
        assert!(!wake_dbg.contains(&secret[..16]), "WakeRentalRequest Debug leaked key!");
        let wake_wire = serde_json::to_value(&wake).unwrap();
        assert_eq!(wake_wire["volume_id"], "vol-0123456789abcdef");
        assert_eq!(wake_wire["user_volume_key_hex"], secret);

        // Older Hubs omit `portable_volume_supported`, which defaults to false.
        let old_quote: RentalQuote = serde_json::from_value(serde_json::json!({
            "price_usd_micros_per_hour": 1_000_000,
            "container_disk_gb": 50,
            "expected_price": {}
        }))
        .unwrap();
        assert!(!old_quote.portable_volume_supported);

        let portable_quote: RentalQuote = serde_json::from_value(serde_json::json!({
            "price_usd_micros_per_hour": 1_000_000,
            "container_disk_gb": 50,
            "expected_price": {},
            "portable_volume_supported": true
        }))
        .unwrap();
        assert!(portable_quote.portable_volume_supported);
    }

    #[test]
    fn model_expert_round_trip_and_lenient_deserialization() {
        let expert = ModelExpert {
            summary: Some("Anime SDXL checkpoint tuned for crisp cel shading".into()),
            capabilities: vec!["t2i".into(), "i2i".into()],
            styles: vec!["anime".into(), "illustration".into()],
            prompting: Some(ModelExpertPrompting {
                dialect: Some("illustrious".into()),
                rules: Some("Lead with quality tags then concise Danbooru tags.".into()),
                supports_negative_prompt: Some(true),
                default_negative_prompt: Some("worst quality, low quality, blurry".into()),
                avoid: vec!["verbose prose".into(), "8k buzzwords".into()],
            }),
            recommended: Some(ModelExpertRecommended {
                cfg: Some(6.5),
                steps: Some(28),
                megapixels: Some(1.0),
                aspect_ratios: vec!["3:4".into(), "1:1".into()],
            }),
        };
        let wire = serde_json::to_value(&expert).unwrap();
        let parsed: ModelExpert = serde_json::from_value(wire).unwrap();
        assert_eq!(parsed, expert);

        // Lenient forward-compatible parsing: unknown fields ignored, null lists become empty.
        let lenient: ModelSummary = serde_json::from_value(serde_json::json!({
            "org": "crody",
            "name": "nova-anime-xl",
            "triggers": ["cel_style"],
            "strength": 0.85,
            "expert": {
                "summary": "Cel-shaded anime",
                "capabilities": null,
                "styles": ["anime"],
                "future_field": true,
                "prompting": {
                    "dialect": "illustrious",
                    "avoid": null,
                    "unknown_nested": 42
                },
                "recommended": {
                    "steps": 24,
                    "aspect_ratios": null
                }
            }
        }))
        .unwrap();
        assert_eq!(lenient.triggers, vec!["cel_style"]);
        assert_eq!(lenient.strength, Some(0.85));
        let exp = lenient.expert.expect("expert present");
        assert_eq!(exp.summary.as_deref(), Some("Cel-shaded anime"));
        assert!(exp.capabilities.is_empty());
        assert_eq!(exp.styles, vec!["anime"]);
        assert_eq!(
            exp.prompting.as_ref().and_then(|p| p.dialect.as_deref()),
            Some("illustrious")
        );
        assert!(exp.prompting.as_ref().unwrap().avoid.is_empty());
        assert_eq!(exp.recommended.as_ref().and_then(|r| r.steps), Some(24));
        assert!(exp.recommended.as_ref().unwrap().aspect_ratios.is_empty());
    }

    #[test]
    fn model_update_and_edit_expert_tristate_omitted_null_and_object() {
        // 1. Omitted (`None`): key absent on wire.
        let omitted = ModelUpdate::default();
        let wire_omitted = serde_json::to_value(&omitted).unwrap();
        assert!(wire_omitted.get("expert").is_none());

        // 2. Explicit clear (`Some(None)`): `"expert": null`.
        let cleared = ModelUpdate {
            expert: Some(None),
            ..Default::default()
        };
        let wire_cleared = serde_json::to_value(&cleared).unwrap();
        assert!(wire_cleared.get("expert").is_some());
        assert!(wire_cleared["expert"].is_null());

        // 3. Object (`Some(Some(val))`): serialized structured object.
        let exp = ModelExpert {
            summary: Some("Studio portrait model".into()),
            capabilities: vec!["t2i".into()],
            ..Default::default()
        };
        let set = ModelUpdate {
            expert: Some(Some(exp.clone())),
            ..Default::default()
        };
        let wire_set = serde_json::to_value(&set).unwrap();
        assert_eq!(wire_set["expert"]["summary"], "Studio portrait model");

        // Calcifer ModelEdit tri-state deserialization matches all 3 states.
        let edit_omitted: crate::calcifer::hub::ModelEdit =
            serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(edit_omitted.expert, None);

        let edit_null: crate::calcifer::hub::ModelEdit =
            serde_json::from_value(serde_json::json!({"expert": null})).unwrap();
        assert_eq!(edit_null.expert, Some(None));

        let edit_obj: crate::calcifer::hub::ModelEdit =
            serde_json::from_value(serde_json::json!({"expert": {"summary": "Studio portrait model", "capabilities": ["t2i"]}}))
                .unwrap();
        assert_eq!(edit_obj.expert, Some(Some(exp)));
    }

    #[test]
    fn discover_response_deserializes_leniently() {
        let discover: DiscoverResponse = serde_json::from_value(serde_json::json!({
            "models": [{
                "org": "kungfu",
                "name": "wushu-action",
                "model": "kungfu/wushu-action",
                "kind": "lora",
                "family": "sdxl",
                "lineage": "sdxl:pony-v6",
                "tags": ["wushu", "action"],
                "triggers": ["wushu_pose"],
                "strength": 0.8,
                "capabilities": null,
                "styles": null
            }],
            "total": 1,
            "limit": 20,
            "query": "wushu action"
        }))
        .unwrap();
        assert_eq!(discover.models.len(), 1);
        assert_eq!(discover.models[0].kind, "lora");
        assert_eq!(discover.models[0].triggers, vec!["wushu_pose"]);
        assert!(discover.models[0].capabilities.is_empty());
    }
}
