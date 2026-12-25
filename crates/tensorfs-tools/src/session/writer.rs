use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::failure::{fail, Failure, Kind, Result};
use crate::format::{ClassRef, Config, Dtype, Encoding, ObjectRef, Tree, Value};
use crate::store::Store;
use crate::writer::{self as native, Data};

use super::{from_native, io_failure, Checkpoint, Client, Component, Download, Endpoint, Ref, TokenProvider};

/// Input for an explicitly encoded tensor, exposed by the public raw namespace.
pub struct PartData<'a> {
    pub role: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub data: &'a mut dyn Read,
}

/// Options for `Client::writer`: a complete checkpoint file `dest` or a `model_id` checkpoint, a base, a resume key.
#[derive(Default)]
pub struct WriterOptions<'a> {
    pub dest: Option<&'a Path>,
    pub base: Option<&'a Checkpoint>,
    pub resume: Option<&'a str>,
    pub model_id: Option<&'a str>,
    /// The lane of a `model_id` checkpoint.
    pub lane: Option<&'a str>,
    pub endpoint: Option<&'a str>,
    pub token: Option<Arc<dyn TokenProvider>>,
}

#[derive(Clone)]
struct Context {
    store: Store,
    base: Option<Checkpoint>,
    dest: Option<PathBuf>,
    lane: String,
    model_id: Option<String>,
    endpoint: Option<String>,
}

struct State {
    native: Option<native::Writer>,
    committing: bool,
    committed: Option<Checkpoint>,
    declared: BTreeSet<String>,
}

/// The native writer owns all progress roots. The finalizer retains them until its flush ends.
pub struct Writer {
    state: Arc<Mutex<State>>,
    context: Context,
}

/// One component of a `Writer`: put, copy and order its tensors, and add its assets.
pub struct ComponentWriter<'a> {
    writer: &'a mut Writer,
    name: String,
    group_id: Option<u32>,
}

fn from_writer(error: crate::store::Error) -> Failure {
    if let crate::store::Error::Io { source, .. } = &error {
        if let Some(error) = source
            .get_ref()
            .and_then(|e| e.downcast_ref::<crate::err::Refusal>())
        {
            return from_native(error.clone());
        }
    }
    error.into()
}

/// Open a session [`Writer`] against `client`'s store (or streaming upload endpoint).
pub fn open_writer(client: &Client, options: WriterOptions<'_>) -> Result<Writer> {
    if options.dest.is_some() && options.model_id.is_some() {
        return fail(
            Kind::Invalid,
            "a Writer names a checkpoint file or a named model",
        );
    }
    let lane = match (options.lane, options.model_id) {
        (Some(lane), Some(_)) => lane.to_owned(),
        (None, Some(_)) => return fail(Kind::Invalid, "a model_id checkpoint names its lane"),
        (Some(_), None) => return fail(Kind::Invalid, "a lane labels a checkpoint of a model_id upload; it needs model_id"),
        (None, None) => String::new(),
    };
    let store = client.store().clone();
    let declared = options
        .base
        .map(|base| {
            base.components()
                .iter()
                .map(|c| c.name().to_owned())
                .collect()
        })
        .unwrap_or_default();
    let base = options.base.map(Checkpoint::stored);
    let dest = options
        .dest
        .map(std::path::absolute)
        .transpose()
        .map_err(|e| io_failure("writer destination", e))?;
    let mut destination_endpoint = None;
    let raw = if let Some(model_id) = options.model_id {
        let reference: Ref = model_id.parse()?;
        if reference.model_id.starts_with("sha256:") || reference.release.is_some() {
            return fail(Kind::Invalid, "Writer model_id names a model, without a release");
        }
        let endpoint = if model_id.starts_with("local/") {
            client.local_publish_endpoint()?
        } else {
            let mut config = client.config().clone();
            if let Some(token) = options.token {
                config.token = Some(token);
            }
            Endpoint::with_config(options.endpoint.unwrap_or(&config.endpoint), &config)?
        };
        let endpoint_inner = endpoint.inner_arc();
        if !model_id.starts_with("local/") {
            destination_endpoint = Some(endpoint_inner.url().to_owned());
        }
        let runtime = tokio::runtime::Handle::try_current().map_err(|_| Failure {
            kind: Kind::Unsupported,
            detail: "a streaming Writer needs the caller's active Tokio runtime".into(),
        })?;
        let stream = Arc::new(crate::fetch::Stream::new(endpoint_inner, runtime));
        crate::streaming_writer(&store, stream, model_id, &lane, base, options.resume).map_err(from_writer)?
    } else {
        crate::writer_for_store(&store, base, options.resume).map_err(from_writer)?
    };
    Ok(Writer {
        state: Arc::new(Mutex::new(State {
            native: Some(raw),
            committing: false,
            committed: None,
            declared,
        })),
        context: Context {
            store,
            base: options.base.cloned(),
            dest,
            lane,
            model_id: options.model_id.map(str::to_owned),
            endpoint: destination_endpoint,
        },
    })
}

impl Context {
    fn checkpoint(
        &self,
        header: &ObjectRef,
        files: &std::collections::BTreeMap<String, ObjectRef>,
        published: Option<&ObjectRef>,
    ) -> Result<Checkpoint> {
        // First acquire the native header owner, then build its model context.
        let raw = self.store.checkpoint(header)?;
        if self.dest.is_some() {
            // A literal checkpoint contains run data only. Its returned handle has the same
            // metadata as reopening that file, without inventing a model context.
            return Checkpoint::from_managed(
                raw,
                None,
                None,
                Vec::new(),
                self.store.clone(),
            );
        }
        // A published checkpoint, else the writer's own, unlabelled.
        let tree = match published {
            Some(commit) => commit.clone(),
            None => self.store.put_tree(&Tree::of("", header.clone(), files)?)?,
        };
        if self.store.tree(&tree)?.header()?.1 != header {
            return fail(Kind::Integrity, "the checkpoint does not name this writer's header");
        }
        let named = published.and(self.model_id.as_ref()).map(|name| Ref {
            model_id: name.clone(),
            release: None,
            lane: Some(self.lane.clone()),
            endpoint: self.endpoint.clone(),
        });
        let extra = std::iter::once(tree.clone())
            .chain(files.values().cloned())
            .collect();
        let checkpoint = Checkpoint::from_managed(
            raw,
            named,
            Some(tree.clone()),
            extra,
            self.store.clone(),
        )?;
        // The tree is a use of its own: a failed upload stays retryable for the TTL.
        self.store.used(&tree.sha256, std::iter::once(&tree).chain(files.values()))?;
        Ok(checkpoint)
    }

    /// Publish a standalone checkpoint; the live handle holds its CAS objects during export.
    fn publish_file(&self, checkpoint: &Checkpoint) -> Result<()> {
        if let Some(dest) = &self.dest {
            checkpoint.write_file(dest)?;
        }
        Ok(())
    }
}

impl Writer {
    pub(super) fn base_id(&self) -> Option<&ObjectRef> {
        self.context.base.as_ref().map(Checkpoint::id)
    }

    pub(super) fn bind_quantization(&mut self, identity: &str, selected: &[(String, String)]) -> Result<()> {
        self.with(|raw| raw.bind_quantization(identity, selected).map_err(from_writer))
    }

    pub(super) fn bind_normalization(&mut self, identity: &str, selected: &[(String, String)]) -> Result<()> {
        self.with(|raw| raw.bind_normalization(identity, selected).map_err(from_writer))
    }

    pub(super) fn scratch(&mut self) -> Result<crate::writer::Scratch> {
        self.with(|raw| raw.scratch().map_err(from_writer))
    }

    fn with<T>(&mut self, change: impl FnOnce(&mut native::Writer) -> Result<T>) -> Result<T> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match state.native.as_mut() {
            Some(raw) => change(raw),
            None => fail(
                if state.committing {
                    Kind::Conflict
                } else {
                    Kind::Invalid
                },
                "the Writer is committing or already closed",
            ),
        }
    }

    pub fn pipeline(&mut self, class: ClassRef, config: Config) -> Result<()> {
        self.with(|raw| {
            raw.pipeline(class, config);
            Ok(())
        })
    }
    /// Declares component `name`; a new one's architecture is [`ComponentWriter::set_arch`]'s. `config_file` names the file its config exports as
    /// (`scheduler_config.json`); `None` keeps a reopened or base component's, else `config.json`.
    pub fn component(
        &mut self,
        name: &str,
        class: ClassRef,
        config: Config,
        config_file: Option<&str>,
    ) -> Result<ComponentWriter<'_>> {
        self.with(|raw| {
            raw.component(name, class, config, config_file)
                .map(drop)
                .map_err(from_writer)
        })?;
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .declared
            .insert(name.to_owned());
        Ok(ComponentWriter {
            writer: self,
            name: name.to_owned(),
            group_id: None,
        })
    }
    /// Reopen a declared logical component without changing its class or config.
    pub fn component_writer(&mut self, name: &str) -> Result<ComponentWriter<'_>> {
        {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.native.is_none() {
                return fail(Kind::Conflict, "the Writer is committing or already closed");
            }
            if !state.declared.contains(name) {
                return fail(Kind::NotFound, format!("no declared component {name:?}"));
            }
        }
        Ok(ComponentWriter {
            writer: self,
            name: name.to_owned(),
            group_id: None,
        })
    }
    pub fn set_metadata(&mut self, key: &str, value: Value) -> Result<()> {
        self.with(|raw| {
            raw.set_metadata(key, value);
            Ok(())
        })
    }
    pub fn has(&self, component: &str, key: &str) -> Result<bool> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match &state.native {
            Some(raw) => Ok(raw.has(component, key)),
            None => fail(
                if state.committing {
                    Kind::Conflict
                } else {
                    Kind::Invalid
                },
                "the Writer is committing or already closed",
            ),
        }
    }

    /// Sealing/final publication is a transaction. Its owned worker keeps the result available
    /// through committed(), even if a caller drops the awaiting future before it settles.
    pub async fn commit(&mut self) -> Result<Checkpoint> {
        if let Some(base) = self.context.base.clone() {
            let carried = self.with(|raw| raw.carried().map_err(from_writer))?;
            base.fetch_objects_exact(&carried, &Download::default()).await?;
        }
        let raw = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(raw) = state.native.take() else {
                return fail(
                    if state.committing {
                        Kind::Conflict
                    } else {
                        Kind::Invalid
                    },
                    "the Writer is committing or already closed",
                );
            };
            state.committing = true;
            raw
        };
        let (state, context) = (Arc::clone(&self.state), self.context.clone());
        let result = tokio::task::spawn_blocking(move || {
            let mut raw = raw;
            let result = raw.commit().map_err(from_writer);
            let local = raw
                .committed()
                .map(|header| context.checkpoint(header, raw.repo_files(), raw.published()))
                .transpose();
            let publication = match (&result, &local) {
                (Ok(_), Ok(Some(checkpoint))) => context.publish_file(checkpoint),
                _ => Ok(()),
            };
            let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
            state.committing = false;
            if let Ok(Some(checkpoint)) = &local {
                state.committed = Some(checkpoint.clone());
            }
            if result.is_err() {
                state.native = Some(raw);
            }
            result?;
            publication?;
            local?.ok_or_else(|| Failure {
                kind: Kind::Integrity,
                detail: "Writer sealed no local checkpoint".into(),
            })
        })
        .await;
        match result {
            Ok(result) => result,
            Err(error) => {
                self.state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .committing = false;
                fail(Kind::Io, format!("Writer finalizer failed: {error}"))
            }
        }
    }

    pub fn committed(&self) -> Option<Checkpoint> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .committed
            .clone()
    }

    pub fn abandon(self) -> Result<()> {
        let raw = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.committing {
                return fail(
                    Kind::Conflict,
                    "cannot abandon a commit that is already sealing",
                );
            }
            state.native.take()
        };
        // No Context owns a Stream: dropping this final native writer aborts its queued tasks.
        if let Some(raw) = raw {
            raw.abandon();
        }
        Ok(())
    }
}

impl ComponentWriter<'_> {
    /// Its architecture (`cozy.minimax_h3.dit/1`, `alice/my_dit/1`); a commit needs each component's.
    pub fn set_arch(&mut self, arch: &str) -> Result<()> {
        self.writer.with(|raw| raw.get(&self.name).set_arch(arch).map_err(from_writer))
    }

    /// Force a component-local packing group for puts and copies on this handle.
    /// Without an override, replacements and copies inherit existing metadata.
    pub fn with_group_id(mut self, id: u32) -> Self {
        self.group_id = Some(id);
        self
    }

    pub fn put(
        &mut self,
        key: &str,
        dtype: Dtype,
        shape: &[u64],
        data: &mut dyn Read,
    ) -> Result<()> {
        self.writer.with(|raw| {
            raw.get(&self.name)
                .with_group_id(self.group_id)
                .put(key, &dtype, shape, Data::Plain(data))
                .map_err(from_writer)
        })
    }
    pub fn put_encoded(
        &mut self,
        key: &str,
        dtype: Dtype,
        shape: &[u64],
        encoding: Encoding,
        parts: Vec<PartData<'_>>,
    ) -> Result<()> {
        let parts = parts
            .into_iter()
            .map(|p| native::PartData {
                role: p.role,
                dtype: p.dtype,
                shape: p.shape,
                data: p.data,
            })
            .collect();
        self.writer.with(|raw| {
            raw.get(&self.name)
                .with_group_id(self.group_id)
                .put(key, &dtype, shape, Data::Encoded { encoding, parts })
                .map_err(from_writer)
        })
    }
    pub fn copy(&mut self, key: &str, source: &Component, as_key: Option<&str>) -> Result<()> {
        self.writer.with(|raw| {
            raw.get(&self.name)
                .with_group_id(self.group_id)
                .copy_as(as_key.unwrap_or(key), source.stored(), source.name(), key)
                .map_err(from_writer)
        })
    }
    pub fn asset(&mut self, name: &str, data: &[u8]) -> Result<()> {
        self.writer
            .with(|raw| raw.get(&self.name).asset(name, data).map_err(from_writer))
    }
    pub fn order(&mut self, keys: &[String]) -> Result<()> {
        let keys = keys.iter().map(String::as_str).collect::<Vec<_>>();
        self.writer.with(|raw| {
            raw.get(&self.name).set_order(&keys);
            Ok(())
        })
    }
    pub fn has(&self, key: &str) -> Result<bool> {
        self.writer.has(&self.name, key)
    }
}
