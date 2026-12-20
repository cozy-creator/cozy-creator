#![cfg(feature = "net")]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tensorfs::fetch::{
    bearer as fetch_bearer, declare_local, Client as FetchClient, Config as FetchConfig, Endpoint,
    Fetcher, Location, Origin, SourcePolicy, Want, Wanted,
};
use tensorfs::format::{
    Body, ClassRef, Component, Dtype, Header, Location as DataLocation, ObjectRef, Tensor,
};
use tensorfs::{bearer, Client, Config, LoadOutcome, LoadPlan, LoadPolicy, Selection};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn header_with_chunk(chunk: ObjectRef) -> Vec<u8> {
    let component = Component {
        name: "model".into(),
        class: ClassRef::new("fixture", "1", "Linear"),
        config: serde_json::Map::new(),
        config_file: None,
        tensors: vec![Tensor {
            key: "weight".into(),
            dtype: Dtype::U8,
            shape: vec![chunk.length],
            body: Body::Data(DataLocation {
                chunk: 0,
                offset: 0,
                length: chunk.length,
            }),
        }],
        assets: BTreeMap::new(),
    };
    Header::new(vec![chunk], None, vec![component], BTreeMap::new())
        .unwrap()
        .to_cbor()
        .unwrap()
}

#[test]
fn http_writeback_by_public_answer_presigned_url_reuse_and_batch_grants() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let pub_bytes = vec![0xA1u8; 64 << 10];
        let pub_obj = ObjectRef::of(&pub_bytes);
        let pub_header_bytes = header_with_chunk(pub_obj.clone());

        // 20 MiB > PART (16 MiB) -> forces 2 range requests (16 MiB + 4 MiB) to prove presigned URL reuse.
        let priv_bytes: Vec<u8> = (0..(20 << 20)).map(|i| ((i * 31) & 0xff) as u8).collect();
        let priv_obj = ObjectRef::of(&priv_bytes);
        let priv_header_bytes = header_with_chunk(priv_obj.clone());

        let grant_pub_bytes = vec![0xB2u8; 32 << 10];
        let grant_pub_obj = ObjectRef::of(&grant_pub_bytes);
        let grant_priv_bytes = vec![0xC3u8; 32 << 10];
        let grant_priv_obj = ObjectRef::of(&grant_priv_bytes);
        let tree_obj = ObjectRef::of(b"fake-tree-for-grant-want");

        let hub_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let storage_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub_base = format!("http://{}", hub_listener.local_addr().unwrap());
        let storage_base = format!("http://{}", storage_listener.local_addr().unwrap());
        declare_local([hub_base.as_str(), storage_base.as_str()]).unwrap();

        let hub_blob_hits = Arc::new(AtomicUsize::new(0));
        let hub_grant_hits = Arc::new(AtomicUsize::new(0));
        let storage_hits = Arc::new(AtomicUsize::new(0));
        let reject_v1 = Arc::new(AtomicBool::new(true));

        let blobs_map: Arc<HashMap<String, Vec<u8>>> = Arc::new(HashMap::from([
            (pub_obj.sha256.clone(), pub_bytes),
            (priv_obj.sha256.clone(), priv_bytes),
            (grant_pub_obj.sha256.clone(), grant_pub_bytes),
            (grant_priv_obj.sha256.clone(), grant_priv_bytes),
        ]));
        let storage_blobs = Arc::clone(&blobs_map);
        let storage_hits_srv = Arc::clone(&storage_hits);
        let reject_srv = Arc::clone(&reject_v1);
        let storage_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = storage_listener.accept().await {
                let blobs = Arc::clone(&storage_blobs);
                let hits = Arc::clone(&storage_hits_srv);
                let reject = Arc::clone(&reject_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = match sock.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => return,
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first = req.lines().next().unwrap_or("");
                    let path_q = first.split_whitespace().nth(1).unwrap_or("");
                    hits.fetch_add(1, Ordering::Relaxed);
                    if path_q.contains("sig=expired") && reject.load(Ordering::Acquire) {
                        let _ = sock
                            .write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 7\r\nConnection: close\r\n\r\nexpired")
                            .await;
                        return;
                    }
                    let path = path_q.split('?').next().unwrap_or("");
                    let sha = path.trim_start_matches("/r2/");
                    let Some(data) = blobs.get(sha) else {
                        let _ = sock.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
                        return;
                    };
                    let range = req.lines().find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim().eq_ignore_ascii_case("range").then(|| v.trim())
                    });
                    // Storage emits Cache-Control: public to prove Hub's 307 private, no-store is never overridden.
                    if let Some(spec) = range.and_then(|r| r.strip_prefix("bytes=")) {
                        let (a, b) = spec.split_once('-').unwrap();
                        let start: usize = a.parse().unwrap();
                        let end: usize = b.parse::<usize>().unwrap().min(data.len() - 1);
                        let slice = &data[start..=end];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nCache-Control: public, max-age=3600\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len(),
                            slice.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                    } else {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nCache-Control: public, max-age=3600\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(data).await;
                    }
                });
            }
        });

        let hub_blob_hits_srv = Arc::clone(&hub_blob_hits);
        let hub_grant_hits_srv = Arc::clone(&hub_grant_hits);
        let storage_base_srv = storage_base.clone();
        let pub_sha = pub_obj.sha256.clone();
        let priv_sha = priv_obj.sha256.clone();
        let g_pub = grant_pub_obj.clone();
        let g_priv = grant_priv_obj.clone();
        let hub_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = hub_listener.accept().await {
                let blob_hits = Arc::clone(&hub_blob_hits_srv);
                let grant_hits = Arc::clone(&hub_grant_hits_srv);
                let storage = storage_base_srv.clone();
                let pub_sha = pub_sha.clone();
                let priv_sha = priv_sha.clone();
                let g_pub = g_pub.clone();
                let g_priv = g_priv.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 16384];
                    let n = match sock.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => return,
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first = req.lines().next().unwrap_or("");
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or("");
                    let path = parts.next().unwrap_or("");
                    if method == "POST" && path == "/v1/models/grants" {
                        let call = grant_hits.fetch_add(1, Ordering::Relaxed) + 1;
                        let (sig, expires) = if call == 1 {
                            ("expired", "2020-01-01T00:00:00Z")
                        } else {
                            ("fresh", "2099-01-01T00:00:00Z")
                        };
                        let body = serde_json::json!({
                            "expires_at": expires,
                            "max_objects": 10000,
                            "next": null,
                            "objects": [
                                {
                                    "digest": g_pub.id(),
                                    "size": g_pub.length,
                                    "kind": "part",
                                    "url": format!("{storage}/r2/{}?sig=fresh", g_pub.sha256),
                                    "public": true
                                },
                                {
                                    "digest": g_priv.id(),
                                    "size": g_priv.length,
                                    "kind": "part",
                                    "url": format!("{storage}/r2/{}?sig={sig}", g_priv.sha256),
                                    "public": false
                                }
                            ],
                            "refused": [],
                            "resolved": []
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if method == "GET" && path.starts_with("/blobs/") {
                        blob_hits.fetch_add(1, Ordering::Relaxed);
                        let sha = path.rsplit('/').next().unwrap_or("");
                        let cc = if sha == pub_sha {
                            "public, max-age=300"
                        } else if sha == priv_sha {
                            "private, no-store"
                        } else {
                            let _ = sock.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
                            return;
                        };
                        let loc = format!("{storage}/r2/{sha}?sig=fresh");
                        let resp = format!(
                            "HTTP/1.1 307 Temporary Redirect\r\nCache-Control: {cc}\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else {
                        let _ = sock.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
                    }
                });
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let vol_root = dir.path().join("volume");
        std::fs::create_dir_all(&vol_root).unwrap();
        let pub_header_path = dir.path().join("pub.cozytensors");
        let priv_header_path = dir.path().join("priv.cozytensors");
        std::fs::write(&pub_header_path, &pub_header_bytes).unwrap();
        std::fs::write(&priv_header_path, &priv_header_bytes).unwrap();

        // 1. Authenticated Client (capability/Bearer token) with mirror volume (tfs-309 + xs-210 range reuse):
        let client = Client::new(Config {
            cache_dir: dir.path().join("cache"),
            endpoint: hub_base.clone(),
            mirror: Some(vol_root.clone()),
            token: Some(bearer("cap-token")),
            ca_der: None,
        })
        .unwrap();

        let LoadOutcome::Ready(_pub_ready) = client
            .load(
                LoadPlan::new(pub_header_path.to_string_lossy(), Selection::All),
                LoadPolicy::Wait,
            )
            .await
            .unwrap()
        else {
            panic!("expected Ready for public model");
        };
        let LoadOutcome::Ready(_priv_ready) = client
            .load(
                LoadPlan::new(priv_header_path.to_string_lossy(), Selection::All),
                LoadPolicy::Wait,
            )
            .await
            .unwrap()
        else {
            panic!("expected Ready for private model");
        };

        // Wait briefly for detached background write-back of pub_obj to land in vol_root.
        let pub_vol_path = vol_root.join(pub_obj.key());
        let priv_vol_path = vol_root.join(priv_obj.key());
        for _ in 0..50 {
            if pub_vol_path.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            pub_vol_path.exists(),
            "public object fetched with capability MUST write back to volume (tfs-309)"
        );
        assert!(
            !priv_vol_path.exists(),
            "private no-store object MUST NEVER write back to volume (tfs-309)"
        );

        // priv_obj is 20 MiB (2 ranges: 16 MiB + 4 MiB), yet Hub got ONLY 2 GET /blobs calls total!
        assert_eq!(
            hub_blob_hits.load(Ordering::Relaxed),
            2,
            "presigned 307 Location must be reused across 16 MiB ranges even for no-store responses (xs-210)"
        );
        assert!(
            storage_hits.load(Ordering::Relaxed) >= 3,
            "storage should serve pub_obj + both 16 MiB ranges of priv_obj directly"
        );

        // 2. Batch grants Endpoint (POST /v1/models/grants) with 403 renewal + per-object public flag:
        let mut grant_writer =
            tensorfs::store::StoreWriter::open_exclusive(dir.path().join("grant-store")).unwrap();
        grant_writer
            .complete_reconciliation(&Default::default(), &Default::default())
            .unwrap();
        let store = Arc::new(grant_writer.store().clone());
        let policy = SourcePolicy {
            any_host: true,
            max_redirects: 4,
            ..Default::default()
        };
        let fetch_client = FetchClient::new(policy);
        let grant_endpoint = Arc::new(
            Endpoint::new(&fetch_client, &hub_base, Some(fetch_bearer("cap-token")))
                .unwrap()
                .granting(Wanted::Commit {
                    tree: tree_obj,
                    components: vec![],
                    structure: false,
                }),
        );
        // Verify locate() carries per-object `public` from the grant answer (tfs-309).
        let located = grant_endpoint
            .locate(&[grant_pub_obj.clone(), grant_priv_obj.clone()])
            .await
            .unwrap();
        assert!(matches!(located[0], Location::Url { public: Some(true), .. }));
        assert!(matches!(located[1], Location::Url { public: Some(false), .. }));

        let origin: Arc<dyn Origin> = grant_endpoint;
        let fetcher = Fetcher::new(
            Arc::clone(&store),
            fetch_client,
            None,
            FetchConfig { requests: 4 },
        );
        fetcher
            .objects(
                &origin,
                &[grant_pub_obj.clone(), grant_priv_obj.clone()],
                &Want::default(),
            )
            .await
            .unwrap();

        assert_eq!(
            hub_blob_hits.load(Ordering::Relaxed),
            2,
            "batch grant must make zero GET /blobs calls"
        );
        assert_eq!(
            hub_grant_hits.load(Ordering::Relaxed),
            2,
            "grant should fetch once and renew once on 403"
        );
        assert!(store.holds(&grant_pub_obj));
        assert!(store.holds(&grant_priv_obj));

        hub_task.abort();
        storage_task.abort();
    });
}
