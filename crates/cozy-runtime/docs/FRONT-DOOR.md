# Front door

One TLS listener (`api/server.rs`): tokio-rustls offering ALPN `h2, http/1.1`, hyper-util's auto
builder and one axum `Router` (`api/http.rs`) serving the machine API (`MACHINE-API.md`) and
`GET /v1/health` (204, or 401 if an `Authorization` header is sent). HTTP/2 connections are PINGed
every 20 s and dropped after 20 s unanswered; TCP keepalive judges HTTP/1.1 lanes the same way.
The readiness receipt is `GET /v1/status`'s `receipt`, read without a capability.
The handlers call the engine (`runs::Runs`) with `api::machine` types; the API owns no scheduler,
journal or store. Engine calls run in `spawn_blocking`; an observer's disconnect never cancels a run.

## Identity

`Leaf::machine` (`api/server.rs`): the worker id and owner keys from the machine's grant,
and the boot id and FIPS 204 ML-DSA-65 leaf the machine root keeps (`machine/identity.rs`), served over pure post-quantum TLS 1.3 (`MLKEM1024`/`MLKEM768`, zero ECC), so a restarted service
is the same machine. The readiness receipt is `{payload, hmac_sha256}`, where the HMAC covers
`cozy.pod-readiness/1\0` + payload. After binding, the service writes `api-ready.json`
(`address`, `worker_id`, `boot_id`, `cert_pem`) to the state root.
