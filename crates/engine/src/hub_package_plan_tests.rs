use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::Duration;

use super::{Catalog, Source};

#[test]
fn package_plan_names_this_machines_cpu() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut bytes = Vec::new();
        let mut buffer = [0; 1024];
        while !bytes.windows(4).any(|part| part == b"\r\n\r\n") {
            let read = socket.read(&mut buffer).unwrap();
            assert_ne!(read, 0);
            bytes.extend_from_slice(&buffer[..read]);
        }
        let header_end = bytes.windows(4).position(|part| part == b"\r\n\r\n").unwrap() + 4;
        let head = String::from_utf8_lossy(&bytes[..header_end]);
        let length: usize = head.lines().filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
            .map(|(_, value)| value.trim().parse().unwrap()).unwrap_or(0);
        while bytes.len() < header_end + length {
            let read = socket.read(&mut buffer).unwrap();
            assert_ne!(read, 0);
            bytes.extend_from_slice(&buffer[..read]);
        }
        let request = String::from_utf8(bytes).unwrap();
        assert!(request.starts_with("POST "));
        let body = r#"{"release":"1.0","downloads":[],"package_interface":{}}"#;
        write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
        request
    });
    let source = Source {
        origin: origin.clone(),
        ca_der: None,
        capability: None,
    };
    let catalog = Catalog::new(&source, &crate::stop::Stop::default()).unwrap();
    assert_eq!(
        catalog
            .install_plan("author", "example", "1.0")
            .unwrap()
            .release,
        "1.0"
    );
    let request = server.join().unwrap();
    let path = request
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap();
    let url = reqwest::Url::parse(&format!("{origin}{path}")).unwrap();
    assert_eq!(url.path(), "/v1/packages/author/example/download");
    let query: std::collections::HashMap<_, _> = url.query_pairs().collect();
    assert_eq!(
        query.get("cpu_arch").map(|v| v.as_ref()),
        Some(std::env::consts::ARCH)
    );
    assert!(!query.contains_key("python_version"));
    assert_eq!(query.get("release").map(|v| v.as_ref()), Some("1.0"));
}

/// A signed-in run's reads wait for the Hub to grant its capability, for up to `GRANT_WAIT`.
#[test]
fn a_stop_ends_the_waits_for_a_grant() {
    use base64::Engine as _;
    let claims = serde_json::json!({"iat": 1, "cnf": {"jkt": super::workload_key().thumbprint()}});
    let claims = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(claims.to_string());
    let access = ::api::machine::HubAccess { origin: "https://hub.invalid".into(), capability: format!("_.{claims}._"), ..Default::default() };
    let capability = super::Capability::offer("actor", &access).unwrap().unwrap();
    capability.token.send_modify(|token| token.renewing = true);
    let stop = crate::stop::Stop::default();
    let (told, waited) = std::sync::mpsc::channel();
    for account in [true, false] {
        let (told, stop, capability) = (told.clone(), stop.clone(), capability.clone());
        std::thread::spawn(move || {
            match account {
                true => assert_eq!(capability.account(&stop), None),
                false => capability.granted(&stop, &|_| {}),
            }
            told.send(()).unwrap();
        });
    }
    assert!(waited.recv_timeout(Duration::from_millis(200)).is_err());
    stop.cancel();
    for _ in 0..2 {
        waited.recv_timeout(Duration::from_secs(10)).unwrap();
    }
}
