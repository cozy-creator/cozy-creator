//! Matched loopback request-to-first-token measurement. Use pretokenized prompts
//! on both sides, excluding TCP connect and serializing the request before timing.
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn request(port: u16, prompt: &[u32], n: usize) -> io::Result<Vec<u8>> {
    if prompt.is_empty() || n == 0 {
        return Err(invalid("empty completion request"));
    }
    let body = serde_json::to_string(&json!({
        "prompt":prompt,"n_predict":n,"stream":true,"return_tokens":true,
        "temperature":0,"seed":42,"cache_prompt":false,"ignore_eos":true
    }))?;
    Ok(format!("POST /completion HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).into_bytes())
}

fn line(r: &mut impl BufRead) -> io::Result<String> {
    let mut s = String::new();
    if r.take(1 << 20).read_line(&mut s)? == 0 || !s.ends_with('\n') {
        return Err(invalid("truncated or oversized HTTP line"));
    }
    Ok(s.trim_end().to_string())
}

// Expose a contiguous stream to the SSE decoder even when a JSON event spans
// several HTTP chunks. Do not wait for the end of the response to timestamp it.
struct Chunks<R> {
    reader: R,
    left: u64,
    first: bool,
}

impl<R: BufRead> Read for Chunks<R> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if self.left == 0 {
            if !self.first && !line(&mut self.reader)?.is_empty() {
                return Err(invalid("bad chunk delimiter"));
            }
            self.first = false;
            let size = line(&mut self.reader)?;
            self.left = u64::from_str_radix(size.split(';').next().unwrap_or(""), 16)
                .map_err(|_| invalid("invalid HTTP chunk"))?;
            if self.left == 0 {
                return Ok(0);
            }
        }
        let n = self.reader.by_ref().take(self.left).read(dst)?;
        if n == 0 {
            return Err(invalid("truncated chunk"));
        }
        self.left -= n as u64;
        Ok(n)
    }
}

struct Observation {
    first: Duration,
    ids: Vec<u32>,
    timings: Value,
}

fn events(mut r: impl BufRead, start: Instant, first_only: bool) -> io::Result<Observation> {
    let mut first = None;
    let mut ids = Vec::new();
    loop {
        let s = line(&mut r)?;
        let Some(data) = s.strip_prefix("data:") else {
            continue;
        };
        let arrived = start.elapsed();
        let event: Value = serde_json::from_str(data.trim())?;
        if !event["error"].is_null() {
            return Err(invalid("completion failed"));
        }
        if let Some(values) = event["tokens"].as_array() {
            for v in values {
                let id = v
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| invalid("invalid token ID"))?;
                first.get_or_insert(arrived);
                ids.push(id);
            }
        }
        if (first_only && first.is_some()) || event["stop"] == true {
            return Ok(Observation {
                first: first.ok_or_else(|| invalid("stream ended before first token"))?,
                ids,
                timings: event["timings"].clone(),
            });
        }
    }
}

fn measure(mut stream: TcpStream, req: &[u8], first_only: bool) -> io::Result<Observation> {
    stream.set_nodelay(true)?;
    let start = Instant::now();
    stream.write_all(req)?;
    let mut r = BufReader::new(stream);
    if line(&mut r)?.split_whitespace().nth(1) != Some("200") {
        return Err(invalid("completion HTTP status is not 200"));
    }
    let mut chunked = false;
    loop {
        let header = line(&mut r)?;
        if header.is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':')
            && name.eq_ignore_ascii_case("transfer-encoding")
        {
            chunked = value.trim().eq_ignore_ascii_case("chunked");
        }
    }
    if chunked {
        events(
            BufReader::new(Chunks {
                reader: r,
                first: true,
                left: 0,
            }),
            start,
            first_only,
        )
    } else {
        events(r, start, first_only)
    }
}

/// Connect both sockets before spawning the reader. Closing the response on
/// early failure wakes the client even when prefill fails before token zero.
pub(super) struct NativeProbe {
    tx: TcpStream,
    observer: JoinHandle<io::Result<Observation>>,
    pub(super) prompt: Vec<u32>,
}

impl NativeProbe {
    pub(super) fn start(prompt: &[u32], n: usize) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let addr = listener.local_addr()?;
        let client = TcpStream::connect(addr)?;
        let (mut tx, peer) = listener.accept()?;
        if peer != client.local_addr()? {
            return Err(invalid("unexpected loopback peer"));
        }
        drop(listener);
        tx.set_nodelay(true)?;
        let req = request(addr.port(), prompt, n)?;
        let len = req.len();
        let observer = std::thread::Builder::new().spawn(move || measure(client, &req, true))?;
        let mut bytes = vec![0; len];
        tx.read_exact(&mut bytes)?;
        let body = bytes
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| invalid("missing HTTP body"))?
            + 4;
        #[derive(serde::Deserialize)]
        struct Input {
            prompt: Vec<u32>,
        }
        let input: Input = serde_json::from_slice(&bytes[body..])?;
        Ok(Self {
            tx,
            observer,
            prompt: input.prompt,
        })
    }

    pub(super) fn emit(mut self, token: u32) -> io::Result<Duration> {
        write!(
            self.tx,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {{\"tokens\":[{token}],\"stop\":false}}\n\n"
        )?;
        self.tx.flush()?;
        drop(self.tx);
        let obs = self
            .observer
            .join()
            .map_err(|_| invalid("TTFT observer panicked"))??;
        if obs.ids != [token] {
            return Err(invalid("wrong first token"));
        }
        Ok(obs.first)
    }
}

/// qwen-bench stock-stream PORT N token_ids.json
pub(super) fn stock(args: &[String]) -> io::Result<Value> {
    let [port, count, path] = args else {
        return Err(invalid(
            "usage: qwen-bench stock-stream PORT N token_ids.json",
        ));
    };
    let port: u16 = port.parse().map_err(|_| invalid("invalid port"))?;
    let count: usize = count.parse().map_err(|_| invalid("invalid count"))?;
    let ids: Vec<u32> = serde_json::from_reader(std::fs::File::open(path)?)?;
    let req = request(port, &ids, count)?;
    let stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port))?;
    let obs = measure(stream, &req, false)?;
    if obs.ids.len() != count
        || obs.timings["prompt_n"] != ids.len()
        || obs.timings["predicted_n"] != count
    {
        return Err(invalid("incomplete completion or prompt caching detected"));
    }
    Ok(json!({"tokens":obs.ids, "timings":obs.timings,
              "ttft_ms":obs.first.as_secs_f64()*1e3, "streamed_ttft":true}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_actual_token_survives_chunk_boundaries_and_empty_events() {
        let chunks = [
            "data: {\"tokens\":[]}\n\n: keepalive\n\nda",
            "ta: {\"tok",
            "ens\":[0,7]}\n\ndata: {\"stop\":true}\n\n",
        ];
        let mut raw = Vec::new();
        for part in chunks {
            write!(raw, "{:x}\r\n{}\r\n", part.len(), part).unwrap();
        }
        let body = Chunks {
            reader: &raw[..],
            left: 0,
            first: true,
        };
        let obs = events(BufReader::new(body), Instant::now(), false).unwrap();
        assert_eq!(obs.ids, [0, 7]);
        for bad in ["", "data: {\"stop\":true}\n", "data: {\"tokens\":[-1]}\n"] {
            assert!(events(bad.as_bytes(), Instant::now(), true).is_err());
        }
    }

    #[test]
    fn first_token_is_received_over_a_real_loopback_stream() {
        let probe = NativeProbe::start(&[9, 1, 0], 8).unwrap();
        assert_eq!(probe.prompt, [9, 1, 0]);
        assert!(probe.emit(0).unwrap() > Duration::ZERO);
    }
}
