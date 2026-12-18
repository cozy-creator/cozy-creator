use std::io::{self, Read, Write};
use platform::ipc::LocalStream;

/// Not a size rule: the most one length prefix may make a reader allocate, on this socket
/// and the executor seam alike (Runtime's `seam.MAX_FRAME`). Load replies grow with their
/// checkpoint and stay far below it, so it refuses only a corrupt or hostile prefix.
pub(crate) const MAX_FRAME: usize = 256 << 20;
/// One frame's body, read as it arrives: a prefix is never trusted with an allocation. EOF is
/// clean only between frames.
///
/// Only a `WouldBlock`/`TimedOut` before the first header byte is returned verbatim as retryable;
/// once byte 0 has been consumed, any mid-frame timeout is converted into `UnexpectedEof` so
/// stateless callers retrying on `WouldBlock`/`TimedOut` can never desynchronize the stream.
pub(crate) fn read_body(stream: &mut LocalStream) -> io::Result<Option<Vec<u8>>> {
    let mut header = [0; 4];
    loop {
        match stream.read(&mut header[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    let mid_frame_err = |err: io::Error| {
        if matches!(
            err.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        ) {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("timed out mid-frame after consuming header byte: {err}"),
            )
        } else {
            err
        }
    };
    stream.read_exact(&mut header[1..]).map_err(mid_frame_err)?;
    let length = u32::from_be_bytes(header) as usize;
    if length == 0 || length > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame length {length} outside 1..={MAX_FRAME}"),
        ));
    }
    let mut bytes = Vec::with_capacity(length.min(1 << 20));
    Read::take(&mut *stream, length as u64)
        .read_to_end(&mut bytes)
        .map_err(mid_frame_err)?;
    if bytes.len() < length {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(Some(bytes))
}

/// Stateful incremental frame reader safe across repeated `WouldBlock`/`TimedOut` poll slices.
/// Preserves partial header/body bytes so a timeout mid-frame never desynchronizes the stream,
/// while still allocating body buffers incrementally (`min(length, 1 MiB)` initial capacity).
#[derive(Default)]
pub(crate) struct FrameReader {
    header: [u8; 4],
    header_read: usize,
    body_len: Option<usize>,
    body: Vec<u8>,
}

impl FrameReader {
    pub(crate) fn read_body(&mut self, stream: &mut LocalStream) -> io::Result<Option<Vec<u8>>> {
        while self.header_read < 4 {
            match stream.read(&mut self.header[self.header_read..4]) {
                Ok(0) => {
                    if self.header_read == 0 {
                        return Ok(None);
                    }
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                Ok(n) => self.header_read += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        let length = match self.body_len {
            Some(length) => length,
            None => {
                let length = u32::from_be_bytes(self.header) as usize;
                if length == 0 || length > MAX_FRAME {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("frame length {length} outside 1..={MAX_FRAME}"),
                    ));
                }
                self.body_len = Some(length);
                self.body = Vec::with_capacity(length.min(1 << 20));
                length
            }
        };
        let mut chunk = [0u8; 16 * 1024];
        while self.body.len() < length {
            let want = (length - self.body.len()).min(chunk.len());
            match stream.read(&mut chunk[..want]) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => self.body.extend_from_slice(&chunk[..n]),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        self.header_read = 0;
        self.body_len = None;
        Ok(Some(std::mem::take(&mut self.body)))
    }
}
pub(crate) fn write_body(stream: &mut LocalStream, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("a {} B frame is over the {MAX_FRAME} B guard", bytes.len()),
        ));
    }
    stream.write_all(&(bytes.len() as u32).to_be_bytes())?;
    stream.write_all(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn read_body_converts_mid_frame_timeout_to_non_retryable_unexpected_eof() {
        let (mut reader, mut writer) = platform::ipc::pair().expect("ipc pair");
        reader
            .set_read_timeout(Some(Duration::from_millis(30)))
            .expect("set timeout");
        // Write only byte 0 of the 4-byte length prefix so `read_body` consumes 1 byte and then
        // hits a read timeout on bytes 1..4.
        writer.write_all(&[0u8]).expect("write header byte 0");
        writer.flush().expect("flush");
        let err = read_body(&mut reader).expect_err("mid-frame timeout must error");
        assert_eq!(
            err.kind(),
            io::ErrorKind::UnexpectedEof,
            "mid-frame timeout after byte 0 must NOT surface as retryable TimedOut/WouldBlock"
        );
    }
}
