//! Safe positioned exact file I/O (`pread` on Unix, `seek_read` on Windows) with zero `unsafe`.

use std::fs::File;
use std::io;

/// Safe positioned exact read (`pread` on Unix, `seek_read` loop on Windows) handling `EINTR`
/// and short reads with zero `unsafe`.
pub fn read_file_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            match file.read_at(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("unexpected EOF reading at file offset {offset}"),
                    ));
                }
                Ok(n) => {
                    offset = offset.checked_add(n as u64).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                    })?;
                    buf = &mut buf[n..];
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            match file.seek_read(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("unexpected EOF reading at file offset {offset}"),
                    ));
                }
                Ok(n) => {
                    offset = offset.checked_add(n as u64).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                    })?;
                    buf = &mut buf[n..];
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn read_file_exact_at_reads_slices_and_detects_eof() {
        let mut tmp = tempfile::NamedTempFile::new().expect("create temp file");
        let payload: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        tmp.write_all(&payload).expect("write");
        tmp.flush().expect("flush");
        let file = tmp.reopen().expect("reopen");

        let mut empty = [];
        read_file_exact_at(&file, &mut empty, 0).expect("empty read");

        let mut slice = vec![0u8; 256];
        read_file_exact_at(&file, &mut slice, 128).expect("offset read");
        assert_eq!(slice, payload[128..384]);

        let mut past_eof = vec![0u8; 64];
        let err = read_file_exact_at(&file, &mut past_eof, 1000).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }
}
