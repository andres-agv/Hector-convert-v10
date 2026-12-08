//! Lectura y escritura en un offset dado (`pread`/`pwrite`) en Unix y en Windows.
//!
//! En Unix es `std::os::unix::fs::FileExt` tal cual. En Windows se hace con `seek_read` y
//! `seek_write`, que sí mueven el cursor del fichero: quien escriba después en secuencia tiene
//! que hacer `seek` antes (el `Builder` ya lo hace).

#[cfg(unix)]
pub use std::os::unix::fs::FileExt;

#[cfg(windows)]
pub trait FileExt {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()>;
    fn write_all_at(&self, buf: &[u8], offset: u64) -> std::io::Result<()>;
}

#[cfg(windows)]
impl FileExt for std::fs::File {
    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        use std::io::{Error, ErrorKind};
        use std::os::windows::fs::FileExt as _;
        while !buf.is_empty() {
            match self.seek_read(buf, offset) {
                Ok(0) => return Err(Error::new(ErrorKind::UnexpectedEof, "failed to fill whole buffer")),
                Ok(n) => { buf = &mut buf[n..]; offset += n as u64; }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                // ERROR_HANDLE_EOF (38): leer pasado el final.
                Err(e) if e.raw_os_error() == Some(38) =>
                    return Err(Error::new(ErrorKind::UnexpectedEof, "failed to fill whole buffer")),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn write_all_at(&self, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
        use std::io::{Error, ErrorKind};
        use std::os::windows::fs::FileExt as _;
        while !buf.is_empty() {
            match self.seek_write(buf, offset) {
                Ok(0) => return Err(Error::new(ErrorKind::WriteZero, "failed to write whole buffer")),
                Ok(n) => { buf = &buf[n..]; offset += n as u64; }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}
