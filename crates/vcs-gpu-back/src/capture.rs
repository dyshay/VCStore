//! Captures of presented frames, for sharing progress: the image our swap chain was
//! about to show, read back from the card and written as a PNG.
//!
//! New code. The swap chain copies its output into a read-back buffer on the list that
//! copies it into the back buffer, before its present (never the desktop or another
//! window); [`CaptureSink`] decides which frames and takes the buffer; a thread of the
//! caller's waits for the queue and writes the file ([`png_rgba`]). Run folders hold the
//! files, never the repository.

/// An RGBA image as a PNG: 8 bits a channel, rows `width * 4` bytes, filter "none" on
/// each row, deflated with `level` (1 fast .. 9 small). `None` if the sizes disagree.
#[must_use]
pub fn png_rgba(width: u32, height: u32, rgba: &[u8], level: i32) -> Option<Vec<u8>> {
    let row = width as usize * 4;
    if width == 0 || height == 0 || rgba.len() != row * height as usize {
        return None;
    }
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for r in rgba.chunks_exact(row) {
        raw.push(0);
        raw.extend_from_slice(r);
    }
    let mut deflated = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (z, rc) = zlib_rs::compress_slice(&mut deflated, &raw, zlib_rs::DeflateConfig::new(level));
    if rc != zlib_rs::ReturnCode::Ok {
        return None;
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    // 8 bits, colour type 6 (RGBA), deflate, adaptive filtering, no interlace.
    header.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut out, *b"IHDR", &header);
    chunk(&mut out, *b"IDAT", z);
    chunk(&mut out, *b"IEND", &[]);
    Some(out)
}

fn chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    let crc = zlib_rs::crc32::crc32(0, &out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Rows of a read-back copy (`pitch` bytes apart) packed to `width * 4` bytes each,
/// alpha set opaque (the output's alpha means nothing on screen).
#[must_use]
pub fn pack_rows(data: &[u8], width: u32, height: u32, pitch: usize) -> Option<Vec<u8>> {
    let row = width as usize * 4;
    if pitch < row || data.len() < pitch * (height as usize).saturating_sub(1) + row {
        return None;
    }
    let mut out = Vec::with_capacity(row * height as usize);
    for y in 0..height as usize {
        out.extend_from_slice(&data[y * pitch..y * pitch + row]);
    }
    for px in out.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    Some(out)
}

/// The image of a PNG this module wrote (for tests and checks): width, height, RGBA.
#[must_use]
pub fn read_png_rgba(png: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut at = 8;
    let (mut width, mut height, mut z) = (0, 0, Vec::new());
    while at + 8 <= png.len() {
        let len = u32::from_be_bytes(png[at..at + 4].try_into().ok()?) as usize;
        let kind = &png[at + 4..at + 8];
        let data = png.get(at + 8..at + 8 + len)?;
        match kind {
            b"IHDR" => {
                width = u32::from_be_bytes(data[0..4].try_into().ok()?);
                height = u32::from_be_bytes(data[4..8].try_into().ok()?);
            }
            b"IDAT" => z.extend_from_slice(data),
            _ => {}
        }
        at += 12 + len;
    }
    let row = width as usize * 4;
    let mut raw = vec![0u8; (row + 1) * height as usize];
    let (got, rc) = zlib_rs::decompress_slice(&mut raw, &z, zlib_rs::InflateConfig::default());
    if rc != zlib_rs::ReturnCode::Ok || got.len() != raw.len() {
        return None;
    }
    let rgba = raw.chunks_exact(row + 1).flat_map(|r| r[1..].to_vec()).collect();
    Some((width, height, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PNG written here reads back as the same pixels, with valid chunk checksums.
    #[test]
    fn pngs_round_trip() {
        let (w, h) = (5u32, 3u32);
        let rgba: Vec<u8> = (0..w * h * 4).map(|i| (i * 7) as u8).collect();
        let png = png_rgba(w, h, &rgba, 1).expect("written");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        // IHDR: length 13, then its checksum over kind and data.
        let crc = zlib_rs::crc32::crc32(0, &png[12..29]);
        assert_eq!(&png[29..33], &crc.to_be_bytes());
        assert_eq!(read_png_rgba(&png), Some((w, h, rgba)));
        assert_eq!(png_rgba(w, h, &[0; 3], 1), None);
    }

    /// Read-back rows are padded to their pitch; packing drops the padding and makes
    /// every pixel opaque.
    #[test]
    fn rows_are_packed_from_their_pitch() {
        let pitch = 256;
        let mut data = vec![9u8; pitch * 2];
        data[..8].copy_from_slice(&[1, 2, 3, 0, 4, 5, 6, 0]);
        let rows = pack_rows(&data, 2, 2, pitch).expect("packed");
        assert_eq!(&rows[..8], &[1, 2, 3, 255, 4, 5, 6, 255]);
        assert_eq!(rows.len(), 16);
        assert_eq!(pack_rows(&data, 2, 3, pitch), None, "too short");
    }
}
