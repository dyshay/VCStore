//! The shader-resource and unordered-access ranges of a root signature's descriptor
//! tables, read from the serialized blob the title creates it from.
//!
//! New code. The blob is the serialized form D3D12 defines (and the host's serializer
//! writes, `vcs_res::root`): either a shader container holding a root-signature part
//! (`RTS0`), or that part's bytes alone. The part starts with its version (1: 1.0, 2: 1.1,
//! 3: 1.2), the parameter count and offset, the static sampler count and offset, and the
//! flags. Each parameter is its type (0: descriptor table), its visibility and the offset
//! of its body; a table's body is its range count and offset. A range is its type (0: SRV,
//! 1: UAV, 2: CBV, 3: sampler), its descriptor count (`u32::MAX`: unbounded), base
//! register, register space, (1.1 and later: flags,) and its offset in descriptors from
//! the table's start (`u32::MAX`: right after the range before). Offsets inside the part
//! are from its start.
//!
//! Only what [`crate::registry::Registry`] needs is kept: per table, where its
//! shader-resource and unordered-access entries lie (#187: the views through which a
//! title writes a depth buffer's plane from compute, and reads it afterwards).

/// Entries of the descriptor table at root parameter `slot`: `count` entries from entry
/// `first`, unordered-access views (`write`) or shader-resource views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewRange {
    pub slot: u32,
    pub first: u32,
    pub count: u32,
    pub write: bool,
}

/// Entries read of an unbounded range (or one of more): a bound on the title memory read
/// per table at each work. A title's unbounded range of views is a heap it indexes; the
/// depth planes it uses sit at the start of such tables.
pub const MOST_ENTRIES: u32 = 64;

const RANGE_SRV: u32 = 0;
const RANGE_UAV: u32 = 1;
const PARAMETER_TABLE: u32 = 0;
const APPEND: u32 = u32::MAX;

fn u32_at(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        d.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

/// The root-signature part of `blob`: in a container (`DXBC` magic, a 16-byte digest, a
/// version, the total size, the part count, then each part's offset; a part is its
/// four-character code, its size and its bytes), or `blob` itself.
fn part(blob: &[u8]) -> Option<&[u8]> {
    if !blob.starts_with(b"DXBC") {
        return Some(blob);
    }
    let count = u32_at(blob, 28)? as usize;
    (0..count.min(64)).find_map(|k| {
        let at = u32_at(blob, 32 + 4 * k)? as usize;
        if blob.get(at..at + 4)? != b"RTS0" {
            return None;
        }
        let size = u32_at(blob, at + 4)? as usize;
        blob.get(at + 8..(at + 8).checked_add(size)?)
    })
}

/// The shader-resource and unordered-access ranges of `blob`'s descriptor tables (module
/// notes); `None` when the blob is not a root signature this reads (an unknown version,
/// cut short). Empty when no table holds one.
#[must_use]
pub fn view_ranges(blob: &[u8]) -> Option<Vec<ViewRange>> {
    let d = part(blob)?;
    let version = u32_at(d, 0)?;
    let range_bytes = match version {
        1 => 20,
        2 | 3 => 24,
        _ => return None,
    };
    let params = u32_at(d, 4)?;
    let params_at = u32_at(d, 8)? as usize;
    let mut out = Vec::new();
    for slot in 0..params.min(64) {
        let p = params_at + 12 * slot as usize;
        if u32_at(d, p)? != PARAMETER_TABLE {
            continue;
        }
        let body = u32_at(d, p + 8)? as usize;
        let ranges = u32_at(d, body)?;
        let ranges_at = u32_at(d, body + 4)? as usize;
        // Where the next range starts when it appends.
        let mut next: u32 = 0;
        for k in 0..ranges.min(256) {
            let r = ranges_at + range_bytes * k as usize;
            let kind = u32_at(d, r)?;
            let count = u32_at(d, r + 4)?;
            let offset = u32_at(d, r + range_bytes - 4)?;
            let first = if offset == APPEND { next } else { offset };
            next = first.saturating_add(count);
            if matches!(kind, RANGE_SRV | RANGE_UAV) && count != 0 {
                out.push(ViewRange {
                    slot,
                    first,
                    count: count.min(MOST_ENTRIES),
                    write: kind == RANGE_UAV,
                });
            }
        }
    }
    Some(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A range: type, count, offset (`APPEND` to follow the one before).
    pub(crate) type Range = (u32, u32, u32);

    /// The serialized part of a root signature of `version` whose parameters are tables
    /// of these ranges (`None`: a root constant), laid out as the module notes say.
    pub(crate) fn rts0(version: u32, params: &[Option<&[Range]>]) -> Vec<u8> {
        let range_bytes = if version == 1 { 20 } else { 24 };
        let mut d: Vec<u32> = vec![version, params.len() as u32, 24, 0, 0, 0];
        let params_at = d.len();
        d.resize(params_at + 3 * params.len(), 0);
        for (slot, p) in params.iter().enumerate() {
            let at = params_at + 3 * slot;
            if let Some(ranges) = p {
                d[at] = PARAMETER_TABLE;
                d[at + 2] = (d.len() * 4) as u32;
                let ranges_at = d.len() + 2;
                d.extend([ranges.len() as u32, (ranges_at * 4) as u32]);
                for &(kind, count, offset) in *ranges {
                    d.extend([kind, count, 0, 0]);
                    if range_bytes == 24 {
                        d.push(0);
                    }
                    d.push(offset);
                }
            } else {
                d[at] = 1;
                d[at + 2] = (d.len() * 4) as u32;
                d.extend([0, 0, 1]);
            }
        }
        d.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// `part` in a container, after another part.
    fn container(part: &[u8]) -> Vec<u8> {
        let mut c = b"DXBC".to_vec();
        c.extend([0u8; 16]);
        let header = 32 + 8;
        let other = header as u32;
        let rts0 = other + 8 + 4;
        c.extend(1u32.to_le_bytes());
        c.extend((rts0 + 8 + part.len() as u32).to_le_bytes());
        c.extend(2u32.to_le_bytes());
        c.extend(other.to_le_bytes());
        c.extend(rts0.to_le_bytes());
        c.extend(b"SFI0");
        c.extend(4u32.to_le_bytes());
        c.extend(0u32.to_le_bytes());
        c.extend(b"RTS0");
        c.extend((part.len() as u32).to_le_bytes());
        c.extend(part);
        c
    }

    fn srv(slot: u32, first: u32, count: u32) -> ViewRange {
        ViewRange {
            slot,
            first,
            count,
            write: false,
        }
    }

    fn uav(slot: u32, first: u32, count: u32) -> ViewRange {
        ViewRange {
            slot,
            first,
            count,
            write: true,
        }
    }

    #[test]
    fn view_ranges_are_found_in_each_table() {
        let blob = rts0(
            2,
            &[
                None,
                Some(&[
                    (RANGE_SRV, 4, 0),
                    (RANGE_UAV, 2, APPEND),
                    (2, 1, 10),
                    (RANGE_UAV, 1, APPEND),
                ]),
                Some(&[(3, 8, 0)]),
                Some(&[(RANGE_UAV, u32::MAX, 3)]),
            ],
        );
        let want = vec![
            srv(1, 0, 4),
            uav(1, 4, 2),
            uav(1, 11, 1),
            uav(3, 3, MOST_ENTRIES),
        ];
        assert_eq!(view_ranges(&blob), Some(want.clone()));
        assert_eq!(
            view_ranges(&container(&blob)),
            Some(want),
            "in a shader container"
        );
    }

    #[test]
    fn version_one_ranges_have_no_flags() {
        let blob = rts0(1, &[Some(&[(RANGE_SRV, 1, 0), (RANGE_UAV, 3, APPEND)])]);
        assert_eq!(view_ranges(&blob), Some(vec![srv(0, 0, 1), uav(0, 1, 3)]));
    }

    #[test]
    fn tables_of_constants_and_samplers_and_damaged_blobs_give_none() {
        assert_eq!(
            view_ranges(&rts0(2, &[Some(&[(2, 4, 0), (3, 1, 0)]), None])),
            Some(Vec::new())
        );
        let mut blob = rts0(2, &[Some(&[(RANGE_UAV, 1, 0)])]);
        blob.truncate(blob.len() - 4);
        assert_eq!(view_ranges(&blob), None, "cut short");
        assert_eq!(view_ranges(&rts0(9, &[])), None, "an unknown version");
        assert_eq!(view_ranges(b"DXBC"), None, "a container cut short");
    }
}
