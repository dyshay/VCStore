// Taken from VIctory (GPL-3.0), crates/victory-gpu/src/object.rs at 3126bff1, adapted for VCStore.
//! COM's result codes and interface ids, as the console's graphics entry points pass
//! them. (Only these items of the source file are taken: the object header and its
//! tables belong to the GPU side.)

pub type HRESULT = i32;
pub const S_OK: HRESULT = 0;

/// An interface id, in memory order.
pub type Iid = [u8; 16];

/// An interface id from its usual parts (`{a-b-c-d}`).
pub const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> Iid {
    let (a, b, c) = (a.to_le_bytes(), b.to_le_bytes(), c.to_le_bytes());
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

/// An interface id as text, lower case, without braces.
pub fn guid_text(g: &Iid) -> String {
    let a = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let b = u16::from_le_bytes([g[4], g[5]]);
    let c = u16::from_le_bytes([g[6], g[7]]);
    let d: String = g[8..].iter().map(|x| format!("{x:02x}")).collect();
    format!("{a:08x}-{b:04x}-{c:04x}-{}-{}", &d[..4], &d[4..])
}
