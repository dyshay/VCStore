//! Buffers that do not start on 16 bytes (#188): the host makes a slot's raw
//! view from the 16-byte line holding the title's address and keeps the
//! difference, the bias, next to the slot's stride in the heap's table of
//! strides ([`super::VIEW_BIAS_SHIFT`]). A translated program adds it to every
//! byte offset through a buffer it takes from a table and reads or writes as
//! raw bytes, so it reads and writes the title's bytes.
//!
//! The programs below run on the host GPU and WARP (each skipped without a
//! device) with views whose start the test moves by the bias, as the host's
//! views are.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::valu_tests::{ONE_AT_A_TIME, build_table_typed_cs, s_load_dwordx4_off, table_buffer};
use crate::native::{ResourceType, RootType};

/// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 offen offset:offset`.
const fn mubuf_offen(op: u8, vdata: u8, vaddr: u8, srsrc: u8, offset: u16) -> [u32; 2] {
    [
        0x38 << 26 | (op as u32) << 18 | 1 << 12 | (offset as u32 & 0xFFF),
        0x80 << 24 | (srsrc as u32 >> 2) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// SMEM `s_buffer_load_dword s[dst], s[base:base+3], offset` (soffset null).
const fn s_buffer_load_dword(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [0x3D << 26 | 0x08 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25 | offset]
}

/// The program: four threads, the input raw SRV at table entry 0, the output
/// raw UAV at entry 1. Thread `t` reads the dword at byte `4t` and the byte at
/// `t`, and the program the dword at byte 4 by a scalar load; it writes them
/// at bytes `4t`, `64 + 4t` and `128 + 4t`, and the byte again at `192 + t`.
fn program() -> Vec<u32> {
    let mut body = s_load_dwordx4_off(8, 4, 0).to_vec();
    body.extend(s_load_dwordx4_off(12, 4, 32));
    body.push(0x340c_0082); // v_lshlrev_b32 v6, 2, v0
    body.extend(mubuf_offen(0x0c, 2, 6, 8, 0)); // buffer_load_dword v2, v6
    body.extend(mubuf_offen(0x08, 3, 0, 8, 0)); // buffer_load_ubyte v3, v0
    body.extend(s_buffer_load_dword(16, 8, 4));
    body.push(0x7E08_0210); // v_mov_b32 v4, s16
    body.extend(mubuf_offen(0x1c, 2, 6, 12, 0)); // buffer_store_dword v2, v6
    body.extend(mubuf_offen(0x1c, 3, 6, 12, 64));
    body.extend(mubuf_offen(0x1c, 4, 6, 12, 128));
    body.extend(mubuf_offen(0x18, 3, 0, 12, 192)); // buffer_store_byte v3, v0
    body
}

fn shader() -> super::HostShader {
    let used = vec![table_buffer(ResourceType::Srv, 0), table_buffer(ResourceType::Uav, 1)];
    build_table_typed_cs(&program(), used).expect("lower")
}

/// A program reading or writing a table's buffer as raw bytes reads the bias
/// from the table of strides (bound for tables only, not the whole heap).
#[test]
fn raw_table_accesses_read_the_table_of_strides() {
    let shader = shader();
    assert!(shader.root_srvs.contains(&super::SLOT_TABLE_STRIDES), "{:?}", shader.root_srvs);
    assert!(!shader.root_srvs.contains(&super::SLOT_STRIDES), "{:?}", shader.root_srvs);
    for u in &shader.user_data {
        assert_eq!(u.root, RootType::Table, "{u:?}");
    }
}

/// The bytes the console reads and writes, with the input's view starting
/// `input_bias` bytes before the title's buffer and the output's `output_bias`
/// bytes before: the dword loads and stores drop the two low bits of the
/// title's address, as the console's do.
#[test]
fn a_biased_view_reads_and_writes_the_titles_bytes() {
    let shader = shader();
    let _serial = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // The host buffer's bytes (the view's from its 16-byte line).
    let bytes: Vec<u8> = (0..256u32).map(|i| (i * 37 + 11) as u8).collect();
    let input: Vec<u32> = bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let dword_at = |at: u32| input[(at / 4) as usize];
    let mut ran = false;
    for (input_bias, output_bias) in [(0u32, 0u32), (4, 12), (12, 0), (13, 12), (1, 4)] {
        // What the console's program leaves in its output, as the host's view
        // of it holds it (`output_bias` bytes in).
        let mut want = vec![0u8; 256];
        let mut put = |at: u32, x: u32| {
            let at = ((output_bias + at) & !3) as usize;
            want[at..at + 4].copy_from_slice(&x.to_le_bytes());
        };
        let scalar = dword_at((input_bias + 4) & !3);
        for t in 0..4 {
            put(4 * t, dword_at((input_bias + 4 * t) & !3));
            put(64 + 4 * t, u32::from(bytes[(input_bias + t) as usize]));
            put(128 + 4 * t, scalar);
        }
        for t in 0..4 {
            want[(output_bias + 192 + t) as usize] = bytes[(input_bias + t) as usize];
        }
        let want: Vec<u32> = want.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let strides = vec![1 | input_bias << super::VIEW_BIAS_SHIFT, 1 | output_bias << super::VIEW_BIAS_SHIFT];
        for (backend, warp) in [("hardware", false), ("warp", true)] {
            let host = match Host::new(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {backend} device ({e}); skipped");
                    continue;
                }
            };
            let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
            let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            let views = [View::Buffer { data: &input, stride: Stride::Raw }, View::RawUav(64)];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud)), (1, Root::View { srv: true, data: strides.clone() })],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{backend}: dispatch failed: {e}"));
            assert_eq!(out[0], want, "{backend}: input bias {input_bias}, output bias {output_bias}");
            ran = true;
        }
    }
    if !ran {
        eprintln!("no device: nothing ran");
    }
}
