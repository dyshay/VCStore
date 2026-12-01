//! The side file a recorder writes beside a trace: what the trace has no record for.
//!
//! The census recorder (`VIctory`'s memory trace) writes `<name>.vcsmemx` beside
//! `<name>.vcsmem`, on the same clock and with the same record layout as the trace (a tag
//! byte, the nanoseconds since the previous record of the same file, LEB128 fields; header
//! `VCSMEMX`, version 1). Like the trace, it holds no title bytes: frames, how many bytes
//! the recorder's own `mem` landed, which code first touched a landed page, writes a
//! submission cannot name, and where memory came from.
//!
//! The replay needs one thing from it: the writes a submission cannot name (a shader that
//! stores through views it picks from a heap). The version-1 trace lists the buffers found
//! written so among the submission's writes; [`WithSide`] takes them out again and gives
//! the submission as [`Event::SubmitUnnamed`], so part 1's safety rule applies to them.
//! The rest is counted ([`SideSummary`]), to set the replay's figures beside the run's.

use std::collections::HashMap;
use std::fmt;
use std::io::{self, Read, Write};

use crate::iface::Fence;
use crate::range_map::RangeMap;
use crate::span::{Addr, Span};
use crate::trace::{Event, Record, TraceError, put, put_span};

/// The header of a side file.
pub const SIDE_MAGIC: [u8; 8] = *b"VCSMEMX\x01";

/// Largest count of spans in one record a reader accepts.
const MAX_LIST: u64 = 1 << 20;

/// One thing the side file tells.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Side {
    /// A frame ended (its number, from 1).
    Frame(u64),
    /// Bytes the recorder's `mem` landed in a run of 64 KiB blocks since the last
    /// retirement, and how many.
    Landed {
        /// The blocks.
        blocks: Span,
        /// The bytes landed in them.
        bytes: u64,
    },
    /// The first touch of a landed 4 KiB page ([`touch`] bits).
    LandTouch {
        /// The page.
        page: Addr,
        /// Who touched it, and how.
        who: u8,
    },
    /// A submission whose commands store through views they pick from a heap.
    Unnamed {
        /// The submission.
        fence: Fence,
        /// What was found written so (also among the trace record's writes).
        found: Vec<Span>,
        /// What was looked at to find it.
        looked: Vec<Span>,
    },
    /// A resource of a kind (the recorder's kind bits) placed on a range.
    Resource {
        /// Where.
        span: Span,
        /// Its kind.
        kind: u32,
    },
    /// Memory the title asked for, with the protection it asked and [`origin`] bits.
    Origin {
        /// Where.
        span: Span,
        /// The protection asked.
        protect: u32,
        /// How it was made.
        origin: u8,
    },
    /// The memory type an allocation asked for.
    MemType {
        /// Where.
        span: Span,
        /// The type.
        memtype: u32,
        /// From a reservation of the recorder's own.
        heap: bool,
    },
    /// Asked for write-combined after it was made.
    WriteCombined(Span),
    /// Records the recorder had no room for, since the last such record.
    Dropped(u64),
}

/// Bits of [`Side::LandTouch`].
pub mod touch {
    /// A write (else a read).
    pub const WRITE: u8 = 1;
    /// By the recorder's own code (else the title's).
    pub const OURS: u8 = 2;
}

/// Bits of [`Side::Origin`].
pub mod origin {
    /// A placeholder (reserved, to be filled by views).
    pub const PLACEHOLDER: u8 = 1;
    /// Committed.
    pub const COMMITTED: u8 = 2;
    /// Under write-watch.
    pub const WRITE_WATCHED: u8 = 4;
}

mod tag {
    pub const FRAME: u8 = 1;
    pub const LANDED: u8 = 2;
    pub const LAND_TOUCH: u8 = 3;
    pub const UNNAMED: u8 = 4;
    pub const RESOURCE: u8 = 5;
    pub const ORIGIN: u8 = 6;
    pub const MEMTYPE: u8 = 7;
    pub const WRITE_COMBINED: u8 = 8;
    pub const DROPPED: u8 = 9;
}

/// A side record and when it happened (the trace's clock).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SideRecord {
    /// Nanoseconds since the trace began.
    pub nanos: u64,
    /// What it tells.
    pub side: Side,
}

fn put_spans(out: &mut Vec<u8>, spans: &[Span]) {
    put(out, spans.len() as u64);
    for &s in spans {
        put_span(out, s);
    }
}

fn encode(side: &Side, out: &mut Vec<u8>) {
    match side {
        Side::Frame(n) => {
            out.push(tag::FRAME);
            put(out, *n);
        }
        Side::Landed { blocks, bytes } => {
            out.push(tag::LANDED);
            put_span(out, *blocks);
            put(out, *bytes);
        }
        Side::LandTouch { page, who } => {
            out.push(tag::LAND_TOUCH);
            put(out, *page);
            out.push(*who);
        }
        Side::Unnamed {
            fence,
            found,
            looked,
        } => {
            out.push(tag::UNNAMED);
            put(out, fence.0);
            put_spans(out, found);
            put_spans(out, looked);
        }
        Side::Resource { span, kind } => {
            out.push(tag::RESOURCE);
            put_span(out, *span);
            put(out, u64::from(*kind));
        }
        Side::Origin {
            span,
            protect,
            origin,
        } => {
            out.push(tag::ORIGIN);
            put_span(out, *span);
            put(out, u64::from(*protect));
            out.push(*origin);
        }
        Side::MemType {
            span,
            memtype,
            heap,
        } => {
            out.push(tag::MEMTYPE);
            put_span(out, *span);
            put(out, u64::from(*memtype));
            out.push(u8::from(*heap));
        }
        Side::WriteCombined(s) => {
            out.push(tag::WRITE_COMBINED);
            put_span(out, *s);
        }
        Side::Dropped(n) => {
            out.push(tag::DROPPED);
            put(out, *n);
        }
    }
}

/// Writes side records (tests, and recorders written against this crate).
#[derive(Debug)]
pub struct SideWriter<W: Write> {
    out: W,
    last: u64,
    buf: Vec<u8>,
}

impl<W: Write> SideWriter<W> {
    /// Starts a side file on `out` (writes the header).
    pub fn new(mut out: W) -> io::Result<Self> {
        out.write_all(&SIDE_MAGIC)?;
        Ok(Self {
            out,
            last: 0,
            buf: Vec::new(),
        })
    }

    /// Appends one record. Times must not go back; one that does is written as no delay.
    pub fn write(&mut self, record: &SideRecord) -> io::Result<()> {
        self.buf.clear();
        encode(&record.side, &mut self.buf);
        let delta = record.nanos.saturating_sub(self.last);
        self.last = self.last.max(record.nanos);
        let mut rec = Vec::with_capacity(self.buf.len() + 10);
        rec.push(self.buf[0]);
        put(&mut rec, delta);
        rec.extend_from_slice(&self.buf[1..]);
        self.out.write_all(&rec)
    }

    /// Flushes and gives the writer back.
    pub fn finish(mut self) -> io::Result<W> {
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Reads side records; an iterator of records that stops after the first error.
#[derive(Debug)]
pub struct SideReader<R: Read> {
    input: R,
    nanos: u64,
    failed: bool,
}

impl<R: Read> SideReader<R> {
    /// Opens a side file on `input` (reads and checks the header).
    pub fn new(mut input: R) -> Result<Self, TraceError> {
        let mut magic = [0; 8];
        input.read_exact(&mut magic).map_err(|e| match e.kind() {
            io::ErrorKind::UnexpectedEof => TraceError::BadHeader,
            _ => TraceError::Io(e),
        })?;
        if magic != SIDE_MAGIC {
            return Err(TraceError::BadHeader);
        }
        Ok(Self {
            input,
            nanos: 0,
            failed: false,
        })
    }

    fn byte(&mut self) -> Result<Option<u8>, TraceError> {
        let mut b = [0; 1];
        loop {
            match self.input.read(&mut b) {
                Ok(0) => return Ok(None),
                Ok(_) => return Ok(Some(b[0])),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(TraceError::Io(e)),
            }
        }
    }

    fn need(&mut self) -> Result<u8, TraceError> {
        self.byte()?.ok_or(TraceError::Truncated)
    }

    fn var(&mut self) -> Result<u64, TraceError> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.need()?;
            let part = u64::from(b & 0x7f);
            if shift == 63 && part > 1 {
                return Err(TraceError::Bad("varint overflows"));
            }
            v |= part << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(TraceError::Bad("varint too long"))
    }

    fn var32(&mut self) -> Result<u32, TraceError> {
        u32::try_from(self.var()?).map_err(|_| TraceError::Bad("value too large"))
    }

    fn span(&mut self) -> Result<Span, TraceError> {
        let start = self.var()?;
        let len = self.var()?;
        Span::at(start, len).ok_or(TraceError::Bad("span passes the end of the address space"))
    }

    fn spans(&mut self) -> Result<Vec<Span>, TraceError> {
        let n = self.var()?;
        if n > MAX_LIST {
            return Err(TraceError::Bad("list too long"));
        }
        let mut out = Vec::with_capacity((n as usize).min(1024));
        for _ in 0..n {
            out.push(self.span()?);
        }
        Ok(out)
    }

    fn side(&mut self, tag: u8) -> Result<Side, TraceError> {
        Ok(match tag {
            tag::FRAME => Side::Frame(self.var()?),
            tag::LANDED => Side::Landed {
                blocks: self.span()?,
                bytes: self.var()?,
            },
            tag::LAND_TOUCH => Side::LandTouch {
                page: self.var()?,
                who: self.need()?,
            },
            tag::UNNAMED => Side::Unnamed {
                fence: Fence(self.var()?),
                found: self.spans()?,
                looked: self.spans()?,
            },
            tag::RESOURCE => Side::Resource {
                span: self.span()?,
                kind: self.var32()?,
            },
            tag::ORIGIN => Side::Origin {
                span: self.span()?,
                protect: self.var32()?,
                origin: self.need()?,
            },
            tag::MEMTYPE => Side::MemType {
                span: self.span()?,
                memtype: self.var32()?,
                heap: self.need()? != 0,
            },
            tag::WRITE_COMBINED => Side::WriteCombined(self.span()?),
            tag::DROPPED => Side::Dropped(self.var()?),
            _ => return Err(TraceError::Bad("unknown side tag")),
        })
    }

    fn record(&mut self) -> Result<Option<SideRecord>, TraceError> {
        let Some(tag) = self.byte()? else {
            return Ok(None);
        };
        let delta = self.var()?;
        self.nanos = self.nanos.saturating_add(delta);
        let side = self.side(tag)?;
        Ok(Some(SideRecord {
            nanos: self.nanos,
            side,
        }))
    }
}

impl<R: Read> Iterator for SideReader<R> {
    type Item = Result<SideRecord, TraceError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        let r = self.record().transpose();
        if matches!(r, Some(Err(_))) {
            self.failed = true;
        }
        r
    }
}

/// What the side file told, in aggregate (counts and byte totals only).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct SideSummary {
    /// Side records read.
    pub records: u64,
    /// Frames (the last frame number).
    pub frames: u64,
    /// Bytes the recorder's `mem` landed.
    pub landed_bytes: u64,
    /// First touches of landed pages: by the title, reads and writes; by the recorder's
    /// code, reads and writes.
    pub touches: [u64; 4],
    /// Submissions that store through views they pick.
    pub unnamed_subs: u64,
    /// Of those, the ones where something was found written.
    pub unnamed_found_subs: u64,
    /// Bytes found written so (summed over submissions).
    pub unnamed_found_bytes: u64,
    /// Bytes looked at to find them (summed over submissions).
    pub unnamed_looked_bytes: u64,
    /// Unnamed records whose submission was not in the trace when it was told.
    pub unnamed_orphans: u64,
    /// Resources placed.
    pub resources: u64,
    /// Memory asked for, and how much of it under write-watch.
    pub origins: u64,
    /// Bytes asked for under write-watch.
    pub watched_bytes: u64,
    /// Memory types told.
    pub memtypes: u64,
    /// Write-combined requests.
    pub write_combined: u64,
    /// Records the recorder dropped (the trace misses that many).
    pub dropped: u64,
    /// The first error in the side file, if it is damaged (the trace goes on without it).
    pub error: Option<String>,
}

impl SideSummary {
    fn take(&mut self, side: &Side) {
        self.records += 1;
        match side {
            Side::Frame(n) => self.frames = self.frames.max(*n),
            Side::Landed { bytes, .. } => self.landed_bytes += bytes,
            Side::LandTouch { who, .. } => {
                self.touches[usize::from(who & (touch::WRITE | touch::OURS))] += 1;
            }
            Side::Unnamed { found, looked, .. } => {
                self.unnamed_subs += 1;
                self.unnamed_found_subs += u64::from(!found.is_empty());
                self.unnamed_found_bytes += found.iter().map(|s| s.len()).sum::<u64>();
                self.unnamed_looked_bytes += looked.iter().map(|s| s.len()).sum::<u64>();
            }
            Side::Resource { .. } => self.resources += 1,
            Side::Origin { span, origin, .. } => {
                self.origins += 1;
                if origin & origin::WRITE_WATCHED != 0 {
                    self.watched_bytes += span.len();
                }
            }
            Side::MemType { .. } => self.memtypes += 1,
            Side::WriteCombined(_) => self.write_combined += 1,
            Side::Dropped(n) => self.dropped += n,
        }
    }
}

impl fmt::Display for SideSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "side records: {}", self.records)?;
        writeln!(f, "frames: {}", self.frames)?;
        writeln!(f, "landed by the recorder: {} bytes", self.landed_bytes)?;
        writeln!(
            f,
            "first touches of landed pages: title read {}, title write {}, ours read {}, ours write {}",
            self.touches[0], self.touches[1], self.touches[2], self.touches[3]
        )?;
        writeln!(
            f,
            "unnamed: {} submissions, {} with writes found ({} bytes found, {} bytes looked at), {} orphans",
            self.unnamed_subs,
            self.unnamed_found_subs,
            self.unnamed_found_bytes,
            self.unnamed_looked_bytes,
            self.unnamed_orphans
        )?;
        writeln!(
            f,
            "resources {}, origins {} ({} bytes write-watched), memory types {}, write-combined {}",
            self.resources, self.origins, self.watched_bytes, self.memtypes, self.write_combined
        )?;
        write!(f, "dropped by the recorder: {}", self.dropped)?;
        if let Some(e) = &self.error {
            write!(f, "\nside file damaged: {e}")?;
        }
        Ok(())
    }
}

/// The parts of `spans` that `minus` does not cover, in order.
fn subtract(spans: &[Span], minus: &[Span]) -> Vec<Span> {
    let mut m: RangeMap<()> = RangeMap::new();
    for &s in spans {
        m.insert(s, ());
    }
    for &s in minus {
        m.remove(s);
    }
    m.pieces().map(|(s, ())| s).collect()
}

/// A trace with its side file merged in: an iterator of trace records, as
/// [`TraceReader`](crate::trace::TraceReader) gives them, where a submission the side file
/// says stores through picked views becomes [`Event::SubmitUnnamed`] (the writes found so
/// taken out of its named writes). Side records up to each trace record's time are read
/// before it; what they tell is summed in [`summary`](Self::summary).
#[derive(Debug)]
pub struct WithSide<I, R: Read> {
    main: I,
    side: Option<SideReader<R>>,
    next: Option<SideRecord>,
    /// Unnamed records not matched with their submission yet, by fence.
    unnamed: HashMap<Fence, Vec<Span>>,
    summary: SideSummary,
}

impl<I, R> WithSide<I, R>
where
    I: Iterator<Item = Result<Record, TraceError>>,
    R: Read,
{
    /// `main`, merged with the side file `side` (`None`: no side file; the trace goes
    /// through as it is).
    pub fn new(main: I, side: Option<SideReader<R>>) -> Self {
        Self {
            main,
            side,
            next: None,
            unnamed: HashMap::new(),
            summary: SideSummary::default(),
        }
    }

    /// What the side file told so far.
    pub const fn summary(&self) -> &SideSummary {
        &self.summary
    }

    /// Reads side records up to `nanos`.
    fn catch_up(&mut self, nanos: u64) {
        loop {
            if self.next.is_none() {
                let Some(reader) = self.side.as_mut() else {
                    return;
                };
                match reader.next() {
                    None => {
                        self.side = None;
                        return;
                    }
                    Some(Err(e)) => {
                        self.summary.error = Some(e.to_string());
                        self.side = None;
                        return;
                    }
                    Some(Ok(r)) => self.next = Some(r),
                }
            }
            match self.next.take() {
                Some(r) if r.nanos <= nanos => {
                    self.summary.take(&r.side);
                    if let Side::Unnamed { fence, found, .. } = r.side {
                        self.unnamed.insert(fence, found);
                    }
                }
                other => {
                    self.next = other;
                    return;
                }
            }
        }
    }

    /// Reads what is left of the side file (after the trace's last record).
    pub fn finish(&mut self) {
        self.catch_up(u64::MAX);
        self.summary.unnamed_orphans += self.unnamed.len() as u64;
        self.unnamed.clear();
    }
}

impl<I, R> Iterator for WithSide<I, R>
where
    I: Iterator<Item = Result<Record, TraceError>>,
    R: Read,
{
    type Item = Result<Record, TraceError>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut record = match self.main.next()? {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
        };
        self.catch_up(record.nanos);
        if let Event::Submit(sub) = &mut record.event {
            if let Some(found) = self.unnamed.remove(&sub.fence) {
                let mut sub = std::mem::take(sub);
                sub.writes = subtract(&sub.writes, &found);
                record.event = Event::SubmitUnnamed {
                    sub,
                    unnamed: found,
                };
            }
            // An unnamed record for an earlier fence can no longer meet its submission.
            let fence = match &record.event {
                Event::Submit(s) | Event::SubmitUnnamed { sub: s, .. } => s.fence,
                _ => Fence(0),
            };
            let before = self.unnamed.len();
            self.unnamed.retain(|f, _| *f > fence);
            self.summary.unnamed_orphans += (before - self.unnamed.len()) as u64;
        }
        Some(Ok(record))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iface::{Label, Submission};
    use crate::trace::{TraceReader, TraceWriter};

    fn s(a: u64, b: u64) -> Span {
        Span::new(a, b)
    }

    fn every_side() -> Vec<Side> {
        vec![
            Side::Frame(1),
            Side::Landed {
                blocks: s(0x10_0000, 0x12_0000),
                bytes: 4096,
            },
            Side::LandTouch {
                page: 0x10_1000,
                who: touch::WRITE | touch::OURS,
            },
            Side::Unnamed {
                fence: Fence(11),
                found: vec![s(0, 64)],
                looked: vec![s(0, 0x1000), s(0x2000, 0x3000)],
            },
            Side::Resource {
                span: s(0, 0x1_0000),
                kind: 1 << 3,
            },
            Side::Origin {
                span: s(0, 0x1_0000),
                protect: 0x404,
                origin: origin::COMMITTED | origin::WRITE_WATCHED,
            },
            Side::MemType {
                span: s(0, 8),
                memtype: 3,
                heap: true,
            },
            Side::WriteCombined(s(0, 8)),
            Side::Dropped(9),
        ]
    }

    fn side_bytes(records: &[SideRecord]) -> Vec<u8> {
        let mut w = SideWriter::new(Vec::new()).unwrap();
        for r in records {
            w.write(r).unwrap();
        }
        w.finish().unwrap()
    }

    #[test]
    fn every_side_record_round_trips() {
        let records: Vec<SideRecord> = every_side()
            .into_iter()
            .enumerate()
            .map(|(i, side)| SideRecord {
                nanos: i as u64 * 7,
                side,
            })
            .collect();
        let bytes = side_bytes(&records);
        let back: Vec<SideRecord> = SideReader::new(bytes.as_slice())
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(back, records);
    }

    /// The recorder's own golden bytes for the records it writes (its encoding, read here).
    #[test]
    fn the_recorders_layout_reads_back() {
        let bytes: &[u8] = &[
            b'V', b'C', b'S', b'M', b'E', b'M', b'X', 1, //
            1, 5, 1, // frame 1 at +5
            2, 0, 0x80, 0x80, 0x04, 0x80, 0x80, 0x04, 0x6e, // landed 0x10000+0x10000, 110
            3, 1, 0x80, 0x80, 0x04, 0, // title read of 0x10000
            4, 0, 3, 1, 0, 0x40, 0, // unnamed fence 3: found 0..0x40, looked none
            9, 2, 4, // dropped 4 at +2
        ];
        let back: Vec<SideRecord> = SideReader::new(bytes)
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            back.iter().map(|r| r.side.clone()).collect::<Vec<_>>(),
            vec![
                Side::Frame(1),
                Side::Landed {
                    blocks: s(0x1_0000, 0x2_0000),
                    bytes: 110
                },
                Side::LandTouch {
                    page: 0x1_0000,
                    who: 0
                },
                Side::Unnamed {
                    fence: Fence(3),
                    found: vec![s(0, 0x40)],
                    looked: vec![]
                },
                Side::Dropped(4),
            ]
        );
        assert_eq!(back.last().unwrap().nanos, 8);
    }

    #[test]
    fn damaged_side_files_are_refused() {
        assert!(matches!(
            SideReader::new(&b"VCSMEM\x00\x01"[..]),
            Err(TraceError::BadHeader)
        ));
        let bytes = side_bytes(&[SideRecord {
            nanos: 1,
            side: Side::Unnamed {
                fence: Fence(1),
                found: vec![s(0, 8)],
                looked: vec![],
            },
        }]);
        let mut r = SideReader::new(&bytes[..bytes.len() - 2]).unwrap();
        assert!(matches!(r.next(), Some(Err(TraceError::Truncated))));
        assert!(r.next().is_none());
        let mut bad = SIDE_MAGIC.to_vec();
        bad.extend([42, 0]);
        assert!(matches!(
            SideReader::new(bad.as_slice()).unwrap().next(),
            Some(Err(TraceError::Bad(_)))
        ));
    }

    fn sub(fence: u64, writes: Vec<Span>) -> Event {
        Event::Submit(Submission {
            fence: Fence(fence),
            reads: vec![s(0x9000, 0xa000)],
            writes,
            labels: vec![Label {
                at: 0x100,
                bytes: 8,
                value: 0,
            }],
        })
    }

    #[test]
    fn unnamed_writes_are_taken_out_of_their_submission() {
        let main = vec![
            Record {
                nanos: 10,
                event: sub(1, vec![s(0x1000, 0x3000)]),
            },
            Record {
                nanos: 20,
                event: sub(2, vec![s(0x4000, 0x5000)]),
            },
            Record {
                nanos: 30,
                event: Event::Retire(Fence(2)),
            },
        ];
        let side = vec![
            SideRecord {
                nanos: 5,
                side: Side::Frame(1),
            },
            // Told at the submission's own time, after it.
            SideRecord {
                nanos: 10,
                side: Side::Unnamed {
                    fence: Fence(1),
                    found: vec![s(0x2000, 0x2800)],
                    looked: vec![s(0x2000, 0x8000)],
                },
            },
            SideRecord {
                nanos: 30,
                side: Side::Landed {
                    blocks: s(0, 0x1_0000),
                    bytes: 0x1000,
                },
            },
            // After the trace's end, and for no submission it holds.
            SideRecord {
                nanos: 40,
                side: Side::Unnamed {
                    fence: Fence(9),
                    found: vec![],
                    looked: vec![s(0, 8)],
                },
            },
        ];
        let mut w = TraceWriter::new(Vec::new()).unwrap();
        for r in &main {
            w.write(r).unwrap();
        }
        let main_bytes = w.finish().unwrap();
        let side_bytes = side_bytes(&side);
        let mut merged = WithSide::new(
            TraceReader::new(main_bytes.as_slice()).unwrap(),
            Some(SideReader::new(side_bytes.as_slice()).unwrap()),
        );
        let out: Vec<Record> = merged.by_ref().collect::<Result<_, _>>().unwrap();
        merged.finish();
        let Event::SubmitUnnamed {
            sub: first,
            unnamed,
        } = &out[0].event
        else {
            panic!("not unnamed: {}", out[0].event)
        };
        assert_eq!(first.writes, vec![s(0x1000, 0x2000), s(0x2800, 0x3000)]);
        assert_eq!(unnamed, &vec![s(0x2000, 0x2800)]);
        assert_eq!(first.labels.len(), 1);
        assert_eq!(out[1].event, sub(2, vec![s(0x4000, 0x5000)]));
        let sum = merged.summary();
        assert_eq!(sum.records, 4);
        assert_eq!(sum.frames, 1);
        assert_eq!(sum.landed_bytes, 0x1000);
        assert_eq!(
            (
                sum.unnamed_subs,
                sum.unnamed_found_subs,
                sum.unnamed_orphans
            ),
            (2, 1, 1)
        );
        assert_eq!(sum.unnamed_looked_bytes, 0x6000 + 8);

        // With no side file, the trace goes through untouched.
        let plain: Vec<Record> = WithSide::new(
            TraceReader::new(main_bytes.as_slice()).unwrap(),
            None::<SideReader<&[u8]>>,
        )
        .collect::<Result<_, _>>()
        .unwrap();
        assert_eq!(plain, main);
    }
}
