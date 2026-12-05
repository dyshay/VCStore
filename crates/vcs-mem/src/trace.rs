//! A trace of `mem`'s interface calls, for the replay.
//!
//! A trace says what was called, on which addresses and sizes, and when; **never what the
//! bytes were** (`docs/asset-policy.md`: no title data). Label values are left out for the
//! same reason. The replay puts synthetic bytes where the title's were.
//!
//! Two kinds of record:
//! - the calls of [`Mem`], as the HLE and the graph made them;
//! - what was observed besides: the title's CPU writing or reading a range (from the
//!   census's watch). The replay needs them to make CPU writes happen and to compare what
//!   the CPU would read.
//!
//! Format: an 8-byte header (`VCSMEM`, 0, version), then records. Each record is a tag
//! byte, the nanoseconds since the previous record and its fields, all integers as LEB128
//! varints. A 10-minute trace of ~60,000 list calls a frame stays small because it holds
//! submissions, not list calls.
//!
//! Version 2 adds records and changes none, so a version-1 file reads as it was written
//! (the writer always writes version 2):
//! - [`Event::SubmitUnnamed`]: a submission with card writes the graph cannot name (part
//!   1's safety rule), kept apart from the writes it names;
//! - [`Event::CpuAccess`]: a CPU access with the address it went through (the view: one
//!   physical page shows at several addresses, and guards and write-watch are per view),
//!   and, for a read, whether a card write in flight covered the bytes (a race the title
//!   ran on the console too: the replay does not count it as a difference).

use std::fmt;
use std::io::{self, Read, Write};
use std::time::Instant;

use crate::class::ClassCounters;
use crate::iface::{
    Attrs, CpuCaching, Fence, GpuAccess, KernelWrite, Label, LockId, Mem, MemError, Protection,
    SectionId, Submission, UseHint,
};
use crate::span::{Addr, Backing, PhysSpan, Span};

/// The header of a trace file, as written now (version 2).
pub const MAGIC: [u8; 8] = *b"VCSMEM\x00\x02";

/// The header of a version-1 trace (read, never written).
pub const MAGIC_V1: [u8; 8] = *b"VCSMEM\x00\x01";

/// Largest count of spans or labels in one submission a reader accepts (a guard against
/// a damaged file asking for gigabytes).
const MAX_LIST: u64 = 1 << 20;

/// One thing that happened.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Event {
    /// [`Mem::reserve`].
    Reserve(Span),
    /// [`Mem::release`].
    Release(Span),
    /// [`Mem::section_created`].
    SectionCreated {
        /// The section.
        section: SectionId,
        /// Its size.
        bytes: u64,
    },
    /// [`Mem::section_gone`].
    SectionGone(SectionId),
    /// [`Mem::map_view`].
    MapView {
        /// Where.
        span: Span,
        /// Of which section.
        section: SectionId,
        /// From which offset.
        offset: u64,
        /// With what protection.
        prot: Protection,
    },
    /// [`Mem::unmap`].
    Unmap(Span),
    /// [`Mem::protect`].
    Protect(Span, Protection),
    /// [`Mem::allocate`].
    Allocate(Span, Attrs),
    /// [`Mem::set_attrs`].
    SetAttrs(Span, Attrs),
    /// [`Mem::free`].
    Free(Span),
    /// [`Mem::kernel_write_begin`], with the token it gave.
    KernelWriteBegin {
        /// The token's number.
        id: u64,
        /// What the kernel writes.
        span: Span,
    },
    /// [`Mem::kernel_write_end`].
    KernelWriteEnd(u64),
    /// [`Mem::kernel_wrote`].
    KernelWrote(Span),
    /// [`Mem::lock`], with the lock it gave.
    Lock {
        /// The lock's number.
        id: u64,
        /// What it holds.
        span: Span,
    },
    /// [`Mem::unlock`].
    Unlock(u64),
    /// [`Mem::submit`]; label values are not kept (read back as 0).
    Submit(Submission),
    /// [`Mem::retire`].
    Retire(Fence),
    /// [`Mem::retire_one`] (version 2).
    RetireOne(Fence),
    /// [`Mem::settle`].
    Settle(Span),
    /// Observed: the title's CPU wrote the range.
    CpuWrite(Span),
    /// Observed: the title's CPU read the range.
    CpuRead(Span),
    /// [`Mem::map_pages`]. Page numbers are the OS's handles for the title's pages, not
    /// title data.
    MapPages {
        /// Where.
        at: Addr,
        /// Which pages, in order.
        pages: Vec<u64>,
        /// With what protection.
        prot: Protection,
    },
    /// [`Mem::pages_freed`].
    PagesFreed(Vec<u64>),
    /// [`Mem::kernel_wrote_phys`].
    KernelWrotePhys(PhysSpan),
    /// [`ClassMem::submit_with_unnamed`](crate::classed::ClassMem::submit_with_unnamed)
    /// (version 2): a submission whose commands also write ranges the graph cannot name.
    /// `unnamed` are the ranges such writes may reach; they are not in `sub.writes`. A
    /// `mem` with no notion of unnamed writes takes them as declared writes.
    SubmitUnnamed {
        /// The submission, with its named writes.
        sub: Submission,
        /// What its unnamed writes may reach.
        unnamed: Vec<Span>,
    },
    /// Observed (version 2): the title's CPU accessed memory.
    CpuAccess(CpuAccess),
}

/// A CPU access as version 2 records it ([`Event::CpuAccess`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CpuAccess {
    /// The bytes, at the address the recorder knows them by.
    pub span: Span,
    /// The address the CPU went through: the start of the same bytes in the view it used.
    /// Equal to `span.start` when that is the view.
    pub via: Addr,
    /// A write (else a read).
    pub write: bool,
    /// A read made while a card write in flight covered some of the bytes: the title
    /// raced the card, so what it read is not defined and is not compared.
    pub racing: bool,
}

impl CpuAccess {
    /// The range the CPU touched, in the view it went through.
    #[must_use]
    pub fn touched(&self) -> Span {
        Span::at(self.via, self.span.len()).unwrap_or(self.span)
    }
}

/// An event and when it happened.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Record {
    /// Nanoseconds since the trace began.
    pub nanos: u64,
    /// What happened.
    pub event: Event,
}

/// Why a trace could not be read.
#[derive(Debug)]
pub enum TraceError {
    /// Reading failed.
    Io(io::Error),
    /// Not a trace, or another version.
    BadHeader,
    /// The file ends inside a record.
    Truncated,
    /// A record is malformed.
    Bad(&'static str),
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "trace: {e}"),
            Self::BadHeader => f.write_str("trace: not a vcs-mem trace of this version"),
            Self::Truncated => f.write_str("trace: ends inside a record"),
            Self::Bad(what) => write!(f, "trace: bad record ({what})"),
        }
    }
}

impl std::error::Error for TraceError {}

mod tag {
    pub const RESERVE: u8 = 1;
    pub const RELEASE: u8 = 2;
    pub const SECTION_CREATED: u8 = 3;
    pub const SECTION_GONE: u8 = 4;
    pub const MAP_VIEW: u8 = 5;
    pub const UNMAP: u8 = 6;
    pub const PROTECT: u8 = 7;
    pub const ALLOCATE: u8 = 8;
    pub const SET_ATTRS: u8 = 9;
    pub const FREE: u8 = 10;
    pub const KERNEL_BEGIN: u8 = 11;
    pub const KERNEL_END: u8 = 12;
    pub const KERNEL_WROTE: u8 = 13;
    pub const LOCK: u8 = 14;
    pub const UNLOCK: u8 = 15;
    pub const SUBMIT: u8 = 16;
    pub const RETIRE: u8 = 17;
    pub const SETTLE: u8 = 18;
    pub const CPU_WRITE: u8 = 19;
    pub const CPU_READ: u8 = 20;
    pub const MAP_PAGES: u8 = 21;
    pub const PAGES_FREED: u8 = 22;
    pub const KERNEL_WROTE_PHYS: u8 = 23;
    /// Version 2 from here.
    pub const FIRST_V2: u8 = 24;
    pub const SUBMIT_UNNAMED: u8 = 24;
    pub const CPU_ACCESS: u8 = 25;
    pub const RETIRE_ONE: u8 = 26;
}

/// Bits of a [`CpuAccess`] record.
mod access {
    pub const WRITE: u8 = 1;
    pub const RACING: u8 = 2;
    pub const VIA: u8 = 4;
}

pub(crate) fn put(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

pub(crate) fn put_span(out: &mut Vec<u8>, s: Span) {
    put(out, s.start);
    put(out, s.len());
}

fn put_attrs(out: &mut Vec<u8>, a: Attrs) {
    let gpu = GpuAccess::ALL.iter().position(|&g| g == a.gpu).unwrap_or(0) as u8;
    let cpu = CpuCaching::ALL
        .iter()
        .position(|&c| c == a.cpu)
        .unwrap_or(0) as u8;
    let flags =
        u8::from(a.gpu_execute) | (u8::from(a.coherent) << 1) | (u8::from(a.gpu_uncached) << 2);
    out.push(gpu | (cpu << 2) | (flags << 4));
    out.push(UseHint::ALL.iter().position(|&h| h == a.hint).unwrap_or(0) as u8);
}

fn put_phys(out: &mut Vec<u8>, p: PhysSpan) {
    match p.backing {
        Backing::Pages => out.push(0),
        Backing::Section(n) => {
            out.push(1);
            put(out, n);
        }
        Backing::Private(n) => {
            out.push(2);
            put(out, n);
        }
    }
    put_span(out, p.span);
}

fn put_pages(out: &mut Vec<u8>, pages: &[u64]) {
    put(out, pages.len() as u64);
    for &n in pages {
        put(out, n);
    }
}

fn put_submission(out: &mut Vec<u8>, sub: &Submission) {
    put(out, sub.fence.0);
    for list in [&sub.reads, &sub.writes] {
        put(out, list.len() as u64);
        for &s in list {
            put_span(out, s);
        }
    }
    put(out, sub.labels.len() as u64);
    for l in &sub.labels {
        put(out, l.at);
        out.push(l.bytes);
    }
}

fn encode(event: &Event, out: &mut Vec<u8>) {
    match event {
        Event::Reserve(s) => {
            out.push(tag::RESERVE);
            put_span(out, *s);
        }
        Event::Release(s) => {
            out.push(tag::RELEASE);
            put_span(out, *s);
        }
        Event::SectionCreated { section, bytes } => {
            out.push(tag::SECTION_CREATED);
            put(out, *section);
            put(out, *bytes);
        }
        Event::SectionGone(id) => {
            out.push(tag::SECTION_GONE);
            put(out, *id);
        }
        Event::MapView {
            span,
            section,
            offset,
            prot,
        } => {
            out.push(tag::MAP_VIEW);
            put_span(out, *span);
            put(out, *section);
            put(out, *offset);
            out.push(prot.bits());
        }
        Event::Unmap(s) => {
            out.push(tag::UNMAP);
            put_span(out, *s);
        }
        Event::Protect(s, p) => {
            out.push(tag::PROTECT);
            put_span(out, *s);
            out.push(p.bits());
        }
        Event::Allocate(s, a) => {
            out.push(tag::ALLOCATE);
            put_span(out, *s);
            put_attrs(out, *a);
        }
        Event::SetAttrs(s, a) => {
            out.push(tag::SET_ATTRS);
            put_span(out, *s);
            put_attrs(out, *a);
        }
        Event::Free(s) => {
            out.push(tag::FREE);
            put_span(out, *s);
        }
        Event::KernelWriteBegin { id, span } => {
            out.push(tag::KERNEL_BEGIN);
            put(out, *id);
            put_span(out, *span);
        }
        Event::KernelWriteEnd(id) => {
            out.push(tag::KERNEL_END);
            put(out, *id);
        }
        Event::KernelWrote(s) => {
            out.push(tag::KERNEL_WROTE);
            put_span(out, *s);
        }
        Event::Lock { id, span } => {
            out.push(tag::LOCK);
            put(out, *id);
            put_span(out, *span);
        }
        Event::Unlock(id) => {
            out.push(tag::UNLOCK);
            put(out, *id);
        }
        Event::Submit(sub) => {
            out.push(tag::SUBMIT);
            put_submission(out, sub);
        }
        Event::SubmitUnnamed { sub, unnamed } => {
            out.push(tag::SUBMIT_UNNAMED);
            put_submission(out, sub);
            put(out, unnamed.len() as u64);
            for &s in unnamed {
                put_span(out, s);
            }
        }
        Event::CpuAccess(a) => {
            out.push(tag::CPU_ACCESS);
            put_span(out, a.span);
            let via = a.via != a.span.start;
            out.push(
                (u8::from(a.write) * access::WRITE)
                    | (u8::from(a.racing) * access::RACING)
                    | (u8::from(via) * access::VIA),
            );
            if via {
                put(out, a.via);
            }
        }
        Event::Retire(f) => {
            out.push(tag::RETIRE);
            put(out, f.0);
        }
        Event::RetireOne(f) => {
            out.push(tag::RETIRE_ONE);
            put(out, f.0);
        }
        Event::Settle(s) => {
            out.push(tag::SETTLE);
            put_span(out, *s);
        }
        Event::CpuWrite(s) => {
            out.push(tag::CPU_WRITE);
            put_span(out, *s);
        }
        Event::CpuRead(s) => {
            out.push(tag::CPU_READ);
            put_span(out, *s);
        }
        Event::MapPages { at, pages, prot } => {
            out.push(tag::MAP_PAGES);
            put(out, *at);
            put_pages(out, pages);
            out.push(prot.bits());
        }
        Event::PagesFreed(pages) => {
            out.push(tag::PAGES_FREED);
            put_pages(out, pages);
        }
        Event::KernelWrotePhys(p) => {
            out.push(tag::KERNEL_WROTE_PHYS);
            put_phys(out, *p);
        }
    }
}

/// Writes records to a trace.
#[derive(Debug)]
pub struct TraceWriter<W: Write> {
    out: W,
    last: u64,
    buf: Vec<u8>,
}

impl<W: Write> TraceWriter<W> {
    /// Starts a trace on `out` (writes the header).
    pub fn new(mut out: W) -> io::Result<Self> {
        out.write_all(&MAGIC)?;
        Ok(Self {
            out,
            last: 0,
            buf: Vec::new(),
        })
    }

    /// Appends one record. Times must not go back; one that does is written as no delay.
    pub fn write(&mut self, record: &Record) -> io::Result<()> {
        self.buf.clear();
        let delta = record.nanos.saturating_sub(self.last);
        self.last = self.last.max(record.nanos);
        encode(&record.event, &mut self.buf);
        // The tag goes first, then the time, then the fields.
        let tag = self.buf[0];
        let mut rec = Vec::with_capacity(self.buf.len() + 10);
        rec.push(tag);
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

/// Reads records from a trace; an iterator of records.
#[derive(Debug)]
pub struct TraceReader<R: Read> {
    input: R,
    nanos: u64,
    failed: bool,
    version: u8,
}

impl<R: Read> TraceReader<R> {
    /// Opens a trace on `input` (reads and checks the header).
    pub fn new(mut input: R) -> Result<Self, TraceError> {
        let mut magic = [0; 8];
        input.read_exact(&mut magic).map_err(|e| match e.kind() {
            io::ErrorKind::UnexpectedEof => TraceError::BadHeader,
            _ => TraceError::Io(e),
        })?;
        let version = match magic {
            MAGIC_V1 => 1,
            MAGIC => 2,
            _ => return Err(TraceError::BadHeader),
        };
        Ok(Self {
            input,
            nanos: 0,
            failed: false,
            version,
        })
    }

    /// The file's version (1 or 2).
    #[must_use]
    pub const fn version(&self) -> u8 {
        self.version
    }

    /// A byte, or `None` at the end of the input.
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

    fn span(&mut self) -> Result<Span, TraceError> {
        let start = self.var()?;
        let len = self.var()?;
        Span::at(start, len).ok_or(TraceError::Bad("span passes the end of the address space"))
    }

    fn attrs(&mut self) -> Result<Attrs, TraceError> {
        let packed = self.need()?;
        let gpu = *GpuAccess::ALL
            .get(usize::from(packed & 3))
            .ok_or(TraceError::Bad("unknown GPU access"))?;
        let cpu = *CpuCaching::ALL
            .get(usize::from((packed >> 2) & 3))
            .ok_or(TraceError::Bad("unknown CPU caching"))?;
        let flags = packed >> 4;
        let hint = *UseHint::ALL
            .get(usize::from(self.need()?))
            .ok_or(TraceError::Bad("unknown use hint"))?;
        Ok(Attrs {
            gpu,
            gpu_execute: flags & 1 != 0,
            cpu,
            coherent: flags & 2 != 0,
            gpu_uncached: flags & 4 != 0,
            hint,
        })
    }

    fn phys(&mut self) -> Result<PhysSpan, TraceError> {
        let backing = match self.need()? {
            0 => Backing::Pages,
            1 => Backing::Section(self.var()?),
            2 => Backing::Private(self.var()?),
            _ => return Err(TraceError::Bad("unknown backing")),
        };
        Ok(PhysSpan::new(backing, self.span()?))
    }

    fn pages(&mut self) -> Result<Vec<u64>, TraceError> {
        let n = self.list()?;
        let mut pages = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            pages.push(self.var()?);
        }
        Ok(pages)
    }

    fn list(&mut self) -> Result<usize, TraceError> {
        let n = self.var()?;
        if n > MAX_LIST {
            return Err(TraceError::Bad("list too long"));
        }
        Ok(n as usize)
    }

    fn spans(&mut self) -> Result<Vec<Span>, TraceError> {
        let n = self.list()?;
        let mut out = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            out.push(self.span()?);
        }
        Ok(out)
    }

    fn submission(&mut self) -> Result<Submission, TraceError> {
        let fence = Fence(self.var()?);
        let reads = self.spans()?;
        let writes = self.spans()?;
        let n = self.list()?;
        let mut labels = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            labels.push(Label {
                at: self.var()?,
                bytes: self.need()?,
                value: 0,
            });
        }
        Ok(Submission {
            fence,
            reads,
            writes,
            labels,
        })
    }

    fn event(&mut self, tag: u8) -> Result<Event, TraceError> {
        Ok(match tag {
            tag::RESERVE => Event::Reserve(self.span()?),
            tag::RELEASE => Event::Release(self.span()?),
            tag::SECTION_CREATED => Event::SectionCreated {
                section: self.var()?,
                bytes: self.var()?,
            },
            tag::SECTION_GONE => Event::SectionGone(self.var()?),
            tag::MAP_VIEW => Event::MapView {
                span: self.span()?,
                section: self.var()?,
                offset: self.var()?,
                prot: Protection::from_bits(self.need()?),
            },
            tag::UNMAP => Event::Unmap(self.span()?),
            tag::PROTECT => Event::Protect(self.span()?, Protection::from_bits(self.need()?)),
            tag::ALLOCATE => Event::Allocate(self.span()?, self.attrs()?),
            tag::SET_ATTRS => Event::SetAttrs(self.span()?, self.attrs()?),
            tag::FREE => Event::Free(self.span()?),
            tag::KERNEL_BEGIN => Event::KernelWriteBegin {
                id: self.var()?,
                span: self.span()?,
            },
            tag::KERNEL_END => Event::KernelWriteEnd(self.var()?),
            tag::KERNEL_WROTE => Event::KernelWrote(self.span()?),
            tag::LOCK => Event::Lock {
                id: self.var()?,
                span: self.span()?,
            },
            tag::UNLOCK => Event::Unlock(self.var()?),
            tag::SUBMIT => Event::Submit(self.submission()?),
            t if t >= tag::FIRST_V2 && self.version < 2 => {
                return Err(TraceError::Bad("a version-2 record in a version-1 trace"));
            }
            tag::SUBMIT_UNNAMED => Event::SubmitUnnamed {
                sub: self.submission()?,
                unnamed: self.spans()?,
            },
            tag::CPU_ACCESS => {
                let span = self.span()?;
                let bits = self.need()?;
                let via = if bits & access::VIA != 0 {
                    self.var()?
                } else {
                    span.start
                };
                if Span::at(via, span.len()).is_none() {
                    return Err(TraceError::Bad(
                        "access passes the end of the address space",
                    ));
                }
                Event::CpuAccess(CpuAccess {
                    span,
                    via,
                    write: bits & access::WRITE != 0,
                    racing: bits & access::RACING != 0,
                })
            }
            tag::RETIRE => Event::Retire(Fence(self.var()?)),
            tag::RETIRE_ONE => Event::RetireOne(Fence(self.var()?)),
            tag::SETTLE => Event::Settle(self.span()?),
            tag::CPU_WRITE => Event::CpuWrite(self.span()?),
            tag::CPU_READ => Event::CpuRead(self.span()?),
            tag::MAP_PAGES => Event::MapPages {
                at: self.var()?,
                pages: self.pages()?,
                prot: Protection::from_bits(self.need()?),
            },
            tag::PAGES_FREED => Event::PagesFreed(self.pages()?),
            tag::KERNEL_WROTE_PHYS => Event::KernelWrotePhys(self.phys()?),
            _ => return Err(TraceError::Bad("unknown tag")),
        })
    }

    fn record(&mut self) -> Result<Option<Record>, TraceError> {
        let Some(tag) = self.byte()? else {
            return Ok(None);
        };
        let delta = self.var()?;
        self.nanos = self.nanos.saturating_add(delta);
        let event = self.event(tag)?;
        Ok(Some(Record {
            nanos: self.nanos,
            event,
        }))
    }
}

impl<R: Read> Iterator for TraceReader<R> {
    type Item = Result<Record, TraceError>;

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

impl Event {
    /// The record's kind, as a name (no field).
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Reserve(_) => "reserve",
            Self::Release(_) => "release",
            Self::SectionCreated { .. } => "section",
            Self::SectionGone(_) => "section-gone",
            Self::MapView { .. } => "map",
            Self::Unmap(_) => "unmap",
            Self::Protect(..) => "protect",
            Self::Allocate(..) => "allocate",
            Self::SetAttrs(..) => "attrs",
            Self::Free(_) => "free",
            Self::KernelWriteBegin { .. } => "kernel-begin",
            Self::KernelWriteEnd(_) => "kernel-end",
            Self::KernelWrote(_) => "kernel-wrote",
            Self::Lock { .. } => "lock",
            Self::Unlock(_) => "unlock",
            Self::Submit(_) => "submit",
            Self::Retire(_) => "retire",
            Self::RetireOne(_) => "retire_one",
            Self::Settle(_) => "settle",
            Self::CpuWrite(_) | Self::CpuAccess(CpuAccess { write: true, .. }) => "cpu-write",
            Self::CpuRead(_) | Self::CpuAccess(_) => "cpu-read",
            Self::MapPages { .. } => "map-pages",
            Self::PagesFreed(_) => "pages-freed",
            Self::KernelWrotePhys(_) => "kernel-wrote-phys",
            Self::SubmitUnnamed { .. } => "submit-unnamed",
        }
    }
}

impl fmt::Display for Event {
    /// One line, for reading a trace by eye.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reserve(s) => write!(f, "reserve {s:?}"),
            Self::Release(s) => write!(f, "release {s:?}"),
            Self::SectionCreated { section, bytes } => {
                write!(f, "section {section} bytes={bytes:#x}")
            }
            Self::SectionGone(id) => write!(f, "section-gone {id}"),
            Self::MapView {
                span,
                section,
                offset,
                prot,
            } => write!(
                f,
                "map {span:?} section={section} offset={offset:#x} {prot:?}"
            ),
            Self::Unmap(s) => write!(f, "unmap {s:?}"),
            Self::Protect(s, p) => write!(f, "protect {s:?} {p:?}"),
            Self::Allocate(s, a) => write!(f, "allocate {s:?} {a:?}"),
            Self::SetAttrs(s, a) => write!(f, "attrs {s:?} {a:?}"),
            Self::Free(s) => write!(f, "free {s:?}"),
            Self::KernelWriteBegin { id, span } => write!(f, "kernel-begin #{id} {span:?}"),
            Self::KernelWriteEnd(id) => write!(f, "kernel-end #{id}"),
            Self::KernelWrote(s) => write!(f, "kernel-wrote {s:?}"),
            Self::Lock { id, span } => write!(f, "lock #{id} {span:?}"),
            Self::Unlock(id) => write!(f, "unlock #{id}"),
            Self::Submit(sub) => {
                let labels: Vec<String> = sub
                    .labels
                    .iter()
                    .map(|l| format!("{:#x}/{}", l.at, l.bytes))
                    .collect();
                write!(
                    f,
                    "submit fence={} reads={:?} writes={:?} labels=[{}]",
                    sub.fence.0,
                    sub.reads,
                    sub.writes,
                    labels.join(", ")
                )
            }
            Self::Retire(fence) => write!(f, "retire {}", fence.0),
            Self::RetireOne(fence) => write!(f, "retire one {}", fence.0),
            Self::Settle(s) => write!(f, "settle {s:?}"),
            Self::CpuWrite(s) => write!(f, "cpu-write {s:?}"),
            Self::CpuRead(s) => write!(f, "cpu-read {s:?}"),
            Self::MapPages { at, pages, prot } => write!(f, "map-pages {at:#x} {pages:?} {prot:?}"),
            Self::PagesFreed(pages) => write!(f, "pages-freed {pages:?}"),
            Self::KernelWrotePhys(p) => write!(f, "kernel-wrote-phys {:?} {:?}", p.backing, p.span),
            Self::SubmitUnnamed { sub, unnamed } => {
                write!(f, "{} unnamed={unnamed:?}", Self::Submit(sub.clone()))
            }
            Self::CpuAccess(a) => {
                let what = if a.write { "cpu-write" } else { "cpu-read" };
                write!(f, "{what} {:?}", a.span)?;
                if a.via != a.span.start {
                    write!(f, " via {:#x}", a.via)?;
                }
                if a.racing {
                    f.write_str(" racing")?;
                }
                Ok(())
            }
        }
    }
}

impl fmt::Display for Record {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:>14} {}", self.nanos, self.event)
    }
}

/// A [`Mem`] that writes every call it forwards to a trace.
///
/// The HLE uses it as its `mem` to record a run. Calls are recorded whether they succeed or not: the replay checks the
/// implementation under test refuses the same calls.
#[derive(Debug)]
pub struct Recorder<M, W: Write> {
    inner: M,
    out: TraceWriter<W>,
    start: Instant,
    error: Option<io::Error>,
}

impl<M: Mem, W: Write> Recorder<M, W> {
    /// Records the calls made to `inner` on `out`.
    pub fn new(inner: M, out: W) -> io::Result<Self> {
        Ok(Self {
            inner,
            out: TraceWriter::new(out)?,
            start: Instant::now(),
            error: None,
        })
    }

    /// The `mem` the calls go to.
    pub const fn inner(&self) -> &M {
        &self.inner
    }

    /// The `mem` the calls go to, to change.
    pub const fn inner_mut(&mut self) -> &mut M {
        &mut self.inner
    }

    /// Notes that the title's CPU wrote `span` (from a watch or the census).
    pub fn cpu_wrote(&mut self, span: Span) {
        self.log(Event::CpuWrite(span));
    }

    /// Notes that the title's CPU read `span`.
    pub fn cpu_read(&mut self, span: Span) {
        self.log(Event::CpuRead(span));
    }

    /// Notes a CPU access with what version 2 keeps (the view it went through, a read
    /// racing the card).
    pub fn cpu_access(&mut self, access: CpuAccess) {
        self.log(Event::CpuAccess(access));
    }

    /// A submission with writes the graph cannot name (`unnamed`, kept apart in the
    /// trace). The inner `mem` gets them through [`Mem::submit_unnamed_writes`].
    pub fn submit_unnamed(&mut self, sub: &Submission, unnamed: &[Span]) -> Result<(), MemError> {
        self.log(Event::SubmitUnnamed {
            sub: sub.clone(),
            unnamed: unnamed.to_vec(),
        });
        self.inner.submit_unnamed_writes(sub, unnamed)
    }

    /// Ends the trace: the first write error, if any, else the `mem` and the writer.
    pub fn finish(self) -> io::Result<(M, W)> {
        if let Some(e) = self.error {
            return Err(e);
        }
        Ok((self.inner, self.out.finish()?))
    }

    fn log(&mut self, event: Event) {
        if self.error.is_some() {
            return;
        }
        let nanos = self.start.elapsed().as_nanos() as u64;
        if let Err(e) = self.out.write(&Record { nanos, event }) {
            self.error = Some(e);
        }
    }
}

impl<M: Mem, W: Write> Mem for Recorder<M, W> {
    fn submit_unnamed_writes(&mut self, sub: &Submission, unnamed: &[Span]) -> Result<(), MemError> {
        self.submit_unnamed(sub, unnamed)
    }

    fn reserve(&mut self, span: Span) -> Result<(), MemError> {
        self.log(Event::Reserve(span));
        self.inner.reserve(span)
    }

    fn release(&mut self, span: Span) -> Result<(), MemError> {
        self.log(Event::Release(span));
        self.inner.release(span)
    }

    fn section_created(&mut self, section: SectionId, bytes: u64) -> Result<(), MemError> {
        self.log(Event::SectionCreated { section, bytes });
        self.inner.section_created(section, bytes)
    }

    fn section_gone(&mut self, section: SectionId) -> Result<(), MemError> {
        self.log(Event::SectionGone(section));
        self.inner.section_gone(section)
    }

    fn map_view(
        &mut self,
        span: Span,
        section: SectionId,
        offset: u64,
        prot: Protection,
    ) -> Result<(), MemError> {
        self.log(Event::MapView {
            span,
            section,
            offset,
            prot,
        });
        self.inner.map_view(span, section, offset, prot)
    }

    fn unmap(&mut self, span: Span) -> Result<(), MemError> {
        self.log(Event::Unmap(span));
        self.inner.unmap(span)
    }

    fn protect(&mut self, span: Span, prot: Protection) -> Result<(), MemError> {
        self.log(Event::Protect(span, prot));
        self.inner.protect(span, prot)
    }

    fn allocate(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
        self.log(Event::Allocate(span, attrs));
        self.inner.allocate(span, attrs)
    }

    fn set_attrs(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
        self.log(Event::SetAttrs(span, attrs));
        self.inner.set_attrs(span, attrs)
    }

    fn free(&mut self, span: Span) -> Result<(), MemError> {
        self.log(Event::Free(span));
        self.inner.free(span)
    }

    fn kernel_write_begin(&mut self, span: Span) -> Result<KernelWrite, MemError> {
        let r = self.inner.kernel_write_begin(span);
        // A refused begin gives no token; it is recorded with number 0, which no token has.
        let id = r.as_ref().map_or(0, KernelWrite::id);
        self.log(Event::KernelWriteBegin { id, span });
        r
    }

    fn kernel_write_end(&mut self, write: KernelWrite) -> Result<(), MemError> {
        self.log(Event::KernelWriteEnd(write.id()));
        self.inner.kernel_write_end(write)
    }

    fn kernel_wrote(&mut self, span: Span) -> Result<(), MemError> {
        self.log(Event::KernelWrote(span));
        self.inner.kernel_wrote(span)
    }

    fn kernel_wrote_phys(&mut self, phys: PhysSpan) -> Result<(), MemError> {
        self.log(Event::KernelWrotePhys(phys));
        self.inner.kernel_wrote_phys(phys)
    }

    fn map_pages(&mut self, at: Addr, pages: &[u64], prot: Protection) -> Result<(), MemError> {
        self.log(Event::MapPages {
            at,
            pages: pages.to_vec(),
            prot,
        });
        self.inner.map_pages(at, pages, prot)
    }

    fn pages_freed(&mut self, pages: &[u64]) -> Result<(), MemError> {
        self.log(Event::PagesFreed(pages.to_vec()));
        self.inner.pages_freed(pages)
    }

    fn lock(&mut self, span: Span) -> Result<LockId, MemError> {
        let r = self.inner.lock(span);
        let id = r.as_ref().map_or(0, |l| l.0);
        self.log(Event::Lock { id, span });
        r
    }

    fn unlock(&mut self, lock: LockId) -> Result<(), MemError> {
        self.log(Event::Unlock(lock.0));
        self.inner.unlock(lock)
    }

    fn submit(&mut self, submission: &Submission) -> Result<(), MemError> {
        self.log(Event::Submit(submission.clone()));
        self.inner.submit(submission)
    }

    fn retire(&mut self, fence: Fence) -> Result<(), MemError> {
        self.log(Event::Retire(fence));
        self.inner.retire(fence)
    }

    fn retire_one(&mut self, fence: Fence) -> Result<(), MemError> {
        self.log(Event::RetireOne(fence));
        self.inner.retire_one(fence)
    }

    fn settle(&mut self, span: Span) -> Result<(), MemError> {
        self.log(Event::Settle(span));
        self.inner.settle(span)
    }

    /// Traced as what it is to a replay: the CPU writing the label's bytes once what is
    /// in flight over them has landed (the value is the title's, never traced).
    fn update_label(
        &mut self,
        at: Addr,
        bytes: u8,
        f: &mut dyn FnMut(u64) -> u64,
    ) -> Result<u64, MemError> {
        let value = self.inner.update_label(at, bytes, f)?;
        let span = Span::new(at, at + u64::from(bytes));
        self.log(Event::Settle(span));
        self.log(Event::KernelWrote(span));
        Ok(value)
    }

    fn counters(&self) -> ClassCounters {
        self.inner.counters()
    }

    fn census(&self) -> Option<crate::census::Census> {
        self.inner.census()
    }

    /// Not traced: a fault is the OS telling `mem` of a write the trace already has as a
    /// CPU access.
    fn fault(&mut self, at: Addr, write: bool) -> Result<bool, MemError> {
        self.inner.fault(at, write)
    }

    /// Not traced: a question of `desc`'s, which changes no byte.
    fn interpreted_written(&mut self, within: Span) -> Option<Vec<Span>> {
        self.inner.interpreted_written(within)
    }
    /// Not traced: a question that changes no byte.
    fn written_for(&mut self, who: crate::Watcher, within: Span) -> Option<Vec<Span>> {
        self.inner.written_for(who, within)
    }
    /// Not traced either: a question that changes nothing.
    fn maps(&self, span: Span) -> Option<bool> {
        self.inner.maps(span)
    }
    fn mapped_parts(&self, span: Span) -> Option<Vec<Span>> {
        self.inner.mapped_parts(span)
    }
    fn mapped_run(&self, at: crate::Addr, most: u64) -> Option<Span> {
        self.inner.mapped_run(at, most)
    }
    fn held(&self, span: Span) -> Option<Vec<(Span, std::time::Duration)>> {
        self.inner.held(span)
    }
    // Not recorded: a replay synchronises as its own settings say.
    fn epoch(&mut self) {
        self.inner.epoch();
    }
    fn map_generation(&self) -> Option<u64> {
        self.inner.map_generation()
    }
    fn spans_seen(&self, spans: &[Span]) -> Option<[u64; crate::unchanged_count::SpanSeen::COUNT]> {
        self.inner.spans_seen(spans)
    }
    fn changed_since(&self, seq: u64) -> Option<crate::iface::ChangedSince> {
        self.inner.changed_since(seq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(a: u64, b: u64) -> Span {
        Span::new(a, b)
    }

    fn every_event() -> Vec<Event> {
        let attrs = Attrs {
            gpu: GpuAccess::ReadWrite,
            gpu_execute: true,
            cpu: CpuCaching::WriteCombined,
            coherent: true,
            gpu_uncached: true,
            hint: UseHint::IndirectArgs,
        };
        vec![
            Event::Reserve(s(0x1000, 0x2000)),
            Event::Release(s(0, u64::MAX)),
            Event::SectionCreated {
                section: 3,
                bytes: 1 << 40,
            },
            Event::SectionGone(3),
            Event::MapView {
                span: s(0x10, 0x20),
                section: 9,
                offset: 0x30,
                prot: Protection::READ,
            },
            Event::Unmap(s(1, 2)),
            Event::Protect(s(1, 2), Protection::READ_WRITE),
            Event::Allocate(s(4, 8), attrs),
            Event::SetAttrs(s(4, 8), Attrs::default()),
            Event::Free(s(4, 8)),
            Event::KernelWriteBegin {
                id: 7,
                span: s(0x100, 0x200),
            },
            Event::KernelWriteEnd(7),
            Event::KernelWrote(s(0x100, 0x200)),
            Event::Lock {
                id: 2,
                span: s(5, 6),
            },
            Event::Unlock(2),
            Event::Submit(Submission {
                fence: Fence(11),
                reads: vec![s(0, 4), s(8, 12)],
                writes: vec![s(16, 32)],
                labels: vec![Label {
                    at: 0x40,
                    bytes: 8,
                    value: 0,
                }],
            }),
            Event::Retire(Fence(11)),
            Event::Settle(s(0, 1)),
            Event::CpuWrite(s(2, 3)),
            Event::CpuRead(s(3, 4)),
            Event::MapPages {
                at: 0x10_0000,
                pages: vec![7, 8, 1 << 30],
                prot: Protection::READ_WRITE,
            },
            Event::PagesFreed(vec![3, 4]),
            Event::KernelWrotePhys(PhysSpan::new(Backing::Pages, s(0x7_0000, 0x7_0100))),
            Event::KernelWrotePhys(PhysSpan::new(Backing::Private(2), s(0, 8))),
            Event::SubmitUnnamed {
                sub: Submission {
                    fence: Fence(12),
                    reads: vec![s(0, 4)],
                    writes: vec![],
                    labels: vec![],
                },
                unnamed: vec![s(0x1000, 0x2000), s(0x8000, 0x9000)],
            },
            Event::CpuAccess(CpuAccess {
                span: s(0x10, 0x20),
                via: 0x10,
                write: true,
                racing: false,
            }),
            Event::CpuAccess(CpuAccess {
                span: s(0x10, 0x20),
                via: 0x7_0010,
                write: false,
                racing: true,
            }),
        ]
    }

    /// Version-1 bytes, as the census recorder wrote them (its golden trace).
    const GOLDEN_V1: &[u8] = &[
        b'V', b'C', b'S', b'M', b'E', b'M', 0, 1, //
        1, 5, 0x80, 0x80, 0x04, 0x80, 0x80, 0x08, // reserve +5 0x10000 len 0x20000
        3, 1, 1, 0x80, 0x80, 0x08, // section +1 #1 0x20000
        5, 0, 0x80, 0x80, 0x04, 0x80, 0x80, 0x04, 1, 0x80, 0x80, 0x04, 3, // view +0
        16, 0xa6, 0x02, 2, 1, 0x80, 0x01, 0x80, 0x01, 0, 1, 0x10, 4, // submit +294
        17, 0, 2, // retire
    ];

    #[test]
    fn version_1_traces_still_read() {
        let mut r = TraceReader::new(GOLDEN_V1).unwrap();
        assert_eq!(r.version(), 1);
        let back: Vec<Record> = r.by_ref().collect::<Result<_, _>>().unwrap();
        assert_eq!(back.len(), 5);
        assert_eq!(back[0].event, Event::Reserve(s(0x1_0000, 0x3_0000)));
        assert_eq!(back[3].nanos, 300);
        assert_eq!(
            back[3].event,
            Event::Submit(Submission {
                fence: Fence(2),
                reads: vec![s(0x80, 0x100)],
                writes: vec![],
                labels: vec![Label {
                    at: 0x10,
                    bytes: 4,
                    value: 0
                }],
            })
        );
        assert_eq!(back[4].event, Event::Retire(Fence(2)));
        // The same records written now carry the version-2 header and the same bytes.
        let mut w = TraceWriter::new(Vec::new()).unwrap();
        for r in &back {
            w.write(r).unwrap();
        }
        let v2 = w.finish().unwrap();
        assert_eq!(v2[..8], MAGIC);
        assert_eq!(v2[8..], GOLDEN_V1[8..]);
    }

    #[test]
    fn version_2_records_are_refused_in_a_version_1_trace() {
        let mut w = TraceWriter::new(Vec::new()).unwrap();
        w.write(&Record {
            nanos: 1,
            event: Event::CpuAccess(CpuAccess {
                span: s(0, 0x1000),
                via: 0,
                write: true,
                racing: false,
            }),
        })
        .unwrap();
        let mut bytes = w.finish().unwrap();
        bytes[..8].copy_from_slice(&MAGIC_V1);
        assert!(matches!(
            TraceReader::new(bytes.as_slice()).unwrap().next(),
            Some(Err(TraceError::Bad(_)))
        ));
        // An alias beyond the end of the address space is refused too.
        let mut bad = MAGIC.to_vec();
        bad.extend([tag::CPU_ACCESS, 0, 0, 0x10, access::VIA]);
        bad.extend([0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]);
        assert!(matches!(
            TraceReader::new(bad.as_slice()).unwrap().next(),
            Some(Err(TraceError::Bad(_)))
        ));
    }

    #[test]
    fn an_access_names_the_view_it_went_through() {
        let a = CpuAccess {
            span: s(0x1000, 0x1100),
            via: 0x9000,
            write: false,
            racing: true,
        };
        assert_eq!(a.touched(), s(0x9000, 0x9100));
        let line = Event::CpuAccess(a).to_string();
        assert!(line.ends_with("via 0x9000 racing"), "{line}");
    }

    #[test]
    fn every_event_round_trips() {
        let records: Vec<Record> = every_event()
            .into_iter()
            .enumerate()
            .map(|(i, event)| Record {
                nanos: i as u64 * 1000,
                event,
            })
            .collect();
        let mut w = TraceWriter::new(Vec::new()).unwrap();
        for r in &records {
            w.write(r).unwrap();
        }
        let bytes = w.finish().unwrap();
        let back: Vec<Record> = TraceReader::new(bytes.as_slice())
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(back, records);
        // Small: a record is a few bytes.
        assert!(
            bytes.len() < 8 + records.len() * 16,
            "{} bytes",
            bytes.len()
        );
    }

    #[test]
    fn label_values_are_not_kept() {
        let sub = Submission {
            fence: Fence(1),
            labels: vec![Label {
                at: 8,
                bytes: 4,
                value: 0xdead,
            }],
            ..Submission::default()
        };
        let mut w = TraceWriter::new(Vec::new()).unwrap();
        w.write(&Record {
            nanos: 0,
            event: Event::Submit(sub),
        })
        .unwrap();
        let bytes = w.finish().unwrap();
        let back = TraceReader::new(bytes.as_slice())
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let Event::Submit(sub) = back.event else {
            panic!("not a submit")
        };
        assert_eq!(sub.labels[0].value, 0);
    }

    #[test]
    fn damaged_traces_are_refused() {
        assert!(matches!(
            TraceReader::new(&b"VCSMEM\x00\x03"[..]),
            Err(TraceError::BadHeader)
        ));
        assert!(matches!(
            TraceReader::new(&b"VCS"[..]),
            Err(TraceError::BadHeader)
        ));
        let mut w = TraceWriter::new(Vec::new()).unwrap();
        w.write(&Record {
            nanos: 5,
            event: Event::Reserve(s(0x1000, 0x2000)),
        })
        .unwrap();
        let bytes = w.finish().unwrap();
        let cut = &bytes[..bytes.len() - 1];
        let mut r = TraceReader::new(cut).unwrap();
        assert!(matches!(r.next(), Some(Err(TraceError::Truncated))));
        assert!(r.next().is_none(), "stops after an error");
        let mut bad = MAGIC.to_vec();
        bad.extend([99, 0]);
        assert!(matches!(
            TraceReader::new(bad.as_slice()).unwrap().next(),
            Some(Err(TraceError::Bad("unknown tag")))
        ));
        let mut long = MAGIC.to_vec();
        long.extend([tag::RETIRE, 0]);
        long.extend([0xff; 11]);
        assert!(matches!(
            TraceReader::new(long.as_slice()).unwrap().next(),
            Some(Err(TraceError::Bad(_)))
        ));
    }

    #[test]
    fn text_lines_hold_no_values() {
        let line = Record {
            nanos: 12,
            event: Event::Submit(Submission {
                fence: Fence(3),
                ..Submission::default()
            }),
        }
        .to_string();
        assert!(
            line.ends_with("submit fence=3 reads=[] writes=[] labels=[]"),
            "{line}"
        );
    }
}
