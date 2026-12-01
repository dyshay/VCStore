//! 32-bit words in and out: the call stream ([`crate::stream`]) and the work records
//! ([`crate::work`]) are both written with these.

/// Appends values as words. 64-bit values take two words, low first.
#[derive(Clone, Debug, Default)]
pub struct Put(pub Vec<u32>);

impl Put {
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.0.push(v);
        self
    }

    pub fn i32(&mut self, v: i32) -> &mut Self {
        self.u32(v as u32)
    }

    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.u32(v.to_bits())
    }

    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.u32(v as u32).u32((v >> 32) as u32)
    }

    pub fn bool(&mut self, v: bool) -> &mut Self {
        self.u32(u32::from(v))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The words ran out before a value was read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Short;

/// Reads values back in the order [`Put`] wrote them.
#[derive(Clone, Debug)]
pub struct Take<'a> {
    words: &'a [u32],
    at: usize,
}

impl<'a> Take<'a> {
    #[must_use]
    pub const fn new(words: &'a [u32]) -> Self {
        Self { words, at: 0 }
    }

    pub fn u32(&mut self) -> Result<u32, Short> {
        let v = *self.words.get(self.at).ok_or(Short)?;
        self.at += 1;
        Ok(v)
    }

    pub fn i32(&mut self) -> Result<i32, Short> {
        self.u32().map(|v| v as i32)
    }

    pub fn f32(&mut self) -> Result<f32, Short> {
        self.u32().map(f32::from_bits)
    }

    pub fn u64(&mut self) -> Result<u64, Short> {
        let lo = self.u32()?;
        let hi = self.u32()?;
        Ok(u64::from(lo) | (u64::from(hi) << 32))
    }

    pub fn bool(&mut self) -> Result<bool, Short> {
        self.u32().map(|v| v != 0)
    }

    /// A count that must fit in what is left at `per` words each (so a damaged count
    /// cannot make a reader allocate without bound).
    pub fn count(&mut self, per: usize) -> Result<usize, Short> {
        let n = self.u32()? as usize;
        if n.saturating_mul(per.max(1)) > self.left() {
            return Err(Short);
        }
        Ok(n)
    }

    /// Words not read yet.
    #[must_use]
    pub const fn left(&self) -> usize {
        self.words.len() - self.at
    }

    /// Words read so far.
    #[must_use]
    pub const fn at(&self) -> usize {
        self.at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_come_back_in_order() {
        let mut p = Put::default();
        p.u32(7).u64(0x1234_5678_9ABC_DEF0).f32(1.5).i32(-3).bool(true);
        let mut t = Take::new(&p.0);
        assert_eq!(t.u32(), Ok(7));
        assert_eq!(t.u64(), Ok(0x1234_5678_9ABC_DEF0));
        assert_eq!(t.f32(), Ok(1.5));
        assert_eq!(t.i32(), Ok(-3));
        assert_eq!(t.bool(), Ok(true));
        assert_eq!(t.u32(), Err(Short));
    }

    #[test]
    fn a_count_larger_than_what_is_left_is_refused() {
        let mut t = Take::new(&[1_000_000, 0, 0]);
        assert_eq!(t.count(1), Err(Short));
        let mut t = Take::new(&[2, 0, 0]);
        assert_eq!(t.count(1), Ok(2));
    }
}
