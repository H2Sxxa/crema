//! Xoroshiro positional randomness used by the aquifer cell layout.

#[derive(Debug, Clone, Copy)]
pub(super) struct CellPos {
    pub(super) x: i32,
    pub(super) y: i32,
    pub(super) z: i32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct XoroshiroFactory {
    pub(super) seed_lo: i64,
    pub(super) seed_hi: i64,
}

pub(super) struct Xoroshiro {
    lo: i64,
    hi: i64,
}

impl Xoroshiro {
    #[inline]
    pub(super) fn new(lo: i64, hi: i64) -> Self {
        if (lo | hi) == 0 {
            Self {
                lo: -7046029254386353131,
                hi: 7640891576956012809,
            }
        } else {
            Self { lo, hi }
        }
    }

    #[inline]
    fn next_long(&mut self) -> i64 {
        let s0 = self.lo;
        let s1 = self.hi;
        let result = s0.wrapping_add(s1).rotate_left(17).wrapping_add(s0);
        self.hi = s1 ^ s0;
        self.lo = s0.rotate_left(49) ^ self.hi ^ (self.hi << 21);
        self.hi = self.hi.rotate_left(28);
        result
    }

    #[inline]
    fn next_int(&mut self) -> i32 {
        self.next_long() as i32
    }

    #[inline]
    pub(super) fn next_int_bound(&mut self, bound: i32) -> i32 {
        let bound_u = bound as u32;
        let threshold = (-(bound as i32) as u32) % bound_u;
        loop {
            let m = self.next_int() as u32 as u64;
            let product = m * bound as u64;
            let low = product & 0xFFFF_FFFF;
            if low >= threshold as u64 {
                return (product >> 32) as i32;
            }
        }
    }
}

#[inline]
pub(super) fn mth_get_seed(x: i32, y: i32, z: i32) -> i64 {
    let mixed = (x.wrapping_mul(3129871) as i64) ^ (z as i64).wrapping_mul(116129781) ^ (y as i64);
    mixed
        .wrapping_mul(mixed)
        .wrapping_mul(42317861)
        .wrapping_add(mixed.wrapping_mul(11))
        >> 16
}
