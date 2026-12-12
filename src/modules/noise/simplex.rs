//! 2D simplex noise and the End-island height function used by MC 26.3
//! `EndIslandFunction$Sampler`.

const SQRT_3: f64 = 1.7320508075688772;
const F2: f64 = 0.5 * (SQRT_3 - 1.0);
const G2: f64 = (3.0 - SQRT_3) / 6.0;

const GRAD_X: [f64; 16] = [
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
];
const GRAD_Y: [f64; 16] = [
    1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
];
const GRAD_Z: [f64; 16] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0,
];

/// Extracted `GradientNoise` state needed to reproduce `SimplexNoise#get(double, double)`.
#[derive(Clone)]
pub struct SimplexPerm {
    perms: [u8; 256],
    offset_x: f64,
    offset_y: f64,
}

impl SimplexPerm {
    pub(crate) fn new(perms: [u8; 256], offset_x: f64, offset_y: f64) -> Self {
        Self {
            perms,
            offset_x,
            offset_y,
        }
    }

    #[inline(always)]
    fn permute(&self, i: i32) -> i32 {
        self.perms[(i & 255) as usize] as i32
    }

    #[inline(always)]
    fn corner_noise(hash: i32, x: f64, y: f64, z: f64, fade: f64) -> f64 {
        let t = fade - x * x - y * y - z * z;
        if t < 0.0 {
            return 0.0;
        }
        let t2 = t * t;
        let h = (hash & 15) as usize;
        t2 * t2 * (GRAD_X[h] * x + GRAD_Y[h] * y + GRAD_Z[h] * z)
    }

    /// Mirrors `SimplexNoise#get(double, double)`.
    #[inline]
    pub fn get(&self, x: f64, y: f64) -> f32 {
        let x = x + self.offset_x;
        let y = y + self.offset_y;
        let s = (x + y) * F2;
        let i = (x + s).floor() as i32;
        let j = (y + s).floor() as i32;
        let t = (i + j) as f64 * G2;
        let x0 = x - (i as f64 - t);
        let y0 = y - (j as f64 - t);

        let (i1, j1) = if x0 > y0 { (1, 0) } else { (0, 1) };
        let x1 = x0 - i1 as f64 + G2;
        let y1 = y0 - j1 as f64 + G2;
        let x2 = x0 - 1.0 + 2.0 * G2;
        let y2 = y0 - 1.0 + 2.0 * G2;

        let ii = i & 255;
        let jj = j & 255;
        let gi0 = self.permute(ii + self.permute(jj)) % 12;
        let gi1 = self.permute(ii + i1 + self.permute(jj + j1)) % 12;
        let gi2 = self.permute(ii + 1 + self.permute(jj + 1)) % 12;

        let n0 = Self::corner_noise(gi0, x0, y0, 0.0, 0.5);
        let n1 = Self::corner_noise(gi1, x1, y1, 0.0, 0.5);
        let n2 = Self::corner_noise(gi2, x2, y2, 0.0, 0.5);
        (70.0 * (n0 + n1 + n2)) as f32
    }

    /// Mirrors `EndIslandFunction#getHeightValue(SimplexNoise, int, int)`.
    fn height_value(&self, x: i32, z: i32) -> f32 {
        let i = x / 2;
        let j = z / 2;
        let x_parity = x % 2;
        let z_parity = z % 2;
        let mut height = -100.0f32;

        for k in -12..=12 {
            for m in -12..=12 {
                let px = i as i64 + k as i64;
                let pz = j as i64 + m as i64;
                if px * px + pz * pz <= 4096 {
                    continue;
                }
                if self.get(px as f64, pz as f64) < -0.9 {
                    let factor =
                        ((px as f32).abs() * 3439.0 + (pz as f32).abs() * 147.0) % 13.0 + 9.0;
                    let dx = (x_parity - 2 * k) as f32;
                    let dz = (z_parity - 2 * m) as f32;
                    let candidate =
                        (100.0 - (dx * dx + dz * dz).sqrt() * factor).clamp(-100.0, 80.0);
                    height = height.max(candidate);
                }
            }
        }
        height
    }

    /// Mirrors `EndIslandFunction$Sampler#sampleValue`.
    #[inline]
    pub fn end_island_value(&self, x: i32, z: i32) -> f32 {
        (self.height_value(x / 8, z / 8) - 8.0) / 128.0
    }
}
