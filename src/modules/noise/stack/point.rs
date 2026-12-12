//! Single-point multi-octave Perlin evaluation.

use super::super::perlin::{GRAD_XF, GRAD_YF, GRAD_ZF};
use super::NoiseLayerSpec;

#[inline(always)]
fn fade_f32(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn grad_dot_f32(hash: u8, x: f32, y: f32, z: f32) -> f32 {
    let h = (hash & 15) as usize;
    GRAD_XF[h] * x + GRAD_YF[h] * y + GRAD_ZF[h] * z
}

/// Evaluates a slice of [`NoiseLayerSpec`] at a single 3D point `(bx, by, bz)`.
#[inline(always)]
pub(crate) fn eval_noise_layers_point(
    layers: &[NoiseLayerSpec],
    bx: f64,
    by: f64,
    bz: f64,
    xz_scale: f64,
    y_scale: f64,
) -> f32 {
    eval_noise_layers_point_shifted(layers, bx, by, bz, 0.0, 0.0, 0.0, xz_scale, y_scale)
}

/// Evaluates a shifted noise node. MC applies the shift after scaling the
/// block coordinate: `noise.get(x * xzScale + shiftX, ...)`.
#[inline(always)]
pub(crate) fn eval_noise_layers_point_shifted(
    layers: &[NoiseLayerSpec],
    bx: f64,
    by: f64,
    bz: f64,
    shift_x: f64,
    shift_y: f64,
    shift_z: f64,
    xz_scale: f64,
    y_scale: f64,
) -> f32 {
    let mut sum = 0.0f32;
    for layer in layers {
        let f_xz = xz_scale * layer.frequency;
        let f_y = y_scale * layer.frequency;
        let x = bx * f_xz + shift_x * layer.frequency + layer.offset_x;
        let y = by * f_y + shift_y * layer.frequency + layer.offset_y;
        let z = bz * f_xz + shift_z * layer.frequency + layer.offset_z;

        let xi = x.floor();
        let yi = y.floor();
        let zi = z.floor();
        let xf = (x - xi) as f32;
        let zf = (z - zi) as f32;
        let yf_raw = (y - yi) as f32;
        let yf = match layer.fudge_y_scale {
            Some(fudge) if fudge != 0.0 => {
                let raw_y = y - layer.offset_y;
                let clamped = (raw_y / fudge).floor() * fudge;
                (y - clamped) as f32
            }
            _ => yf_raw,
        };

        let xi_u = (xi as i64 as i32 & 255) as usize;
        let yi_u = (yi as i64 as i32 & 255) as usize;
        let zi_u = (zi as i64 as i32 & 255) as usize;
        let u = fade_f32(xf);
        let v = fade_f32(yf_raw);
        let w = fade_f32(zf);

        let p = &layer.perm;
        let a = p[xi_u] as usize + yi_u;
        let aa = p[a] as usize + zi_u;
        let ab = p[a + 1] as usize + zi_u;
        let b = p[xi_u + 1] as usize + yi_u;
        let ba = p[b] as usize + zi_u;
        let bb = p[b + 1] as usize + zi_u;

        let g000 = grad_dot_f32(p[aa], xf, yf, zf);
        let g100 = grad_dot_f32(p[ba], xf - 1.0, yf, zf);
        let g010 = grad_dot_f32(p[ab], xf, yf - 1.0, zf);
        let g110 = grad_dot_f32(p[bb], xf - 1.0, yf - 1.0, zf);
        let g001 = grad_dot_f32(p[aa + 1], xf, yf, zf - 1.0);
        let g101 = grad_dot_f32(p[ba + 1], xf - 1.0, yf, zf - 1.0);
        let g011 = grad_dot_f32(p[ab + 1], xf, yf - 1.0, zf - 1.0);
        let g111 = grad_dot_f32(p[bb + 1], xf - 1.0, yf - 1.0, zf - 1.0);

        let x00 = g000 + u * (g100 - g000);
        let x10 = g010 + u * (g110 - g010);
        let x01 = g001 + u * (g101 - g001);
        let x11 = g011 + u * (g111 - g011);
        let y0 = x00 + v * (x10 - x00);
        let y1 = x01 + v * (x11 - x01);
        sum += (y0 + w * (y1 - y0)) * layer.amplitude;
    }
    sum
}
