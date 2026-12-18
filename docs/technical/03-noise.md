# 2.3 Noise & Trilinear Interpolation (`src/modules/noise/`)

Back to [Technical Details](../TECHNICAL_DETAILS.md).

- **Hooks**: `NoiseStackMixin`, `SmearedPerlinNoiseMixin`, `NoiseMixin`, `InterpolatedSamplerMixin` (0-JNI FFM).
- **Fused Perlin Stack (`stack.rs`)**: Fuses all octaves into one Y-column pass with AVX2+FMA. Per-column X/Z gradient dot tables and packed u16 permutation-hash pairs are built once per `(ix, iz)` and reused for every Y cell; Y gradients are derived from `GRAD_YF[h]` at the already-computed hash indices instead of being stored in a per-layer `gy_pair` table. Adjacent Y-cells share a lattice face, so each face is evaluated once; each voxel's `[yf_grad, smoothstep(yf)]` pair is packed into one 8-byte load, reducing the inner Y-cell to 4 FMAs per voxel. Runs of eight or more samples inside one Y-cell switch to an AVX2 block (four `vfmadd` per eight voxels); shorter runs stay scalar so the FMA order and result bits are unchanged.
- **Trilinear (`interp.rs`)**: Collapses X/Z lerps per coarse Y-cell so inner voxels reduce to a single FMA. Nodes with identical geometry share an interleaved 8-lane lattice and one transposed AVX2 pass.
