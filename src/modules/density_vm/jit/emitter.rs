pub(super) struct X64Avx2Emitter {
    pub(super) buf: Vec<u8>,
    pub(super) consts: Vec<f32>,
}

impl X64Avx2Emitter {
    pub(super) fn new() -> Self {
        Self {
            buf: Vec::with_capacity(512),
            consts: Vec::with_capacity(32),
        }
    }

    pub(super) fn push_const(&mut self, val: f32) -> u32 {
        let bits = val.to_bits();
        for (i, c) in self.consts.iter().enumerate() {
            if c.to_bits() == bits {
                return (i as u32) * 4;
            }
        }
        let idx = self.consts.len() as u32;
        self.consts.push(val);
        idx * 4
    }

    /// Emits 3-byte VEX prefix `C4 RXB.mmmmm W.vvvv.L.pp` for 256-bit AVX2/FMA (`L=1`).
    #[inline]
    fn vex3(
        &mut self,
        r_ext: bool,
        x_ext: bool,
        b_ext: bool,
        mmmmm: u8,
        w: u8,
        vvvv: u8,
        l: u8,
        pp: u8,
    ) {
        let b1 = (if r_ext { 0 } else { 0x80 })
            | (if x_ext { 0 } else { 0x40 })
            | (if b_ext { 0 } else { 0x20 })
            | (mmmmm & 0x1F);
        let b2 = ((w & 1) << 7) | (((!vvvv) & 0x0F) << 3) | ((l & 1) << 2) | (pp & 0x03);
        self.buf.extend_from_slice(&[0xC4, b1, b2]);
    }

    /// `vmovups ymm<dst>, [rcx + off]` (`slots[reg]`, 32 bytes per slot)
    pub(super) fn vmovups_load_rcx(&mut self, dst: u8, off: u32) {
        self.vex3(false, false, false, 1, 0, 0, 1, 0);
        if off == 0 {
            self.buf.extend_from_slice(&[0x10, 0x01 | ((dst & 7) << 3)]);
        } else {
            self.buf.extend_from_slice(&[0x10, 0x81 | ((dst & 7) << 3)]);
            self.buf.extend_from_slice(&off.to_le_bytes());
        }
    }

    /// `vmovups [rcx + off], ymm<src>` (`slots[reg]`, 32 bytes per slot)
    pub(super) fn vmovups_store_rcx(&mut self, src: u8, off: u32) {
        self.vex3(false, false, false, 1, 0, 0, 1, 0);
        if off == 0 {
            self.buf.extend_from_slice(&[0x11, 0x01 | ((src & 7) << 3)]);
        } else {
            self.buf.extend_from_slice(&[0x11, 0x81 | ((src & 7) << 3)]);
            self.buf.extend_from_slice(&off.to_le_bytes());
        }
    }

    /// `vbroadcastss ymm<dst>, dword ptr [r8 + off]` (constant pool)
    pub(super) fn vbroadcastss_r8(&mut self, dst: u8, off: u32) {
        self.vex3(false, false, true, 2, 0, 0, 1, 1);
        self.buf.push(0x18);
        self.buf.push(0x80 | ((dst & 7) << 3));
        self.buf.extend_from_slice(&off.to_le_bytes());
    }

    /// `vbroadcastss ymm<dst>, dword ptr [rdx + off]` (hoisted 2D scalar from `scalars[reg]`)
    pub(super) fn vbroadcastss_rdx(&mut self, dst: u8, off: u32) {
        self.vex3(false, false, false, 2, 0, 0, 1, 1);
        self.buf.push(0x18);
        self.buf.push(0x82 | ((dst & 7) << 3));
        self.buf.extend_from_slice(&off.to_le_bytes());
    }

    /// `v<op>ps ymm<dst>, ymm<lhs>, ymm<rhs>` (0F map, pp=0)
    pub(super) fn vps_rr(&mut self, opcode: u8, dst: u8, lhs: u8, rhs: u8) {
        self.vex3(false, false, false, 1, 0, lhs, 1, 0);
        self.buf
            .extend_from_slice(&[opcode, 0xC0 | ((dst & 7) << 3) | (rhs & 7)]);
    }

    /// `vsqrtps ymm<dst>, ymm<src>`
    pub(super) fn vsqrtps(&mut self, dst: u8, src: u8) {
        self.vex3(false, false, false, 1, 0, 0, 1, 0);
        self.buf
            .extend_from_slice(&[0x51, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    /// `vfmadd213ps ymm<dst>, ymm<src1>, ymm<src2>` -> `dst = dst * src1 + src2`
    pub(super) fn vfmadd213ps(&mut self, dst: u8, src1: u8, src2: u8) {
        self.vex3(false, false, false, 2, 0, src1, 1, 1);
        self.buf
            .extend_from_slice(&[0xA8, 0xC0 | ((dst & 7) << 3) | (src2 & 7)]);
    }

    /// `vcmpps ymm<dst>, ymm<lhs>, ymm<rhs>, imm8`
    pub(super) fn vcmpps(&mut self, dst: u8, lhs: u8, rhs: u8, pred: u8) {
        self.vex3(false, false, false, 1, 0, lhs, 1, 0);
        self.buf
            .extend_from_slice(&[0xC2, 0xC0 | ((dst & 7) << 3) | (rhs & 7), pred]);
    }

    /// `vblendvps ymm<dst>, ymm<false_src>, ymm<true_src>, ymm<mask>`
    pub(super) fn vblendvps(&mut self, dst: u8, false_src: u8, true_src: u8, mask: u8) {
        self.vex3(false, false, false, 3, 0, false_src, 1, 1);
        self.buf.extend_from_slice(&[
            0x4A,
            0xC0 | ((dst & 7) << 3) | (true_src & 7),
            (mask & 7) << 4,
        ]);
    }

    pub(super) fn vzeroupper(&mut self) {
        self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }
}
