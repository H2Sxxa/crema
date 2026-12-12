use super::super::ir::DagInst;
use super::emitter::X64Avx2Emitter;

/// Local 6-register (`ymm0`–`ymm5`) allocator keeping SSA intermediates off memory.
///
/// Only volatile registers are used (100% Win64 and SysV ABI safe without callee-save spills).
pub(super) struct RegAlloc6<'a> {
    owner: [Option<u16>; 6],
    dirty: [bool; 6],
    pub(super) pinned: [bool; 6],
    last_use: &'a [usize],
    live_out: &'a [bool],
}

impl<'a> RegAlloc6<'a> {
    pub(super) fn new(last_use: &'a [usize], live_out: &'a [bool]) -> Self {
        Self {
            owner: [None; 6],
            dirty: [false; 6],
            pinned: [false; 6],
            last_use,
            live_out,
        }
    }

    pub(super) fn unpin_all(&mut self) {
        self.pinned = [false; 6];
    }

    fn evict_one(&mut self, em: &mut X64Avx2Emitter, cur_inst: usize) -> u8 {
        // 1. Free slot
        for y in 0..6 {
            if !self.pinned[y] && self.owner[y].is_none() {
                return y as u8;
            }
        }
        // 2. Dead intermediate (past last use and not live-out)
        for y in 0..6 {
            if !self.pinned[y]
                && let Some(r) = self.owner[y]
            {
                let ri = r as usize;
                if self.last_use[ri] < cur_inst && !self.live_out[ri] {
                    self.owner[y] = None;
                    self.dirty[y] = false;
                    return y as u8;
                }
            }
        }
        // 3. Clean slot (already in memory or 2D scalar)
        for y in 0..6 {
            if !self.pinned[y] && !self.dirty[y] {
                self.owner[y] = None;
                return y as u8;
            }
        }
        // 4. Spill oldest dirty unpinned slot to `slots[r]`
        for y in 0..6 {
            if !self.pinned[y] {
                if let Some(r) = self.owner[y] {
                    em.vmovups_store_rcx(y as u8, (r as u32) * 32);
                }
                self.owner[y] = None;
                self.dirty[y] = false;
                return y as u8;
            }
        }
        unreachable!("RegAlloc6: all 6 YMM registers pinned simultaneously")
    }

    pub(super) fn load(
        &mut self,
        em: &mut X64Avx2Emitter,
        insts: &[DagInst],
        reg: u16,
        cur_inst: usize,
    ) -> u8 {
        for y in 0..6 {
            if self.owner[y] == Some(reg) {
                self.pinned[y] = true;
                return y as u8;
            }
        }
        let y = self.evict_one(em, cur_inst) as usize;
        if insts[reg as usize].y_invariant {
            em.vbroadcastss_rdx(y as u8, (reg as u32) * 4);
        } else {
            em.vmovups_load_rcx(y as u8, (reg as u32) * 32);
        }
        self.owner[y] = Some(reg);
        self.dirty[y] = false;
        self.pinned[y] = true;
        y as u8
    }

    pub(super) fn alloc_temp(&mut self, em: &mut X64Avx2Emitter, cur_inst: usize) -> u8 {
        let y = self.evict_one(em, cur_inst) as usize;
        self.owner[y] = None;
        self.dirty[y] = false;
        self.pinned[y] = true;
        y as u8
    }

    pub(super) fn bind_dst(&mut self, y: u8, dst_reg: u16) {
        for slot in &mut self.owner {
            if *slot == Some(dst_reg) {
                *slot = None;
            }
        }
        let yi = y as usize;
        self.owner[yi] = Some(dst_reg);
        self.dirty[yi] = true;
    }

    pub(super) fn flush_live_outs(&mut self, em: &mut X64Avx2Emitter) {
        for y in 0..6 {
            if self.dirty[y]
                && let Some(r) = self.owner[y]
                && self.live_out[r as usize]
            {
                em.vmovups_store_rcx(y as u8, (r as u32) * 32);
                self.dirty[y] = false;
            }
        }
    }
}
