#[cfg(all(target_arch = "x86_64", windows))]
pub(super) unsafe fn alloc_rw_pages(size: usize) -> *mut u8 {
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
    }
    const MEM_COMMIT_RESERVE: u32 = 0x1000 | 0x2000;
    const PAGE_READWRITE: u32 = 0x04;
    unsafe {
        VirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_COMMIT_RESERVE,
            PAGE_READWRITE,
        )
    }
}

#[cfg(all(target_arch = "x86_64", windows))]
pub(super) unsafe fn make_rx_pages(ptr: *mut u8, size: usize) -> bool {
    unsafe extern "system" {
        fn VirtualProtect(
            addr: *mut u8,
            size: usize,
            new_protect: u32,
            old_protect: *mut u32,
        ) -> i32;
        fn FlushInstructionCache(process: isize, base: *const u8, size: usize) -> i32;
    }
    const PAGE_EXECUTE_READ: u32 = 0x20;
    let mut old = 0u32;
    let ok = unsafe { VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &mut old) != 0 };
    if ok {
        unsafe {
            let _ = FlushInstructionCache(-1isize, ptr, size);
        }
    }
    ok
}

#[cfg(all(target_arch = "x86_64", windows))]
pub(super) unsafe fn free_exec_pages(ptr: *mut u8, _size: usize) {
    unsafe extern "system" {
        fn VirtualFree(addr: *mut u8, size: usize, free_type: u32) -> i32;
    }
    const MEM_RELEASE: u32 = 0x8000;
    unsafe {
        let _ = VirtualFree(ptr, 0, MEM_RELEASE);
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
pub(super) unsafe fn alloc_rw_pages(size: usize) -> *mut u8 {
    unsafe extern "C" {
        fn mmap(
            addr: *mut u8,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut u8;
    }
    const PROT_RW: i32 = 1 | 2;
    #[cfg(target_os = "macos")]
    const MAP_PRIVATE_ANON: i32 = 0x0002 | 0x1000;
    #[cfg(not(target_os = "macos"))]
    const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
    let p = unsafe { mmap(std::ptr::null_mut(), size, PROT_RW, MAP_PRIVATE_ANON, -1, 0) };
    if p as isize == -1 {
        std::ptr::null_mut()
    } else {
        p
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
pub(super) unsafe fn make_rx_pages(ptr: *mut u8, size: usize) -> bool {
    unsafe extern "C" {
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    }
    const PROT_RX: i32 = 1 | 4;
    unsafe { mprotect(ptr, size, PROT_RX) == 0 }
}

#[cfg(all(target_arch = "x86_64", unix))]
pub(super) unsafe fn free_exec_pages(ptr: *mut u8, size: usize) {
    unsafe extern "C" {
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }
    unsafe {
        let _ = munmap(ptr, size);
    }
}
