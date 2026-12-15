//! A tiny mod script using the raw atlas script ABI plus a test "game"
//! module. Rebuild with `./build.sh`.
#![no_std]

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

#[link(wasm_import_module = "atlas")]
unsafe extern "C" {
    fn log(level: i32, p: *const u8, n: usize);
    fn file_read(p: *const u8, n: usize, buf: *mut u8, cap: usize) -> i64;
    fn event_read(buf: *mut u8, cap: usize) -> i32;
}

#[link(wasm_import_module = "game")]
unsafe extern "C" {
    fn notify(p: *const u8, n: usize);
    fn spawn(x: f32, z: f32);
}

static mut FRAMES: u32 = 0;

#[unsafe(no_mangle)]
pub extern "C" fn atlas_init() -> i32 {
    unsafe {
        log(1, b"starting".as_ptr(), 8);
        let mut buf = [0u8; 64];
        let path = b"data/greeting.txt";
        let n = file_read(path.as_ptr(), path.len(), buf.as_mut_ptr(), buf.len());
        if n < 0 {
            return 1;
        }
        notify(buf.as_ptr(), (n as usize).min(64));
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn atlas_update(dt: f32) {
    unsafe {
        FRAMES += 1;
        if FRAMES == 3 {
            spawn(1.5, dt * 100.0);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn atlas_event(topic: i32, _len: i32) {
    let mut buf = [0u8; 32];
    unsafe {
        let n = event_read(buf.as_mut_ptr(), buf.len()) as usize;
        if topic == 7 {
            notify(buf.as_ptr(), n.min(32));
        }
    }
}
