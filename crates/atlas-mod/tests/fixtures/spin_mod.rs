//! A misbehaving mod: loops forever in update. Rebuild with `./build.sh`.
#![no_std]

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

#[unsafe(no_mangle)]
pub extern "C" fn atlas_update(_dt: f32) {
    let mut i = 0u32;
    loop {
        i = core::hint::black_box(i.wrapping_add(1));
    }
}
