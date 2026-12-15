//! Test program for the atlas-mod WebAssembly interpreter. Rebuild with
//! `./build.sh` in this folder (needs the wasm32-unknown-unknown target).
// With std: on wasm32 its float math lowers to wasm instructions.
use std::hint::black_box;

#[link(wasm_import_module = "env")]
unsafe extern "C" {
    fn host_add(a: i32, b: i32) -> i32;
    fn host_log(p: *const u8, len: usize);
}

#[unsafe(no_mangle)]
pub extern "C" fn fib(n: i32) -> i32 {
    if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}

#[unsafe(no_mangle)]
pub extern "C" fn sum_to(n: i64) -> i64 {
    let mut s = 0i64;
    for i in 1..=n {
        s = s.wrapping_add(i ^ (s >> 3));
    }
    s
}

#[unsafe(no_mangle)]
pub extern "C" fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Rust checks division itself (a zero divisor panics → `unreachable`).
#[unsafe(no_mangle)]
pub extern "C" fn divs(a: i32, b: i32) -> i32 {
    a.wrapping_div(b)
}

#[unsafe(no_mangle)]
pub extern "C" fn divu(a: u32, b: u32) -> u32 {
    a / b
}

#[unsafe(no_mangle)]
pub extern "C" fn rems(a: i32, b: i32) -> i32 {
    a.wrapping_rem(b)
}

#[unsafe(no_mangle)]
pub extern "C" fn divs64(a: i64, b: i64) -> i64 {
    a.wrapping_div(b)
}

#[unsafe(no_mangle)]
pub extern "C" fn rotl(x: u32, n: u32) -> u32 {
    x.rotate_left(n)
}

#[unsafe(no_mangle)]
pub extern "C" fn clz(x: u32) -> u32 {
    x.leading_zeros()
}

#[unsafe(no_mangle)]
pub extern "C" fn popcnt64(x: u64) -> u32 {
    x.count_ones()
}

#[unsafe(no_mangle)]
pub extern "C" fn sext8(x: i32) -> i32 {
    x as i8 as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn fmath(x: f64) -> f64 {
    x.sqrt() + (x * 0.3).floor() + (x * 0.7).ceil() + (-x * 0.5).trunc() + (x * 0.25).round_ties_even()
        + x.min(2.0) + x.max(-1.0) + 1.5f64.copysign(-x)
}

#[unsafe(no_mangle)]
pub extern "C" fn fmathf(x: f32) -> f32 {
    x.sqrt() * 2.0 - x / 3.0 + (-x).abs()
}

/// `as` saturates in Rust → `trunc_sat` instructions.
#[unsafe(no_mangle)]
pub extern "C" fn f2i(x: f64) -> i32 {
    x as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn f2u(x: f32) -> u32 {
    x as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn i2f(x: i64) -> f64 {
    x as f64 + (x as u32) as f32 as f64
}

fn sq(x: i32) -> i32 {
    x * x
}
fn cube(x: i32) -> i32 {
    x * x * x
}
fn neg(x: i32) -> i32 {
    -x
}

/// Indirect calls through a function table.
#[unsafe(no_mangle)]
pub extern "C" fn apply(which: i32, x: i32) -> i32 {
    let ops: [fn(i32) -> i32; 3] = [sq, cube, neg];
    black_box(ops[(which % 3) as usize])(x)
}

/// A dense match → `br_table`.
#[unsafe(no_mangle)]
pub extern "C" fn classify(x: i32) -> i32 {
    match black_box(x) {
        0 => black_box(10),
        1 => black_box(11),
        2 => black_box(12),
        3 => black_box(13),
        4 => black_box(14),
        5 => black_box(15),
        6 => black_box(16),
        7 => black_box(17),
        _ => -1,
    }
}

static mut TABLE: [u32; 256] = [0; 256];

/// CRC-32 with a table in linear memory.
#[unsafe(no_mangle)]
pub extern "C" fn crc(n: u32) -> u32 {
    let table = unsafe { &mut *core::ptr::addr_of_mut!(TABLE) };
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    let mut c = !0u32;
    for i in 0..n {
        c = table[((c ^ i.wrapping_mul(7)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

/// Block copies and fills → `memory.copy` / `memory.fill`.
#[unsafe(no_mangle)]
pub extern "C" fn copy_fill(n: usize) -> u32 {
    let mut a = [0u8; 300];
    let mut b = [0u8; 300];
    a.fill(black_box(b'x'));
    let n = n.min(300);
    b[..n].copy_from_slice(&a[..n]);
    black_box(&b).iter().map(|&v| v as u32).sum()
}

#[unsafe(no_mangle)]
pub extern "C" fn grow() -> i32 {
    let before = core::arch::wasm32::memory_size(0);
    let r = core::arch::wasm32::memory_grow(0, 2);
    let after = core::arch::wasm32::memory_size(0);
    let p = (after * 65536 - 1) as *mut u8;
    unsafe {
        p.write_volatile(42);
        if r == before && after == before + 2 && p.read_volatile() == 42 { after as i32 } else { -1 }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn call_host(a: i32) -> i32 {
    unsafe {
        host_log(b"hello".as_ptr(), 5);
        host_add(a, 100) * 2
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn oob() -> i32 {
    unsafe { (0x7FFF_FFF0 as *const i32).read_volatile() }
}

#[unsafe(no_mangle)]
pub extern "C" fn boom() {
    core::arch::wasm32::unreachable()
}

#[unsafe(no_mangle)]
pub extern "C" fn spin() {
    let mut i = 0u32;
    loop {
        i = black_box(i.wrapping_add(1));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn deep(n: i32) -> i32 {
    if n == 0 { 0 } else { black_box(deep(black_box(n - 1))) + n }
}
