//! Runs a module compiled from Rust (tests/fixtures/ops.rs) through the
//! interpreter and checks results against the same code run natively.

use std::sync::{Arc, Mutex};

use atlas_mod::wasm::{Caller, Instance, Limits, Linker, Module, Trap, Val};

struct Host {
    log: Arc<Mutex<Vec<String>>>,
}

fn instance() -> Instance<Host> {
    let bytes = include_bytes!("fixtures/ops.wasm");
    let module = Arc::new(Module::parse(bytes).expect("parse"));
    let mut linker: Linker<Host> = Linker::new();
    linker.func("env", "host_add", |_: &mut Caller<Host>, a: i32, b: i32| -> i32 { a + b });
    linker.func("env", "host_log", |c: &mut Caller<Host>, p: u32, n: u32| -> Result<(), Trap> {
        let s = c.read_string(p, n)?;
        c.data().log.lock().unwrap().push(s);
        Ok(())
    });
    Instance::new(module, &linker, Host { log: Default::default() }, Limits::default()).expect("instantiate")
}

fn i32_of(inst: &mut Instance<Host>, f: &str, args: &[Val]) -> i32 {
    match inst.call(f, args).unwrap_or_else(|t| panic!("{f}: {t}"))[0] {
        Val::I32(v) => v,
        v => panic!("{f}: {v:?}"),
    }
}

fn i64_of(inst: &mut Instance<Host>, f: &str, args: &[Val]) -> i64 {
    match inst.call(f, args).unwrap()[0] {
        Val::I64(v) => v,
        v => panic!("{f}: {v:?}"),
    }
}

fn f64_of(inst: &mut Instance<Host>, f: &str, args: &[Val]) -> f64 {
    match inst.call(f, args).unwrap()[0] {
        Val::F64(v) => v,
        v => panic!("{f}: {v:?}"),
    }
}

#[test]
fn integer_math() {
    let mut w = instance();
    assert_eq!(i32_of(&mut w, "fib", &[Val::I32(20)]), 6765);
    let sum = |n: i64| (1..=n).fold(0i64, |s, i| s.wrapping_add(i ^ (s >> 3)));
    assert_eq!(i64_of(&mut w, "sum_to", &[Val::I64(100_000)]), sum(100_000));
    let mix = |mut x: u64| {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    };
    for x in [0u64, 1, 0xDEAD_BEEF_CAFE_F00D, u64::MAX] {
        assert_eq!(i64_of(&mut w, "mix64", &[Val::I64(x as i64)]) as u64, mix(x));
    }
    assert_eq!(i32_of(&mut w, "divs", &[Val::I32(-7), Val::I32(2)]), -3);
    assert_eq!(i32_of(&mut w, "divu", &[Val::I32(-7), Val::I32(2)]) as u32, (-7i32 as u32) / 2);
    assert_eq!(i32_of(&mut w, "rems", &[Val::I32(-7), Val::I32(3)]), -1);
    assert_eq!(i64_of(&mut w, "divs64", &[Val::I64(-1 << 40), Val::I64(3)]), (-1i64 << 40) / 3);
    assert_eq!(i32_of(&mut w, "rotl", &[Val::I32(0x8000_0001u32 as i32), Val::I32(4)]) as u32, 0x8000_0001u32.rotate_left(4));
    assert_eq!(i32_of(&mut w, "clz", &[Val::I32(0x0001_0000)]), 15);
    assert_eq!(i32_of(&mut w, "popcnt64", &[Val::I64(-1)]), 64);
    assert_eq!(i32_of(&mut w, "sext8", &[Val::I32(0xF0)]), -16);
}

#[test]
fn float_math() {
    let mut w = instance();
    let f = |x: f64| {
        x.sqrt() + (x * 0.3).floor() + (x * 0.7).ceil() + (-x * 0.5).trunc() + (x * 0.25).round_ties_even()
            + x.min(2.0) + x.max(-1.0) + 1.5f64.copysign(-x)
    };
    for x in [0.0, 2.5, 9.0, 123.456, 1e6] {
        assert_eq!(f64_of(&mut w, "fmath", &[Val::F64(x)]), f(x), "fmath({x})");
    }
    let r = w.call("fmathf", &[Val::F32(7.0)]).unwrap()[0];
    assert_eq!(r, Val::F32(7.0f32.sqrt() * 2.0 - 7.0 / 3.0 + 7.0));
    assert_eq!(i32_of(&mut w, "f2i", &[Val::F64(-3.99)]), -3);
    assert_eq!(i32_of(&mut w, "f2u", &[Val::F32(4e9)]) as u32, 4_000_000_000);
    // Rust `as` saturates (trunc_sat instructions).
    assert_eq!(i32_of(&mut w, "f2i", &[Val::F64(f64::NAN)]), 0);
    assert_eq!(i32_of(&mut w, "f2i", &[Val::F64(3e9)]), i32::MAX);
    assert_eq!(i32_of(&mut w, "f2u", &[Val::F32(-5.0)]), 0);
    assert_eq!(f64_of(&mut w, "i2f", &[Val::I64(-5)]), -5.0 + (-5i64 as u32) as f32 as f64);
}

/// A one-function module `t(param) -> result` with the given body.
fn tiny(param: u8, result: u8, body: &[u8]) -> Instance<()> {
    let mut code = vec![0u8]; // no locals
    code.extend_from_slice(body);
    code.push(0x0B);
    let mut m = b"\0asm\x01\0\0\0".to_vec();
    m.extend_from_slice(&[1, 6, 1, 0x60, 1, param, 1, result]);
    m.extend_from_slice(&[3, 2, 1, 0]);
    m.extend_from_slice(&[7, 5, 1, 1, b't', 0, 0]);
    m.extend_from_slice(&[10, code.len() as u8 + 2, 1, code.len() as u8]);
    m.extend_from_slice(&code);
    let module = Arc::new(Module::parse(&m).expect("tiny module"));
    Instance::new(module, &Linker::new(), (), Limits::default()).unwrap()
}

#[test]
fn trapping_division() {
    // local.get 0; i32.const 0; i32.div_s
    let mut t = tiny(0x7F, 0x7F, &[0x20, 0, 0x41, 0, 0x6D]);
    assert_eq!(t.call("t", &[Val::I32(5)]), Err(Trap::DivisionByZero));
    // local.get 0; i32.const -1; i32.div_s
    let mut t = tiny(0x7F, 0x7F, &[0x20, 0, 0x41, 0x7F, 0x6D]);
    assert_eq!(t.call("t", &[Val::I32(i32::MIN)]), Err(Trap::IntegerOverflow));
    assert_eq!(t.call("t", &[Val::I32(6)]), Ok(vec![Val::I32(-6)]));
    // local.get 0; i32.const -1; i32.rem_s  (MIN % -1 = 0, no trap)
    let mut t = tiny(0x7F, 0x7F, &[0x20, 0, 0x41, 0x7F, 0x6F]);
    assert_eq!(t.call("t", &[Val::I32(i32::MIN)]), Ok(vec![Val::I32(0)]));
}

#[test]
fn trapping_and_saturating_conversions() {
    // local.get 0; i32.trunc_f64_s
    let mut t = tiny(0x7C, 0x7F, &[0x20, 0, 0xAA]);
    assert_eq!(t.call("t", &[Val::F64(f64::NAN)]), Err(Trap::InvalidConversion));
    assert_eq!(t.call("t", &[Val::F64(3e9)]), Err(Trap::IntegerOverflow));
    assert_eq!(t.call("t", &[Val::F64(-2147483648.9)]), Ok(vec![Val::I32(i32::MIN)]));
    // local.get 0; i64.trunc_f32_u
    let mut t = tiny(0x7D, 0x7E, &[0x20, 0, 0xAF]);
    assert_eq!(t.call("t", &[Val::F32(-0.9)]), Ok(vec![Val::I64(0)]));
    assert_eq!(t.call("t", &[Val::F32(-1.0)]), Err(Trap::IntegerOverflow));
    // local.get 0; i32.trunc_sat_f64_u
    let mut t = tiny(0x7C, 0x7F, &[0x20, 0, 0xFC, 3]);
    assert_eq!(t.call("t", &[Val::F64(1e20)]), Ok(vec![Val::I32(-1)]));
    assert_eq!(t.call("t", &[Val::F64(f64::NAN)]), Ok(vec![Val::I32(0)]));
    // f32 min/max with signed zeros and NaN: local.get 0; f32.const -0; f32.min
    let mut t = tiny(0x7D, 0x7D, &[0x20, 0, 0x43, 0, 0, 0, 0x80, 0x96]);
    assert_eq!(t.call("t", &[Val::F32(0.0)]), Ok(vec![Val::F32(-0.0)]));
    assert!(matches!(t.call("t", &[Val::F32(f32::NAN)]).unwrap()[0], Val::F32(x) if x.is_nan()));
    let r = t.call("t", &[Val::F32(0.0)]).unwrap()[0];
    assert!(matches!(r, Val::F32(x) if x.is_sign_negative()));
}

#[test]
fn control_flow_memory_and_host() {
    let mut w = instance();
    assert_eq!(i32_of(&mut w, "apply", &[Val::I32(0), Val::I32(5)]), 25);
    assert_eq!(i32_of(&mut w, "apply", &[Val::I32(1), Val::I32(3)]), 27);
    assert_eq!(i32_of(&mut w, "apply", &[Val::I32(2), Val::I32(3)]), -3);
    for x in -2..10 {
        let want = if (0..8).contains(&x) { 10 + x } else { -1 };
        assert_eq!(i32_of(&mut w, "classify", &[Val::I32(x)]), want);
    }
    // CRC-32 with a table built in linear memory.
    let crc = |n: u32| {
        let table: Vec<u32> = (0..256u32)
            .map(|i| (0..8).fold(i, |c, _| if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 }))
            .collect();
        !(0..n).fold(!0u32, |c, i| table[((c ^ i.wrapping_mul(7)) & 0xFF) as usize] ^ (c >> 8))
    };
    assert_eq!(i32_of(&mut w, "crc", &[Val::I32(1000)]) as u32, crc(1000));
    assert_eq!(i32_of(&mut w, "copy_fill", &[Val::I32(200)]), 200 * b'x' as i32);
    let pages = w.memory().len() / 65536;
    assert_eq!(i32_of(&mut w, "grow", &[]), pages as i32 + 2);
    assert_eq!(i32_of(&mut w, "call_host", &[Val::I32(5)]), 210);
    assert_eq!(w.data().log.lock().unwrap().as_slice(), ["hello"]);
}

#[test]
fn traps_and_limits() {
    let mut w = instance();
    // Rust checks for zero itself and panics, which aborts via `unreachable`.
    assert_eq!(w.call("divs", &[Val::I32(1), Val::I32(0)]), Err(Trap::Unreachable));
    assert_eq!(i32_of(&mut w, "divs", &[Val::I32(i32::MIN), Val::I32(-1)]), i32::MIN);
    assert_eq!(w.call("oob", &[]), Err(Trap::MemoryOutOfBounds));
    assert_eq!(w.call("boom", &[]), Err(Trap::Unreachable));
    w.set_fuel(1_000_000);
    assert_eq!(w.call("spin", &[]), Err(Trap::OutOfFuel));
    w.set_fuel(u64::MAX);
    assert!(matches!(w.call("deep", &[Val::I32(100_000)]), Err(Trap::CallStackExhausted)));
    // The instance stays usable after traps.
    assert_eq!(i32_of(&mut w, "deep", &[Val::I32(100)]), 5050);
    assert!(matches!(w.call("fib", &[Val::I64(1)]), Err(Trap::BadCall(_))));
    assert!(matches!(w.call("nope", &[]), Err(Trap::BadCall(_))));
}

#[test]
fn rejects_bad_modules_and_links() {
    assert!(Module::parse(b"\0asm\x02\0\0\0").is_err());
    assert!(Module::parse(b"not wasm").is_err());
    let bytes = include_bytes!("fixtures/ops.wasm");
    // Truncations must fail cleanly, never panic.
    for n in (8..bytes.len()).step_by(37) {
        let _ = Module::parse(&bytes[..n]);
    }
    let module = Arc::new(Module::parse(bytes).unwrap());
    let linker: Linker<()> = Linker::new();
    let err = Instance::new(module.clone(), &linker, (), Limits::default()).err().unwrap();
    assert!(err.contains("unknown import `env."), "{err}");
    let mut wrong: Linker<()> = Linker::new();
    wrong.func("env", "host_add", |_: &mut Caller<()>, a: i64| -> i64 { a });
    wrong.func("env", "host_log", |_: &mut Caller<()>, _: i32, _: i32| {});
    assert!(Instance::new(module, &wrong, (), Limits::default()).is_err());
}

#[test]
fn speed() {
    // Not an assertion on speed (CI machines vary), just a figure in the log.
    let mut w = instance();
    let t = std::time::Instant::now();
    w.set_fuel(u64::MAX);
    assert_eq!(i32_of(&mut w, "fib", &[Val::I32(27)]), 196418);
    let used = u64::MAX - w.fuel();
    let s = t.elapsed().as_secs_f64();
    eprintln!("fib(27): {used} instructions in {:.1} ms = {:.0} M instr/s", s * 1000.0, used as f64 / s / 1e6);
}
