//! A small, self-contained WebAssembly interpreter for mod code.
//!
//! * **Sandboxed**: a module only sees its own linear memory and the host
//!   functions the [`Linker`] gives it. Malformed or hostile modules fail to
//!   load or trap; they cannot touch host memory (this is all safe Rust).
//! * **Bounded**: [`Limits`] cap memory, call depth and value stack, and
//!   *fuel* caps the number of executed instructions per call, so a mod
//!   with an endless loop traps instead of freezing the game.
//! * **Portable**: one `.wasm` file runs on every platform the engine does.
//!
//! The interpreter executes pre-decoded instructions with resolved branch
//! targets. It is roughly an order of magnitude slower than native code —
//! fine for gameplay logic, as long as heavy lifting (physics, queries,
//! rendering) is done by host functions.

mod decode;
mod exec;

pub use decode::{ExportKind, Limits as TableLimits, Module};
pub use exec::{Caller, Instance};

use std::fmt;
use std::sync::Arc;

/// Representation of a null reference on the value stack.
pub(crate) const NULL_REF: u64 = u64::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValType {
    I32,
    I64,
    F32,
    F64,
    FuncRef,
    ExternRef,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct FuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
}

impl fmt::Display for FuncType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} -> {:?}", self.params, self.results)
    }
}

/// A typed value crossing the host/guest boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Val {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    /// Function reference (`None` = null).
    FuncRef(Option<u32>),
}

impl Val {
    pub fn ty(&self) -> ValType {
        match self {
            Val::I32(_) => ValType::I32,
            Val::I64(_) => ValType::I64,
            Val::F32(_) => ValType::F32,
            Val::F64(_) => ValType::F64,
            Val::FuncRef(_) => ValType::FuncRef,
        }
    }

    pub(crate) fn to_raw(self) -> u64 {
        match self {
            Val::I32(v) => v as u32 as u64,
            Val::I64(v) => v as u64,
            Val::F32(v) => v.to_bits() as u64,
            Val::F64(v) => v.to_bits(),
            Val::FuncRef(r) => r.map_or(NULL_REF, |i| i as u64),
        }
    }

    pub(crate) fn from_raw(ty: ValType, raw: u64) -> Self {
        match ty {
            ValType::I32 => Val::I32(raw as u32 as i32),
            ValType::I64 => Val::I64(raw as i64),
            ValType::F32 => Val::F32(f32::from_bits(raw as u32)),
            ValType::F64 => Val::F64(f64::from_bits(raw)),
            ValType::FuncRef | ValType::ExternRef => Val::FuncRef((raw != NULL_REF).then_some(raw as u32)),
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        if let Val::I32(v) = self { Some(*v) } else { None }
    }
}

/// Why guest execution stopped abnormally.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trap {
    Unreachable,
    MemoryOutOfBounds,
    TableOutOfBounds,
    DivisionByZero,
    IntegerOverflow,
    InvalidConversion,
    UninitializedElement,
    IndirectCallTypeMismatch,
    CallStackExhausted,
    ValueStackExhausted,
    /// The fuel (instruction budget) of this call ran out.
    OutOfFuel,
    /// The module did something a validator would have rejected.
    InvalidCode(&'static str),
    /// Raised by a host function.
    Host(String),
    /// Calling convention errors on the host side.
    BadCall(String),
}

impl fmt::Display for Trap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Trap::Unreachable => f.write_str("unreachable executed"),
            Trap::MemoryOutOfBounds => f.write_str("out-of-bounds memory access"),
            Trap::TableOutOfBounds => f.write_str("out-of-bounds table access"),
            Trap::DivisionByZero => f.write_str("integer division by zero"),
            Trap::IntegerOverflow => f.write_str("integer overflow"),
            Trap::InvalidConversion => f.write_str("invalid conversion to integer"),
            Trap::UninitializedElement => f.write_str("uninitialized table element"),
            Trap::IndirectCallTypeMismatch => f.write_str("indirect call type mismatch"),
            Trap::CallStackExhausted => f.write_str("call stack exhausted"),
            Trap::ValueStackExhausted => f.write_str("value stack exhausted"),
            Trap::OutOfFuel => f.write_str("instruction budget exceeded"),
            Trap::InvalidCode(m) => write!(f, "invalid code: {m}"),
            Trap::Host(m) => write!(f, "host: {m}"),
            Trap::BadCall(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for Trap {}

/// Resource caps for one instance.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Linear memory cap in 64 KiB pages.
    pub max_memory_pages: u32,
    pub max_table_elements: u32,
    pub max_call_depth: usize,
    /// Value stack cap (locals + operands), in values.
    pub max_stack: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self { max_memory_pages: 1024, max_table_elements: 100_000, max_call_depth: 512, max_stack: 1 << 20 }
    }
}

type HostFn<T> = dyn Fn(&mut Caller<'_, T>, &mut [u64]) -> Result<(), Trap> + Send + Sync;

/// A function the host offers to guests. The raw form receives the
/// arguments in `args[..params]` and writes results to `args[..results]`
/// (the slice is long enough for both).
pub struct HostFunc<T> {
    pub(crate) ty: FuncType,
    pub(crate) f: Arc<HostFn<T>>,
}

impl<T> Clone for HostFunc<T> {
    fn clone(&self) -> Self {
        Self { ty: self.ty.clone(), f: self.f.clone() }
    }
}

impl<T> HostFunc<T> {
    pub fn raw(ty: FuncType, f: impl Fn(&mut Caller<'_, T>, &mut [u64]) -> Result<(), Trap> + Send + Sync + 'static) -> Self {
        Self { ty, f: Arc::new(f) }
    }

    pub fn ty(&self) -> &FuncType {
        &self.ty
    }
}

/// Rust types usable as host function parameters/results.
pub trait WasmTy: Sized {
    const TY: ValType;
    fn from_raw(raw: u64) -> Self;
    fn to_raw(self) -> u64;
}

macro_rules! wasm_ty {
    ($t:ty, $vt:ident, |$r:ident| $from:expr, |$v:ident| $to:expr) => {
        impl WasmTy for $t {
            const TY: ValType = ValType::$vt;
            fn from_raw($r: u64) -> Self {
                $from
            }
            fn to_raw(self) -> u64 {
                let $v = self;
                $to
            }
        }
    };
}
wasm_ty!(i32, I32, |r| r as u32 as i32, |v| v as u32 as u64);
wasm_ty!(u32, I32, |r| r as u32, |v| v as u64);
wasm_ty!(i64, I64, |r| r as i64, |v| v as u64);
wasm_ty!(u64, I64, |r| r, |v| v);
wasm_ty!(f32, F32, |r| f32::from_bits(r as u32), |v| v.to_bits() as u64);
wasm_ty!(f64, F64, |r| f64::from_bits(r), |v| v.to_bits());

/// Host function return values: `()`, one [`WasmTy`], or a `Result` of
/// either (an `Err` traps the guest).
pub trait WasmRet {
    fn types() -> Vec<ValType>;
    fn store(self, out: &mut [u64]) -> Result<(), Trap>;
}

impl WasmRet for () {
    fn types() -> Vec<ValType> {
        Vec::new()
    }
    fn store(self, _: &mut [u64]) -> Result<(), Trap> {
        Ok(())
    }
}

impl<W: WasmTy> WasmRet for W {
    fn types() -> Vec<ValType> {
        vec![W::TY]
    }
    fn store(self, out: &mut [u64]) -> Result<(), Trap> {
        out[0] = self.to_raw();
        Ok(())
    }
}

impl<R: WasmRet> WasmRet for Result<R, Trap> {
    fn types() -> Vec<ValType> {
        R::types()
    }
    fn store(self, out: &mut [u64]) -> Result<(), Trap> {
        self?.store(out)
    }
}

/// Closures convertible to host functions:
/// `|caller: &mut Caller<T>, a: i32, b: f32| -> i64 { .. }`.
pub trait IntoHostFunc<T, Args, Ret> {
    fn into_host_func(self) -> HostFunc<T>;
}

macro_rules! into_host {
    ($($a:ident),*) => {
        #[allow(non_snake_case, unused_mut, unused_variables, unused_assignments)]
        impl<T, F, R, $($a: WasmTy),*> IntoHostFunc<T, ($($a,)*), R> for F
        where
            F: Fn(&mut Caller<'_, T>, $($a),*) -> R + Send + Sync + 'static,
            R: WasmRet,
        {
            fn into_host_func(self) -> HostFunc<T> {
                let ty = FuncType { params: vec![$($a::TY),*], results: R::types() };
                HostFunc::raw(ty, move |c, raw| {
                    let mut i = 0;
                    $(let $a = $a::from_raw(raw[i]); i += 1;)*
                    (self)(c, $($a),*).store(raw)
                })
            }
        }
    };
}
into_host!();
into_host!(A1);
into_host!(A1, A2);
into_host!(A1, A2, A3);
into_host!(A1, A2, A3, A4);
into_host!(A1, A2, A3, A4, A5);
into_host!(A1, A2, A3, A4, A5, A6);

/// The set of host functions (`module.name`) guests may import.
pub struct Linker<T> {
    pub(crate) funcs: std::collections::HashMap<(String, String), HostFunc<T>>,
}

impl<T> Default for Linker<T> {
    fn default() -> Self {
        Self { funcs: Default::default() }
    }
}

impl<T> Clone for Linker<T> {
    fn clone(&self) -> Self {
        Self { funcs: self.funcs.clone() }
    }
}

impl<T> Linker<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Defines (or replaces) `module.name` from a typed closure.
    pub fn func<Args, Ret>(&mut self, module: &str, name: &str, f: impl IntoHostFunc<T, Args, Ret>) -> &mut Self {
        self.define(module, name, f.into_host_func())
    }

    pub fn define(&mut self, module: &str, name: &str, f: HostFunc<T>) -> &mut Self {
        self.funcs.insert((module.to_owned(), name.to_owned()), f);
        self
    }

    pub fn get(&self, module: &str, name: &str) -> Option<&HostFunc<T>> {
        self.funcs.get(&(module.to_owned(), name.to_owned()))
    }

    /// `(module, name, type)` of everything defined, sorted (for docs/SDKs).
    pub fn functions(&self) -> Vec<(&str, &str, &FuncType)> {
        let mut v: Vec<_> = self.funcs.iter().map(|((m, n), f)| (m.as_str(), n.as_str(), &f.ty)).collect();
        v.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        v
    }
}
