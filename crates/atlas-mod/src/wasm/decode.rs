//! Binary decoder: `.wasm` bytes → [`Module`], with every function body
//! pre-compiled into a flat instruction array whose branches already know
//! their targets.

use std::collections::HashMap;

use super::{FuncType, ValType};

pub(crate) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

type R<T> = Result<T, String>;

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn u8(&mut self) -> R<u8> {
        let b = *self.data.get(self.pos).ok_or("unexpected end of data")?;
        self.pos += 1;
        Ok(b)
    }

    fn bytes(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len()).ok_or("unexpected end of data")?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn uleb(&mut self, bits: u32) -> R<u64> {
        let mut result = 0u64;
        let mut shift = 0;
        loop {
            let b = self.u8()?;
            if shift >= bits {
                return Err("LEB128 too long".into());
            }
            result |= ((b & 0x7F) as u64) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                if bits < 64 && result >> bits != 0 {
                    return Err("LEB128 out of range".into());
                }
                return Ok(result);
            }
        }
    }

    fn sleb(&mut self, bits: u32) -> R<i64> {
        let mut result = 0i64;
        let mut shift = 0;
        loop {
            let b = self.u8()?;
            if shift >= bits + 7 {
                return Err("LEB128 too long".into());
            }
            if shift < 64 {
                result |= ((b & 0x7F) as i64) << shift;
            }
            shift += 7;
            if b & 0x80 == 0 {
                if shift < 64 && b & 0x40 != 0 {
                    result |= -1i64 << shift;
                }
                return Ok(result);
            }
        }
    }

    pub fn u32(&mut self) -> R<u32> {
        self.uleb(32).map(|v| v as u32)
    }

    fn len(&mut self) -> R<usize> {
        let n = self.u32()? as usize;
        // Every element takes at least one byte.
        if n > self.data.len() - self.pos.min(self.data.len()) {
            return Err("vector length exceeds data".into());
        }
        Ok(n)
    }

    fn name(&mut self) -> R<String> {
        let n = self.len()?;
        std::str::from_utf8(self.bytes(n)?).map(str::to_owned).map_err(|_| "name is not UTF-8".into())
    }

    fn valtype(&mut self) -> R<ValType> {
        valtype(self.u8()?)
    }
}

fn valtype(b: u8) -> R<ValType> {
    Ok(match b {
        0x7F => ValType::I32,
        0x7E => ValType::I64,
        0x7D => ValType::F32,
        0x7C => ValType::F64,
        0x70 => ValType::FuncRef,
        0x6F => ValType::ExternRef,
        0x7B => return Err("SIMD (v128) is not supported".into()),
        _ => return Err(format!("unknown value type 0x{b:02x}")),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub min: u32,
    pub max: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalType {
    pub ty: ValType,
    pub mutable: bool,
}

#[derive(Clone, Debug)]
pub enum ImportKind {
    Func(u32),
    /// Parsed but not linkable (instantiation reports them).
    Table,
    Memory,
    Global,
}

#[derive(Clone, Debug)]
pub struct Import {
    pub module: String,
    pub name: String,
    pub kind: ImportKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportKind {
    Func(u32),
    Table(u32),
    Memory(u32),
    Global(u32),
}

/// Constant expression instructions (initializers and offsets).
#[derive(Clone, Copy, Debug)]
pub(crate) enum ConstOp {
    Value(u64),
    GlobalGet(u32),
    RefFunc(u32),
    /// Extended-const arithmetic: (opcode).
    Arith(u8),
}

pub(crate) type ConstExpr = Vec<ConstOp>;

pub(crate) enum SegmentMode {
    Active { index: u32, offset: ConstExpr },
    Passive,
    Declarative,
}

pub(crate) struct ElemSegment {
    pub mode: SegmentMode,
    pub items: Vec<ConstExpr>,
}

pub(crate) struct DataSegment {
    pub mode: SegmentMode,
    pub bytes: Vec<u8>,
}

/// One pre-decoded instruction. Branch targets are instruction indices.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Instr {
    Unreachable,
    Nop,
    /// `end`: index of the matching `End`. `arity`: values a branch to this
    /// label carries (the block's results); `params`: values it takes.
    Block { end: u32, arity: u16, params: u16 },
    /// A branch to a loop restarts it, carrying its params.
    Loop { params: u16 },
    If { else_: u32, end: u32, arity: u16, params: u16 },
    Else { end: u32 },
    End,
    Br(u32),
    BrIf(u32),
    BrTable { start: u32, len: u32 },
    Return,
    Call(u32),
    CallIndirect { ty: u32, table: u32 },
    Drop,
    Select,
    LocalGet(u32),
    LocalSet(u32),
    LocalTee(u32),
    GlobalGet(u32),
    GlobalSet(u32),
    TableGet(u32),
    TableSet(u32),
    Load { op: u8, offset: u32 },
    Store { op: u8, offset: u32 },
    MemorySize,
    MemoryGrow,
    Const(u64),
    /// Plain numeric opcode in 0x45..=0xC4.
    Num(u8),
    /// Saturating truncation, 0xFC 0..=7.
    TruncSat(u8),
    MemoryInit(u32),
    DataDrop(u32),
    MemoryCopy,
    MemoryFill,
    TableInit { elem: u32, table: u32 },
    ElemDrop(u32),
    TableCopy { dst: u32, src: u32 },
    TableGrow(u32),
    TableSize(u32),
    TableFill(u32),
    RefNull,
    RefIsNull,
    RefFunc(u32),
}

pub(crate) struct Func {
    pub ty: u32,
    /// Declared locals (after params).
    pub locals: Vec<ValType>,
    pub code: Vec<Instr>,
    pub br_tables: Vec<u32>,
}

/// A decoded, ready-to-instantiate module. Immutable and shareable between
/// instances (`Arc<Module>`).
pub struct Module {
    pub(crate) types: Vec<FuncType>,
    /// Type index → canonical type id (structurally equal types share one).
    pub(crate) canon: Vec<u32>,
    pub(crate) imports: Vec<Import>,
    /// Type index of every function, imports first.
    pub(crate) func_types: Vec<u32>,
    pub(crate) num_imported_funcs: u32,
    pub(crate) funcs: Vec<Func>,
    pub(crate) tables: Vec<(ValType, Limits)>,
    pub(crate) memory: Option<Limits>,
    pub(crate) num_imported_globals: u32,
    pub(crate) globals: Vec<(GlobalType, ConstExpr)>,
    pub(crate) exports: HashMap<String, ExportKind>,
    pub(crate) start: Option<u32>,
    pub(crate) elems: Vec<ElemSegment>,
    pub(crate) datas: Vec<DataSegment>,
}

/// Safety valves against hostile inputs (huge allocations).
const MAX_FUNCS: usize = 1 << 20;
const MAX_LOCALS: u64 = 50_000;

impl Module {
    /// Decodes and pre-compiles a module. Supports WebAssembly 2.0 minus
    /// SIMD (MVP, mutable globals, sign extension, saturating conversions,
    /// multi-value, bulk memory, reference types) plus extended constant
    /// expressions — what current Rust and C toolchains emit by default.
    pub fn parse(bytes: &[u8]) -> Result<Module, String> {
        let mut r = Reader::new(bytes);
        if r.bytes(4)? != b"\0asm" {
            return Err("not a WebAssembly module".into());
        }
        if r.bytes(4)? != [1, 0, 0, 0] {
            return Err("unsupported WebAssembly version".into());
        }
        let mut m = Module {
            types: Vec::new(),
            canon: Vec::new(),
            imports: Vec::new(),
            func_types: Vec::new(),
            num_imported_funcs: 0,
            funcs: Vec::new(),
            tables: Vec::new(),
            memory: None,
            num_imported_globals: 0,
            globals: Vec::new(),
            exports: HashMap::new(),
            start: None,
            elems: Vec::new(),
            datas: Vec::new(),
        };
        let mut declared: Vec<u32> = Vec::new();
        while !r.eof() {
            let id = r.u8()?;
            let size = r.u32()? as usize;
            let body = r.bytes(size)?;
            let mut s = Reader::new(body);
            match id {
                0 => {} // custom
                1 => {
                    for _ in 0..s.len()? {
                        if s.u8()? != 0x60 {
                            return Err("expected function type".into());
                        }
                        let params = (0..s.len()?).map(|_| s.valtype()).collect::<R<Vec<_>>>()?;
                        let results = (0..s.len()?).map(|_| s.valtype()).collect::<R<Vec<_>>>()?;
                        m.types.push(FuncType { params, results });
                    }
                }
                2 => {
                    for _ in 0..s.len()? {
                        let module = s.name()?;
                        let name = s.name()?;
                        let kind = match s.u8()? {
                            0 => {
                                let t = s.u32()?;
                                if t as usize >= m.types.len() {
                                    return Err(format!("import {module}.{name}: bad type index"));
                                }
                                m.func_types.push(t);
                                m.num_imported_funcs += 1;
                                ImportKind::Func(t)
                            }
                            1 => {
                                s.valtype()?;
                                limits(&mut s)?;
                                ImportKind::Table
                            }
                            2 => {
                                limits(&mut s)?;
                                ImportKind::Memory
                            }
                            3 => {
                                s.valtype()?;
                                s.u8()?;
                                m.num_imported_globals += 1;
                                ImportKind::Global
                            }
                            k => return Err(format!("unknown import kind {k}")),
                        };
                        m.imports.push(Import { module, name, kind });
                    }
                }
                3 => {
                    for _ in 0..s.len()? {
                        let t = s.u32()?;
                        if t as usize >= m.types.len() {
                            return Err("function has a bad type index".into());
                        }
                        declared.push(t);
                    }
                    if declared.len() > MAX_FUNCS {
                        return Err("too many functions".into());
                    }
                }
                4 => {
                    for _ in 0..s.len()? {
                        let t = s.valtype()?;
                        m.tables.push((t, limits(&mut s)?));
                    }
                }
                5 => {
                    let n = s.len()?;
                    if n > 1 || m.memory.is_some() {
                        return Err("multiple memories are not supported".into());
                    }
                    if n == 1 {
                        m.memory = Some(limits(&mut s)?);
                    }
                }
                6 => {
                    for _ in 0..s.len()? {
                        let gt = GlobalType { ty: s.valtype()?, mutable: s.u8()? == 1 };
                        m.globals.push((gt, const_expr(&mut s)?));
                    }
                }
                7 => {
                    for _ in 0..s.len()? {
                        let name = s.name()?;
                        let kind = s.u8()?;
                        let idx = s.u32()?;
                        let e = match kind {
                            0 => ExportKind::Func(idx),
                            1 => ExportKind::Table(idx),
                            2 => ExportKind::Memory(idx),
                            3 => ExportKind::Global(idx),
                            k => return Err(format!("unknown export kind {k}")),
                        };
                        m.exports.insert(name, e);
                    }
                }
                8 => m.start = Some(s.u32()?),
                9 => {
                    for _ in 0..s.len()? {
                        m.elems.push(elem_segment(&mut s)?);
                    }
                }
                10 => {
                    m.func_types.extend_from_slice(&declared);
                    let n = s.len()?;
                    if n != declared.len() {
                        return Err("function and code section sizes differ".into());
                    }
                    for &ty in declared.iter() {
                        let size = s.u32()? as usize;
                        let body = s.bytes(size)?;
                        m.funcs.push(compile(&m, ty, body)?);
                    }
                }
                11 => {
                    for _ in 0..s.len()? {
                        let mode = match s.u32()? {
                            0 => SegmentMode::Active { index: 0, offset: const_expr(&mut s)? },
                            1 => SegmentMode::Passive,
                            2 => {
                                let index = s.u32()?;
                                SegmentMode::Active { index, offset: const_expr(&mut s)? }
                            }
                            k => return Err(format!("unknown data segment kind {k}")),
                        };
                        let n = s.len()?;
                        m.datas.push(DataSegment { mode, bytes: s.bytes(n)?.to_vec() });
                    }
                }
                12 => {
                    s.u32()?; // data count
                }
                _ => return Err(format!("unknown section {id}")),
            }
        }
        if m.funcs.len() != declared.len() {
            return Err("missing code section".into());
        }
        // Canonical type ids, so call_indirect compares structurally.
        let mut seen: HashMap<&FuncType, u32> = HashMap::new();
        m.canon = m.types.iter().enumerate().map(|(i, t)| *seen.entry(t).or_insert(i as u32)).collect();
        let nfuncs = m.func_types.len() as u32;
        if m.start.is_some_and(|s| s >= nfuncs) {
            return Err("bad start function".into());
        }
        for e in m.exports.values() {
            if let ExportKind::Func(f) = e
                && *f >= nfuncs
            {
                return Err("export of a missing function".into());
            }
        }
        Ok(m)
    }

    /// Exported function names.
    pub fn exported_funcs(&self) -> impl Iterator<Item = &str> {
        self.exports.iter().filter(|(_, e)| matches!(e, ExportKind::Func(_))).map(|(n, _)| n.as_str())
    }

    /// `(module, name, type)` of every imported function.
    pub fn imported_funcs(&self) -> impl Iterator<Item = (&str, &str, &FuncType)> {
        self.imports.iter().filter_map(|i| match i.kind {
            ImportKind::Func(t) => Some((i.module.as_str(), i.name.as_str(), &self.types[t as usize])),
            _ => None,
        })
    }

    pub(crate) fn func_type(&self, func: u32) -> &FuncType {
        &self.types[self.func_types[func as usize] as usize]
    }
}

fn limits(s: &mut Reader) -> R<Limits> {
    match s.u8()? {
        0 => Ok(Limits { min: s.u32()?, max: None }),
        1 => Ok(Limits { min: s.u32()?, max: Some(s.u32()?) }),
        f => Err(format!("unsupported limits flags {f} (shared or 64-bit memory)")),
    }
}

fn const_expr(s: &mut Reader) -> R<ConstExpr> {
    let mut out = Vec::new();
    loop {
        let op = s.u8()?;
        out.push(match op {
            0x0B => return Ok(out),
            0x41 => ConstOp::Value(s.sleb(32)? as i32 as u32 as u64),
            0x42 => ConstOp::Value(s.sleb(64)? as u64),
            0x43 => ConstOp::Value(u32::from_le_bytes(s.bytes(4)?.try_into().unwrap()) as u64),
            0x44 => ConstOp::Value(u64::from_le_bytes(s.bytes(8)?.try_into().unwrap())),
            0x23 => ConstOp::GlobalGet(s.u32()?),
            0xD0 => {
                s.u8()?;
                ConstOp::Value(super::NULL_REF)
            }
            0xD2 => ConstOp::RefFunc(s.u32()?),
            0x6A | 0x6B | 0x6C | 0x7C | 0x7D | 0x7E => ConstOp::Arith(op),
            _ => return Err(format!("unsupported constant expression opcode 0x{op:02x}")),
        });
    }
}

fn elem_segment(s: &mut Reader) -> R<ElemSegment> {
    let flags = s.u32()?;
    if flags > 7 {
        return Err(format!("unknown element segment kind {flags}"));
    }
    let mode = if flags & 1 == 0 {
        let index = if flags & 2 != 0 { s.u32()? } else { 0 };
        SegmentMode::Active { index, offset: const_expr(s)? }
    } else if flags & 2 == 0 {
        SegmentMode::Passive
    } else {
        SegmentMode::Declarative
    };
    // Flags 1..3 carry an element kind byte, 5..7 a reference type.
    if flags & 3 != 0 {
        s.u8()?;
    }
    let n = s.len()?;
    let items = if flags & 4 == 0 {
        (0..n).map(|_| Ok(vec![ConstOp::RefFunc(s.u32()?)])).collect::<R<Vec<_>>>()?
    } else {
        (0..n).map(|_| const_expr(s)).collect::<R<Vec<_>>>()?
    };
    Ok(ElemSegment { mode, items })
}

enum Ctrl {
    Block(usize),
    Loop,
    If(usize),
    Else(usize, usize),
}

fn compile(m: &Module, ty: u32, body: &[u8]) -> R<Func> {
    let mut s = Reader::new(body);
    let mut locals = Vec::new();
    let mut total = 0u64;
    for _ in 0..s.len()? {
        let n = s.u32()? as u64;
        let t = s.valtype()?;
        total += n;
        if total > MAX_LOCALS {
            return Err("too many locals".into());
        }
        locals.extend(std::iter::repeat_n(t, n as usize));
    }

    let mut code: Vec<Instr> = Vec::with_capacity(body.len() / 2);
    let mut br_tables = Vec::new();
    let mut ctrl: Vec<Ctrl> = Vec::new();
    let nfuncs = m.func_types.len() as u32;

    let block_type = |s: &mut Reader| -> R<(u16, u16)> {
        let b = *s.data.get(s.pos).ok_or("unexpected end of data")?;
        if b == 0x40 {
            s.pos += 1;
            return Ok((0, 0));
        }
        if valtype(b).is_ok() {
            s.pos += 1;
            return Ok((0, 1));
        }
        let idx = s.sleb(33)?;
        let t = m.types.get(usize::try_from(idx).map_err(|_| "bad block type")?).ok_or("bad block type index")?;
        Ok((t.params.len() as u16, t.results.len() as u16))
    };
    let memarg = |s: &mut Reader| -> R<u32> {
        let align = s.u32()?;
        if align & 0x40 != 0 {
            return Err("multiple memories are not supported".into());
        }
        s.u32()
    };

    loop {
        let op = s.u8()?;
        let at = code.len();
        let ins = match op {
            0x00 => Instr::Unreachable,
            0x01 => Instr::Nop,
            0x02 => {
                let (params, arity) = block_type(&mut s)?;
                ctrl.push(Ctrl::Block(at));
                Instr::Block { end: 0, arity, params }
            }
            0x03 => {
                let (params, _) = block_type(&mut s)?;
                ctrl.push(Ctrl::Loop);
                Instr::Loop { params }
            }
            0x04 => {
                let (params, arity) = block_type(&mut s)?;
                ctrl.push(Ctrl::If(at));
                Instr::If { else_: 0, end: 0, arity, params }
            }
            0x05 => match ctrl.pop() {
                Some(Ctrl::If(i)) => {
                    if let Instr::If { else_, .. } = &mut code[i] {
                        *else_ = at as u32;
                    }
                    ctrl.push(Ctrl::Else(i, at));
                    Instr::Else { end: 0 }
                }
                _ => return Err("`else` without `if`".into()),
            },
            0x0B => match ctrl.pop() {
                None => {
                    code.push(Instr::Return);
                    break;
                }
                Some(c) => {
                    let end = at as u32;
                    match c {
                        Ctrl::Block(i) => {
                            if let Instr::Block { end: e, .. } = &mut code[i] {
                                *e = end;
                            }
                        }
                        Ctrl::Loop => {}
                        Ctrl::If(i) => {
                            if let Instr::If { else_, end: e, .. } = &mut code[i] {
                                *else_ = end;
                                *e = end;
                            }
                        }
                        Ctrl::Else(i, el) => {
                            if let Instr::If { end: e, .. } = &mut code[i] {
                                *e = end;
                            }
                            if let Instr::Else { end: e } = &mut code[el] {
                                *e = end;
                            }
                        }
                    }
                    Instr::End
                }
            },
            0x0C => Instr::Br(s.u32()?),
            0x0D => Instr::BrIf(s.u32()?),
            0x0E => {
                let n = s.len()?;
                let start = br_tables.len() as u32;
                for _ in 0..=n {
                    br_tables.push(s.u32()?);
                }
                Instr::BrTable { start, len: n as u32 + 1 }
            }
            0x0F => Instr::Return,
            0x10 => {
                let f = s.u32()?;
                if f >= nfuncs {
                    return Err("call to a missing function".into());
                }
                Instr::Call(f)
            }
            0x11 => {
                let ty = s.u32()?;
                let table = s.u32()?;
                if ty as usize >= m.types.len() {
                    return Err("call_indirect with a bad type index".into());
                }
                Instr::CallIndirect { ty, table }
            }
            0x1A => Instr::Drop,
            0x1B => Instr::Select,
            0x1C => {
                for _ in 0..s.len()? {
                    s.valtype()?;
                }
                Instr::Select
            }
            0x20 => Instr::LocalGet(s.u32()?),
            0x21 => Instr::LocalSet(s.u32()?),
            0x22 => Instr::LocalTee(s.u32()?),
            0x23 => Instr::GlobalGet(s.u32()?),
            0x24 => Instr::GlobalSet(s.u32()?),
            0x25 => Instr::TableGet(s.u32()?),
            0x26 => Instr::TableSet(s.u32()?),
            0x28..=0x35 => Instr::Load { op, offset: memarg(&mut s)? },
            0x36..=0x3E => Instr::Store { op, offset: memarg(&mut s)? },
            0x3F => {
                s.u32()?;
                Instr::MemorySize
            }
            0x40 => {
                s.u32()?;
                Instr::MemoryGrow
            }
            0x41 => Instr::Const(s.sleb(32)? as i32 as u32 as u64),
            0x42 => Instr::Const(s.sleb(64)? as u64),
            0x43 => Instr::Const(u32::from_le_bytes(s.bytes(4)?.try_into().unwrap()) as u64),
            0x44 => Instr::Const(u64::from_le_bytes(s.bytes(8)?.try_into().unwrap())),
            0x45..=0xC4 => Instr::Num(op),
            0xD0 => {
                s.u8()?;
                Instr::RefNull
            }
            0xD1 => Instr::RefIsNull,
            0xD2 => Instr::RefFunc(s.u32()?),
            0xFC => match s.u32()? {
                sub @ 0..=7 => Instr::TruncSat(sub as u8),
                8 => {
                    let d = s.u32()?;
                    s.u32()?;
                    Instr::MemoryInit(d)
                }
                9 => Instr::DataDrop(s.u32()?),
                10 => {
                    s.u32()?;
                    s.u32()?;
                    Instr::MemoryCopy
                }
                11 => {
                    s.u32()?;
                    Instr::MemoryFill
                }
                12 => {
                    let elem = s.u32()?;
                    Instr::TableInit { elem, table: s.u32()? }
                }
                13 => Instr::ElemDrop(s.u32()?),
                14 => {
                    let dst = s.u32()?;
                    Instr::TableCopy { dst, src: s.u32()? }
                }
                15 => Instr::TableGrow(s.u32()?),
                16 => Instr::TableSize(s.u32()?),
                17 => Instr::TableFill(s.u32()?),
                sub => return Err(format!("unsupported instruction 0xFC {sub}")),
            },
            0xFD => return Err("SIMD instructions are not supported".into()),
            _ => return Err(format!("unsupported instruction 0x{op:02x}")),
        };
        code.push(ins);
    }
    if !s.eof() {
        return Err("trailing bytes after function body".into());
    }
    Ok(Func { ty, locals, code, br_tables })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128() {
        assert_eq!(Reader::new(&[0xE5, 0x8E, 0x26]).u32().unwrap(), 624485);
        assert_eq!(Reader::new(&[0x7F]).sleb(32).unwrap(), -1);
        assert_eq!(Reader::new(&[0xC0, 0xBB, 0x78]).sleb(32).unwrap(), -123456);
        assert_eq!(Reader::new(&[0x80, 0x80, 0x80, 0x80, 0x78]).sleb(32).unwrap(), i32::MIN as i64);
        assert!(Reader::new(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x01]).u32().is_err());
    }
}
