//! Instances and the interpreter loop.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use super::decode::{ConstOp, ExportKind, ImportKind, Instr, Module, SegmentMode};
use super::{FuncType, HostFunc, Limits, Linker, NULL_REF, Trap, Val, ValType};

const PAGE: usize = 65536;
/// The WebAssembly 32-bit address space: 4 GiB.
const MAX_PAGES: u32 = 65536;

/// What a host function sees of the calling instance: its host data and its
/// linear memory.
pub struct Caller<'a, T> {
    data: &'a mut T,
    memory: &'a mut [u8],
}

impl<T> Caller<'_, T> {
    pub fn data(&mut self) -> &mut T {
        self.data
    }

    pub fn data_ref(&self) -> &T {
        self.data
    }

    pub fn memory(&self) -> &[u8] {
        self.memory
    }

    pub fn memory_mut(&mut self) -> &mut [u8] {
        self.memory
    }

    /// Host data and memory at once (to read guest memory into host state).
    pub fn parts(&mut self) -> (&mut T, &mut [u8]) {
        (self.data, self.memory)
    }

    /// Borrows `len` bytes at `ptr`, trapping if out of bounds.
    pub fn read(&self, ptr: u32, len: u32) -> Result<&[u8], Trap> {
        let start = ptr as usize;
        let end = start.checked_add(len as usize).ok_or(Trap::MemoryOutOfBounds)?;
        self.memory.get(start..end).ok_or(Trap::MemoryOutOfBounds)
    }

    /// Reads a UTF-8 string (pointer + length, the usual guest convention).
    pub fn read_str(&self, ptr: u32, len: u32) -> Result<&str, Trap> {
        std::str::from_utf8(self.read(ptr, len)?).map_err(|_| Trap::Host("string is not UTF-8".into()))
    }

    pub fn read_string(&self, ptr: u32, len: u32) -> Result<String, Trap> {
        self.read_str(ptr, len).map(str::to_owned)
    }

    pub fn write(&mut self, ptr: u32, bytes: &[u8]) -> Result<(), Trap> {
        let start = ptr as usize;
        let end = start.checked_add(bytes.len()).ok_or(Trap::MemoryOutOfBounds)?;
        self.memory.get_mut(start..end).ok_or(Trap::MemoryOutOfBounds)?.copy_from_slice(bytes);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Frame {
    func: u32,
    pc: usize,
    /// Stack index of the first parameter.
    base: usize,
    label_base: usize,
    results: usize,
}

#[derive(Clone, Copy)]
struct Label {
    height: usize,
    arity: usize,
    target: usize,
}

/// An instantiated module: memory, globals, tables and host data `T`.
pub struct Instance<T> {
    module: Arc<Module>,
    data: T,
    memory: Vec<u8>,
    mem_max: u32,
    globals: Vec<u64>,
    tables: Vec<Vec<u64>>,
    table_max: Vec<u32>,
    hosts: Vec<HostFunc<T>>,
    elems: Vec<Vec<u64>>,
    data_dropped: Vec<bool>,
    limits: Limits,
    fuel: u64,
}

impl<T> Instance<T> {
    /// Links imports, initializes memory/tables/globals and runs the start
    /// function (with unlimited fuel).
    pub fn new(module: Arc<Module>, linker: &Linker<T>, data: T, limits: Limits) -> Result<Self, String> {
        let mut hosts = Vec::new();
        for imp in &module.imports {
            match &imp.kind {
                ImportKind::Func(t) => {
                    let want = &module.types[*t as usize];
                    let f = linker
                        .get(&imp.module, &imp.name)
                        .ok_or_else(|| format!("unknown import `{}.{}` ({want})", imp.module, imp.name))?;
                    if &f.ty != want {
                        return Err(format!("import `{}.{}`: module expects {want}, host provides {}", imp.module, imp.name, f.ty));
                    }
                    hosts.push(f.clone());
                }
                _ => return Err(format!("import `{}.{}`: only function imports are supported", imp.module, imp.name)),
            }
        }

        let (memory, mem_max) = match module.memory {
            Some(l) => {
                if l.min > limits.max_memory_pages {
                    return Err(format!("module needs {} memory pages, the limit is {}", l.min, limits.max_memory_pages));
                }
                let max = l.max.unwrap_or(MAX_PAGES).min(limits.max_memory_pages).min(MAX_PAGES);
                (vec![0u8; l.min as usize * PAGE], max)
            }
            None => (Vec::new(), 0),
        };

        let mut this = Self {
            module: module.clone(),
            data,
            memory,
            mem_max,
            globals: Vec::new(),
            tables: Vec::new(),
            table_max: Vec::new(),
            hosts,
            elems: Vec::new(),
            data_dropped: vec![false; module.datas.len()],
            limits,
            fuel: u64::MAX,
        };

        for (_, init) in &module.globals {
            let v = this.eval_const(init)?;
            this.globals.push(v);
        }
        for (_, l) in &module.tables {
            if l.min > limits.max_table_elements {
                return Err(format!("table of {} elements exceeds the limit", l.min));
            }
            this.tables.push(vec![NULL_REF; l.min as usize]);
            this.table_max.push(l.max.unwrap_or(u32::MAX).min(limits.max_table_elements));
        }
        for seg in &module.elems {
            let items = seg.items.iter().map(|e| this.eval_const(e)).collect::<Result<Vec<_>, _>>()?;
            match &seg.mode {
                SegmentMode::Active { index, offset } => {
                    let off = this.eval_const(offset)? as u32 as usize;
                    let table = this.tables.get_mut(*index as usize).ok_or("element segment for a missing table")?;
                    let dst = table.get_mut(off..off + items.len()).ok_or("element segment out of table bounds")?;
                    dst.copy_from_slice(&items);
                    this.elems.push(Vec::new());
                }
                SegmentMode::Passive => this.elems.push(items),
                SegmentMode::Declarative => this.elems.push(Vec::new()),
            }
        }
        for (i, seg) in module.datas.iter().enumerate() {
            if let SegmentMode::Active { offset, .. } = &seg.mode {
                let off = this.eval_const(offset)? as u32 as usize;
                let dst = this.memory.get_mut(off..off + seg.bytes.len()).ok_or("data segment out of memory bounds")?;
                dst.copy_from_slice(&seg.bytes);
                this.data_dropped[i] = true;
            }
        }
        if let Some(start) = module.start {
            this.call_func(start, &[]).map_err(|t| format!("start function trapped: {t}"))?;
        }
        Ok(this)
    }

    fn eval_const(&self, expr: &[ConstOp]) -> Result<u64, String> {
        let mut st: Vec<u64> = Vec::new();
        for op in expr {
            let v = match *op {
                ConstOp::Value(v) => v,
                ConstOp::GlobalGet(g) => *self.globals.get(g as usize).ok_or("constant reads an unknown global")?,
                ConstOp::RefFunc(f) => {
                    if f as usize >= self.module.func_types.len() {
                        return Err("constant refers to a missing function".into());
                    }
                    f as u64
                }
                ConstOp::Arith(o) => {
                    let b = st.pop().ok_or("bad constant expression")?;
                    let a = st.pop().ok_or("bad constant expression")?;
                    match o {
                        0x6A => (a as u32).wrapping_add(b as u32) as u64,
                        0x6B => (a as u32).wrapping_sub(b as u32) as u64,
                        0x6C => (a as u32).wrapping_mul(b as u32) as u64,
                        0x7C => a.wrapping_add(b),
                        0x7D => a.wrapping_sub(b),
                        _ => a.wrapping_mul(b),
                    }
                }
            };
            st.push(v);
        }
        match st.as_slice() {
            [v] => Ok(*v),
            _ => Err("bad constant expression".into()),
        }
    }

    pub fn module(&self) -> &Arc<Module> {
        &self.module
    }

    pub fn data(&self) -> &T {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut T {
        &mut self.data
    }

    pub fn memory(&self) -> &[u8] {
        &self.memory
    }

    pub fn memory_mut(&mut self) -> &mut [u8] {
        &mut self.memory
    }

    /// Instruction budget for subsequent calls (shared by all of them until
    /// set again). `u64::MAX` is effectively unlimited.
    pub fn set_fuel(&mut self, fuel: u64) {
        self.fuel = fuel;
    }

    pub fn fuel(&self) -> u64 {
        self.fuel
    }

    /// Index of an exported function.
    pub fn func(&self, name: &str) -> Option<u32> {
        match self.module.exports.get(name) {
            Some(ExportKind::Func(f)) => Some(*f),
            _ => None,
        }
    }

    pub fn func_type(&self, func: u32) -> &FuncType {
        self.module.func_type(func)
    }

    /// Calls an exported function by name.
    pub fn call(&mut self, name: &str, args: &[Val]) -> Result<Vec<Val>, Trap> {
        let f = self.func(name).ok_or_else(|| Trap::BadCall(format!("no exported function `{name}`")))?;
        self.call_func(f, args)
    }

    /// Calls a function by index, checking argument types.
    pub fn call_func(&mut self, func: u32, args: &[Val]) -> Result<Vec<Val>, Trap> {
        let ty = self.module.func_type(func).clone();
        if args.len() != ty.params.len() || args.iter().zip(&ty.params).any(|(a, t)| a.ty() != *t) {
            let got: Vec<ValType> = args.iter().map(Val::ty).collect();
            return Err(Trap::BadCall(format!("function expects {:?}, got {got:?}", ty.params)));
        }
        let raw: Vec<u64> = args.iter().map(|a| a.to_raw()).collect();
        // The interpreter never panics on purpose; this is a last line of
        // defence so a bug can only fail the call, not the game.
        let out = match catch_unwind(AssertUnwindSafe(|| self.invoke(func, &raw))) {
            Ok(r) => r?,
            Err(_) => return Err(Trap::InvalidCode("interpreter panic")),
        };
        Ok(ty.results.iter().zip(out).map(|(t, r)| Val::from_raw(*t, r)).collect())
    }

    fn call_host(&mut self, f: u32, stack: &mut Vec<u64>) -> Result<(), Trap> {
        let h = &self.hosts[f as usize];
        let np = h.ty.params.len();
        let nr = h.ty.results.len();
        let start = stack.len().checked_sub(np).ok_or(Trap::InvalidCode("missing call arguments"))?;
        let n = np.max(nr);
        stack.resize(start + n, 0);
        let mut caller = Caller { data: &mut self.data, memory: &mut self.memory };
        (h.f)(&mut caller, &mut stack[start..start + n])?;
        stack.truncate(start + nr);
        Ok(())
    }

    fn enter(&self, func: u32, stack: &mut Vec<u64>, label_base: usize) -> Result<Frame, Trap> {
        let m = &self.module;
        let f = &m.funcs[(func - m.num_imported_funcs) as usize];
        let ty = &m.types[f.ty as usize];
        let base = stack.len().checked_sub(ty.params.len()).ok_or(Trap::InvalidCode("missing call arguments"))?;
        if stack.len() + f.locals.len() > self.limits.max_stack {
            return Err(Trap::ValueStackExhausted);
        }
        stack.extend(f.locals.iter().map(|t| if matches!(t, ValType::FuncRef | ValType::ExternRef) { NULL_REF } else { 0 }));
        Ok(Frame { func, pc: 0, base, label_base, results: ty.results.len() })
    }

    fn invoke(&mut self, func: u32, args: &[u64]) -> Result<Vec<u64>, Trap> {
        let module = self.module.clone();
        let nimp = module.num_imported_funcs;
        let mut stack: Vec<u64> = Vec::with_capacity(1024);
        stack.extend_from_slice(args);
        if func < nimp {
            self.call_host(func, &mut stack)?;
            return Ok(stack);
        }

        let mut frames: Vec<Frame> = Vec::new();
        let mut labels: Vec<Label> = Vec::with_capacity(64);
        let mut fr = self.enter(func, &mut stack, 0)?;
        let mut body = &module.funcs[(func - nimp) as usize];
        let mut pc = 0usize;

        const UNDERFLOW: Trap = Trap::InvalidCode("value stack underflow");
        macro_rules! pop {
            () => {
                match stack.pop() {
                    Some(v) => v,
                    None => return Err(UNDERFLOW),
                }
            };
        }
        macro_rules! do_return {
            () => {{
                let n = fr.results;
                let src = stack.len().checked_sub(n).filter(|&s| s >= fr.base).ok_or(UNDERFLOW)?;
                stack.copy_within(src.., fr.base);
                stack.truncate(fr.base + n);
                labels.truncate(fr.label_base);
                match frames.pop() {
                    None => return Ok(stack),
                    Some(f) => {
                        fr = f;
                        body = &module.funcs[(fr.func - nimp) as usize];
                        pc = fr.pc;
                    }
                }
            }};
        }
        macro_rules! branch {
            ($depth:expr) => {{
                let d = $depth as usize;
                if d >= labels.len() - fr.label_base {
                    do_return!();
                } else {
                    let li = labels.len() - 1 - d;
                    let l = labels[li];
                    let src = stack.len().checked_sub(l.arity).filter(|&s| s >= l.height).ok_or(UNDERFLOW)?;
                    stack.copy_within(src.., l.height);
                    stack.truncate(l.height + l.arity);
                    labels.truncate(li + 1);
                    pc = l.target;
                }
            }};
        }
        macro_rules! label {
            ($params:expr, $arity:expr, $target:expr) => {{
                let height = stack.len().checked_sub($params as usize).ok_or(UNDERFLOW)?;
                labels.push(Label { height, arity: $arity as usize, target: $target as usize });
            }};
        }
        macro_rules! call {
            ($f:expr) => {{
                let f: u32 = $f;
                if f < nimp {
                    self.call_host(f, &mut stack)?;
                } else {
                    if frames.len() >= self.limits.max_call_depth {
                        return Err(Trap::CallStackExhausted);
                    }
                    fr.pc = pc;
                    frames.push(fr);
                    fr = self.enter(f, &mut stack, labels.len())?;
                    body = &module.funcs[(f - nimp) as usize];
                    pc = 0;
                }
            }};
        }

        loop {
            if self.fuel == 0 {
                return Err(Trap::OutOfFuel);
            }
            self.fuel -= 1;
            let Some(&ins) = body.code.get(pc) else { return Err(Trap::InvalidCode("fell off the end of a function")) };
            pc += 1;
            match ins {
                Instr::Unreachable => return Err(Trap::Unreachable),
                Instr::Nop => {}
                Instr::Block { end, arity, params } => label!(params, arity, end),
                Instr::Loop { params } => label!(params, params, pc),
                Instr::If { else_, end, arity, params } => {
                    let c = pop!() as u32;
                    label!(params, arity, end);
                    if c == 0 {
                        pc = if else_ != end { else_ as usize + 1 } else { end as usize };
                    }
                }
                Instr::Else { end } => pc = end as usize,
                Instr::End => {
                    labels.pop();
                }
                Instr::Br(d) => branch!(d),
                Instr::BrIf(d) => {
                    if pop!() as u32 != 0 {
                        branch!(d);
                    }
                }
                Instr::BrTable { start, len } => {
                    let i = (pop!() as u32).min(len - 1);
                    let d = *body.br_tables.get((start + i) as usize).ok_or(Trap::InvalidCode("bad br_table"))?;
                    branch!(d);
                }
                Instr::Return => do_return!(),
                Instr::Call(f) => call!(f),
                Instr::CallIndirect { ty, table } => {
                    let i = pop!() as u32 as usize;
                    let t = self.tables.get(table as usize).ok_or(Trap::InvalidCode("missing table"))?;
                    let r = *t.get(i).ok_or(Trap::TableOutOfBounds)?;
                    if r == NULL_REF {
                        return Err(Trap::UninitializedElement);
                    }
                    let f = r as u32;
                    let actual = *module.func_types.get(f as usize).ok_or(Trap::InvalidCode("bad function reference"))?;
                    if module.canon[actual as usize] != module.canon[ty as usize] {
                        return Err(Trap::IndirectCallTypeMismatch);
                    }
                    call!(f);
                }
                Instr::Drop => {
                    pop!();
                }
                Instr::Select => {
                    let c = pop!() as u32;
                    let b = pop!();
                    let a = stack.last_mut().ok_or(UNDERFLOW)?;
                    if c == 0 {
                        *a = b;
                    }
                }
                Instr::LocalGet(i) => {
                    let v = *stack.get(fr.base + i as usize).ok_or(Trap::InvalidCode("bad local"))?;
                    stack.push(v);
                }
                Instr::LocalSet(i) => {
                    let v = pop!();
                    *stack.get_mut(fr.base + i as usize).ok_or(Trap::InvalidCode("bad local"))? = v;
                }
                Instr::LocalTee(i) => {
                    let v = *stack.last().ok_or(UNDERFLOW)?;
                    *stack.get_mut(fr.base + i as usize).ok_or(Trap::InvalidCode("bad local"))? = v;
                }
                Instr::GlobalGet(i) => stack.push(*self.globals.get(i as usize).ok_or(Trap::InvalidCode("bad global"))?),
                Instr::GlobalSet(i) => {
                    let v = pop!();
                    *self.globals.get_mut(i as usize).ok_or(Trap::InvalidCode("bad global"))? = v;
                }
                Instr::TableGet(t) => {
                    let i = pop!() as u32 as usize;
                    let table = self.tables.get(t as usize).ok_or(Trap::InvalidCode("missing table"))?;
                    stack.push(*table.get(i).ok_or(Trap::TableOutOfBounds)?);
                }
                Instr::TableSet(t) => {
                    let v = pop!();
                    let i = pop!() as u32 as usize;
                    let table = self.tables.get_mut(t as usize).ok_or(Trap::InvalidCode("missing table"))?;
                    *table.get_mut(i).ok_or(Trap::TableOutOfBounds)? = v;
                }
                Instr::Load { op, offset } => {
                    let addr = pop!() as u32 as usize + offset as usize;
                    stack.push(load(&self.memory, addr, op)?);
                }
                Instr::Store { op, offset } => {
                    let v = pop!();
                    let addr = pop!() as u32 as usize + offset as usize;
                    let size = match op {
                        0x3A | 0x3C => 1,
                        0x3B | 0x3D => 2,
                        0x36 | 0x38 | 0x3E => 4,
                        _ => 8,
                    };
                    let dst = self.memory.get_mut(addr..addr + size).ok_or(Trap::MemoryOutOfBounds)?;
                    dst.copy_from_slice(&v.to_le_bytes()[..size]);
                }
                Instr::MemorySize => stack.push((self.memory.len() / PAGE) as u64),
                Instr::MemoryGrow => {
                    let n = pop!() as u32 as u64;
                    let old = (self.memory.len() / PAGE) as u64;
                    if old + n > self.mem_max as u64 {
                        stack.push(u32::MAX as u64);
                    } else {
                        self.memory.resize((old + n) as usize * PAGE, 0);
                        stack.push(old);
                    }
                }
                Instr::Const(v) => stack.push(v),
                Instr::Num(op) => num(op, &mut stack)?,
                Instr::TruncSat(sub) => {
                    let t = stack.last_mut().ok_or(UNDERFLOW)?;
                    let f32v = f32::from_bits(*t as u32);
                    let f64v = f64::from_bits(*t);
                    *t = match sub {
                        0 => f32v as i32 as u32 as u64,
                        1 => f32v as u32 as u64,
                        2 => f64v as i32 as u32 as u64,
                        3 => f64v as u32 as u64,
                        4 => f32v as i64 as u64,
                        5 => f32v as u64,
                        6 => f64v as i64 as u64,
                        _ => f64v as u64,
                    };
                }
                Instr::MemoryInit(d) => {
                    let n = pop!() as u32 as usize;
                    let s = pop!() as u32 as usize;
                    let dst = pop!() as u32 as usize;
                    let seg = module.datas.get(d as usize).ok_or(Trap::InvalidCode("bad data segment"))?;
                    let bytes: &[u8] = if self.data_dropped[d as usize] { &[] } else { &seg.bytes };
                    let src = bytes.get(s..s + n).ok_or(Trap::MemoryOutOfBounds)?;
                    self.memory.get_mut(dst..dst + n).ok_or(Trap::MemoryOutOfBounds)?.copy_from_slice(src);
                }
                Instr::DataDrop(d) => {
                    *self.data_dropped.get_mut(d as usize).ok_or(Trap::InvalidCode("bad data segment"))? = true;
                }
                Instr::MemoryCopy => {
                    let n = pop!() as u32 as usize;
                    let s = pop!() as u32 as usize;
                    let d = pop!() as u32 as usize;
                    if s + n > self.memory.len() || d + n > self.memory.len() {
                        return Err(Trap::MemoryOutOfBounds);
                    }
                    self.memory.copy_within(s..s + n, d);
                }
                Instr::MemoryFill => {
                    let n = pop!() as u32 as usize;
                    let v = pop!() as u8;
                    let d = pop!() as u32 as usize;
                    self.memory.get_mut(d..d + n).ok_or(Trap::MemoryOutOfBounds)?.fill(v);
                }
                Instr::TableInit { elem, table } => {
                    let n = pop!() as u32 as usize;
                    let s = pop!() as u32 as usize;
                    let d = pop!() as u32 as usize;
                    let seg = self.elems.get(elem as usize).ok_or(Trap::InvalidCode("bad element segment"))?;
                    let src = seg.get(s..s + n).ok_or(Trap::TableOutOfBounds)?;
                    let t = self.tables.get_mut(table as usize).ok_or(Trap::InvalidCode("missing table"))?;
                    t.get_mut(d..d + n).ok_or(Trap::TableOutOfBounds)?.copy_from_slice(src);
                }
                Instr::ElemDrop(e) => {
                    *self.elems.get_mut(e as usize).ok_or(Trap::InvalidCode("bad element segment"))? = Vec::new();
                }
                Instr::TableCopy { dst, src } => {
                    let n = pop!() as u32 as usize;
                    let s = pop!() as u32 as usize;
                    let d = pop!() as u32 as usize;
                    let from: Vec<u64> = self
                        .tables
                        .get(src as usize)
                        .ok_or(Trap::InvalidCode("missing table"))?
                        .get(s..s + n)
                        .ok_or(Trap::TableOutOfBounds)?
                        .to_vec();
                    let t = self.tables.get_mut(dst as usize).ok_or(Trap::InvalidCode("missing table"))?;
                    t.get_mut(d..d + n).ok_or(Trap::TableOutOfBounds)?.copy_from_slice(&from);
                }
                Instr::TableGrow(t) => {
                    let n = pop!() as u32 as u64;
                    let init = pop!();
                    let max = *self.table_max.get(t as usize).ok_or(Trap::InvalidCode("missing table"))? as u64;
                    let table = &mut self.tables[t as usize];
                    let old = table.len() as u64;
                    if old + n > max {
                        stack.push(u32::MAX as u64);
                    } else {
                        table.resize((old + n) as usize, init);
                        stack.push(old);
                    }
                }
                Instr::TableSize(t) => {
                    stack.push(self.tables.get(t as usize).ok_or(Trap::InvalidCode("missing table"))?.len() as u64)
                }
                Instr::TableFill(t) => {
                    let n = pop!() as u32 as usize;
                    let v = pop!();
                    let d = pop!() as u32 as usize;
                    let table = self.tables.get_mut(t as usize).ok_or(Trap::InvalidCode("missing table"))?;
                    table.get_mut(d..d + n).ok_or(Trap::TableOutOfBounds)?.fill(v);
                }
                Instr::RefNull => stack.push(NULL_REF),
                Instr::RefIsNull => {
                    let t = stack.last_mut().ok_or(UNDERFLOW)?;
                    *t = (*t == NULL_REF) as u64;
                }
                Instr::RefFunc(f) => stack.push(f as u64),
            }
        }
    }
}

fn load(mem: &[u8], addr: usize, op: u8) -> Result<u64, Trap> {
    let size = match op {
        0x2C | 0x2D | 0x30 | 0x31 => 1,
        0x2E | 0x2F | 0x32 | 0x33 => 2,
        0x28 | 0x2A | 0x34 | 0x35 => 4,
        _ => 8,
    };
    let b = mem.get(addr..addr + size).ok_or(Trap::MemoryOutOfBounds)?;
    let mut raw = [0u8; 8];
    raw[..size].copy_from_slice(b);
    let v = u64::from_le_bytes(raw);
    Ok(match op {
        0x2C => v as u8 as i8 as i32 as u32 as u64,
        0x2E => v as u16 as i16 as i32 as u32 as u64,
        0x30 => v as u8 as i8 as i64 as u64,
        0x32 => v as u16 as i16 as i64 as u64,
        0x34 => v as u32 as i32 as i64 as u64,
        _ => v,
    })
}

fn trunc_s32(x: f64) -> Result<u64, Trap> {
    if x.is_nan() {
        return Err(Trap::InvalidConversion);
    }
    let t = x.trunc();
    if !(-2147483648.0..=2147483647.0).contains(&t) {
        return Err(Trap::IntegerOverflow);
    }
    Ok(t as i32 as u32 as u64)
}

fn trunc_u32(x: f64) -> Result<u64, Trap> {
    if x.is_nan() {
        return Err(Trap::InvalidConversion);
    }
    let t = x.trunc();
    if !(0.0..=4294967295.0).contains(&t) {
        return Err(Trap::IntegerOverflow);
    }
    Ok(t as u32 as u64)
}

fn trunc_s64(x: f64) -> Result<u64, Trap> {
    if x.is_nan() {
        return Err(Trap::InvalidConversion);
    }
    let t = x.trunc();
    if !(-9223372036854775808.0..9223372036854775808.0).contains(&t) {
        return Err(Trap::IntegerOverflow);
    }
    Ok(t as i64 as u64)
}

fn trunc_u64(x: f64) -> Result<u64, Trap> {
    if x.is_nan() {
        return Err(Trap::InvalidConversion);
    }
    let t = x.trunc();
    if !(0.0..18446744073709551616.0).contains(&t) {
        return Err(Trap::IntegerOverflow);
    }
    Ok(t as u64)
}

fn f32_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a < b {
        a
    } else if b < a {
        b
    } else {
        // Equal: -0 wins over +0.
        f32::from_bits(a.to_bits() | b.to_bits())
    }
}

fn f32_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a > b {
        a
    } else if b > a {
        b
    } else {
        f32::from_bits(a.to_bits() & b.to_bits())
    }
}

fn f64_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else if b < a {
        b
    } else {
        f64::from_bits(a.to_bits() | b.to_bits())
    }
}

fn f64_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else if b > a {
        b
    } else {
        f64::from_bits(a.to_bits() & b.to_bits())
    }
}

/// Numeric instructions 0x45..=0xC4.
fn num(op: u8, s: &mut Vec<u64>) -> Result<(), Trap> {
    const UNDERFLOW: Trap = Trap::InvalidCode("value stack underflow");
    macro_rules! pop {
        () => {
            s.pop().ok_or(UNDERFLOW)?
        };
    }
    macro_rules! top {
        () => {
            s.last_mut().ok_or(UNDERFLOW)?
        };
    }
    // Unary/binary over i32 (as u32), i64 (as u64), f32, f64. Integer
    // results are written back zero-extended.
    macro_rules! ui32 { (|$a:ident| $e:expr) => {{ let t = top!(); let $a = *t as u32; *t = ($e) as u32 as u64; }}; }
    macro_rules! bi32 { (|$a:ident, $b:ident| $e:expr) => {{ let $b = pop!() as u32; let t = top!(); let $a = *t as u32; *t = ($e) as u32 as u64; }}; }
    macro_rules! ui64 { (|$a:ident| $e:expr) => {{ let t = top!(); let $a = *t; *t = ($e) as u64; }}; }
    macro_rules! bi64 { (|$a:ident, $b:ident| $e:expr) => {{ let $b = pop!(); let t = top!(); let $a = *t; *t = ($e) as u64; }}; }
    macro_rules! uf32 { (|$a:ident| $e:expr) => {{ let t = top!(); let $a = f32::from_bits(*t as u32); let r: f32 = $e; *t = r.to_bits() as u64; }}; }
    macro_rules! bf32 { (|$a:ident, $b:ident| $e:expr) => {{ let $b = f32::from_bits(pop!() as u32); let t = top!(); let $a = f32::from_bits(*t as u32); let r: f32 = $e; *t = r.to_bits() as u64; }}; }
    macro_rules! uf64 { (|$a:ident| $e:expr) => {{ let t = top!(); let $a = f64::from_bits(*t); let r: f64 = $e; *t = r.to_bits(); }}; }
    macro_rules! bf64 { (|$a:ident, $b:ident| $e:expr) => {{ let $b = f64::from_bits(pop!()); let t = top!(); let $a = f64::from_bits(*t); let r: f64 = $e; *t = r.to_bits(); }}; }
    macro_rules! cf32 { (|$a:ident, $b:ident| $e:expr) => {{ let $b = f32::from_bits(pop!() as u32); let t = top!(); let $a = f32::from_bits(*t as u32); *t = ($e) as u64; }}; }
    macro_rules! cf64 { (|$a:ident, $b:ident| $e:expr) => {{ let $b = f64::from_bits(pop!()); let t = top!(); let $a = f64::from_bits(*t); *t = ($e) as u64; }}; }
    // Conversions: raw → raw.
    macro_rules! cvt { (|$a:ident| $e:expr) => {{ let t = top!(); let $a = *t; *t = $e; }}; }

    match op {
        0x45 => ui32!(|a| a == 0),
        0x46 => bi32!(|a, b| a == b),
        0x47 => bi32!(|a, b| a != b),
        0x48 => bi32!(|a, b| (a as i32) < (b as i32)),
        0x49 => bi32!(|a, b| a < b),
        0x4A => bi32!(|a, b| (a as i32) > (b as i32)),
        0x4B => bi32!(|a, b| a > b),
        0x4C => bi32!(|a, b| (a as i32) <= (b as i32)),
        0x4D => bi32!(|a, b| a <= b),
        0x4E => bi32!(|a, b| (a as i32) >= (b as i32)),
        0x4F => bi32!(|a, b| a >= b),

        0x50 => ui64!(|a| a == 0),
        0x51 => bi64!(|a, b| a == b),
        0x52 => bi64!(|a, b| a != b),
        0x53 => bi64!(|a, b| (a as i64) < (b as i64)),
        0x54 => bi64!(|a, b| a < b),
        0x55 => bi64!(|a, b| (a as i64) > (b as i64)),
        0x56 => bi64!(|a, b| a > b),
        0x57 => bi64!(|a, b| (a as i64) <= (b as i64)),
        0x58 => bi64!(|a, b| a <= b),
        0x59 => bi64!(|a, b| (a as i64) >= (b as i64)),
        0x5A => bi64!(|a, b| a >= b),

        0x5B => cf32!(|a, b| a == b),
        0x5C => cf32!(|a, b| a != b),
        0x5D => cf32!(|a, b| a < b),
        0x5E => cf32!(|a, b| a > b),
        0x5F => cf32!(|a, b| a <= b),
        0x60 => cf32!(|a, b| a >= b),
        0x61 => cf64!(|a, b| a == b),
        0x62 => cf64!(|a, b| a != b),
        0x63 => cf64!(|a, b| a < b),
        0x64 => cf64!(|a, b| a > b),
        0x65 => cf64!(|a, b| a <= b),
        0x66 => cf64!(|a, b| a >= b),

        0x67 => ui32!(|a| a.leading_zeros()),
        0x68 => ui32!(|a| a.trailing_zeros()),
        0x69 => ui32!(|a| a.count_ones()),
        0x6A => bi32!(|a, b| a.wrapping_add(b)),
        0x6B => bi32!(|a, b| a.wrapping_sub(b)),
        0x6C => bi32!(|a, b| a.wrapping_mul(b)),
        0x6D => bi32!(|a, b| {
            if b == 0 {
                return Err(Trap::DivisionByZero);
            }
            if a as i32 == i32::MIN && b as i32 == -1 {
                return Err(Trap::IntegerOverflow);
            }
            (a as i32 / b as i32) as u32
        }),
        0x6E => bi32!(|a, b| {
            if b == 0 {
                return Err(Trap::DivisionByZero);
            }
            a / b
        }),
        0x6F => bi32!(|a, b| {
            if b == 0 {
                return Err(Trap::DivisionByZero);
            }
            (a as i32).wrapping_rem(b as i32) as u32
        }),
        0x70 => bi32!(|a, b| {
            if b == 0 {
                return Err(Trap::DivisionByZero);
            }
            a % b
        }),
        0x71 => bi32!(|a, b| a & b),
        0x72 => bi32!(|a, b| a | b),
        0x73 => bi32!(|a, b| a ^ b),
        0x74 => bi32!(|a, b| a.wrapping_shl(b)),
        0x75 => bi32!(|a, b| (a as i32).wrapping_shr(b) as u32),
        0x76 => bi32!(|a, b| a.wrapping_shr(b)),
        0x77 => bi32!(|a, b| a.rotate_left(b % 32)),
        0x78 => bi32!(|a, b| a.rotate_right(b % 32)),

        0x79 => ui64!(|a| a.leading_zeros()),
        0x7A => ui64!(|a| a.trailing_zeros()),
        0x7B => ui64!(|a| a.count_ones()),
        0x7C => bi64!(|a, b| a.wrapping_add(b)),
        0x7D => bi64!(|a, b| a.wrapping_sub(b)),
        0x7E => bi64!(|a, b| a.wrapping_mul(b)),
        0x7F => bi64!(|a, b| {
            if b == 0 {
                return Err(Trap::DivisionByZero);
            }
            if a as i64 == i64::MIN && b as i64 == -1 {
                return Err(Trap::IntegerOverflow);
            }
            (a as i64 / b as i64) as u64
        }),
        0x80 => bi64!(|a, b| {
            if b == 0 {
                return Err(Trap::DivisionByZero);
            }
            a / b
        }),
        0x81 => bi64!(|a, b| {
            if b == 0 {
                return Err(Trap::DivisionByZero);
            }
            (a as i64).wrapping_rem(b as i64) as u64
        }),
        0x82 => bi64!(|a, b| {
            if b == 0 {
                return Err(Trap::DivisionByZero);
            }
            a % b
        }),
        0x83 => bi64!(|a, b| a & b),
        0x84 => bi64!(|a, b| a | b),
        0x85 => bi64!(|a, b| a ^ b),
        0x86 => bi64!(|a, b| a.wrapping_shl(b as u32)),
        0x87 => bi64!(|a, b| (a as i64).wrapping_shr(b as u32) as u64),
        0x88 => bi64!(|a, b| a.wrapping_shr(b as u32)),
        0x89 => bi64!(|a, b| a.rotate_left((b % 64) as u32)),
        0x8A => bi64!(|a, b| a.rotate_right((b % 64) as u32)),

        0x8B => uf32!(|a| a.abs()),
        0x8C => uf32!(|a| -a),
        0x8D => uf32!(|a| a.ceil()),
        0x8E => uf32!(|a| a.floor()),
        0x8F => uf32!(|a| a.trunc()),
        0x90 => uf32!(|a| a.round_ties_even()),
        0x91 => uf32!(|a| a.sqrt()),
        0x92 => bf32!(|a, b| a + b),
        0x93 => bf32!(|a, b| a - b),
        0x94 => bf32!(|a, b| a * b),
        0x95 => bf32!(|a, b| a / b),
        0x96 => bf32!(|a, b| f32_min(a, b)),
        0x97 => bf32!(|a, b| f32_max(a, b)),
        0x98 => bf32!(|a, b| a.copysign(b)),

        0x99 => uf64!(|a| a.abs()),
        0x9A => uf64!(|a| -a),
        0x9B => uf64!(|a| a.ceil()),
        0x9C => uf64!(|a| a.floor()),
        0x9D => uf64!(|a| a.trunc()),
        0x9E => uf64!(|a| a.round_ties_even()),
        0x9F => uf64!(|a| a.sqrt()),
        0xA0 => bf64!(|a, b| a + b),
        0xA1 => bf64!(|a, b| a - b),
        0xA2 => bf64!(|a, b| a * b),
        0xA3 => bf64!(|a, b| a / b),
        0xA4 => bf64!(|a, b| f64_min(a, b)),
        0xA5 => bf64!(|a, b| f64_max(a, b)),
        0xA6 => bf64!(|a, b| a.copysign(b)),

        0xA7 => cvt!(|a| a as u32 as u64),
        0xA8 => cvt!(|a| trunc_s32(f32::from_bits(a as u32) as f64)?),
        0xA9 => cvt!(|a| trunc_u32(f32::from_bits(a as u32) as f64)?),
        0xAA => cvt!(|a| trunc_s32(f64::from_bits(a))?),
        0xAB => cvt!(|a| trunc_u32(f64::from_bits(a))?),
        0xAC => cvt!(|a| a as u32 as i32 as i64 as u64),
        0xAD => cvt!(|a| a as u32 as u64),
        0xAE => cvt!(|a| trunc_s64(f32::from_bits(a as u32) as f64)?),
        0xAF => cvt!(|a| trunc_u64(f32::from_bits(a as u32) as f64)?),
        0xB0 => cvt!(|a| trunc_s64(f64::from_bits(a))?),
        0xB1 => cvt!(|a| trunc_u64(f64::from_bits(a))?),
        0xB2 => cvt!(|a| (a as u32 as i32 as f32).to_bits() as u64),
        0xB3 => cvt!(|a| (a as u32 as f32).to_bits() as u64),
        0xB4 => cvt!(|a| (a as i64 as f32).to_bits() as u64),
        0xB5 => cvt!(|a| (a as f32).to_bits() as u64),
        0xB6 => cvt!(|a| (f64::from_bits(a) as f32).to_bits() as u64),
        0xB7 => cvt!(|a| (a as u32 as i32 as f64).to_bits()),
        0xB8 => cvt!(|a| (a as u32 as f64).to_bits()),
        0xB9 => cvt!(|a| (a as i64 as f64).to_bits()),
        0xBA => cvt!(|a| (a as f64).to_bits()),
        0xBB => cvt!(|a| (f32::from_bits(a as u32) as f64).to_bits()),
        0xBC | 0xBE => cvt!(|a| a as u32 as u64),
        0xBD | 0xBF => {}
        0xC0 => cvt!(|a| a as u8 as i8 as i32 as u32 as u64),
        0xC1 => cvt!(|a| a as u16 as i16 as i32 as u32 as u64),
        0xC2 => cvt!(|a| a as u8 as i8 as i64 as u64),
        0xC3 => cvt!(|a| a as u16 as i16 as i64 as u64),
        0xC4 => cvt!(|a| a as u32 as i32 as i64 as u64),
        _ => return Err(Trap::InvalidCode("unknown numeric opcode")),
    }
    Ok(())
}
