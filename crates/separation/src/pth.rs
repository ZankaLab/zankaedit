//! A restricted reader for PyTorch checkpoints in the legacy (pre-1.6, non-zip) format.
//!
//! The file is five pickle streams followed by raw tensor storages:
//!
//! 1. a magic number, 2. the protocol version (1001), 3. a dictionary of system facts (byte
//!    order, type sizes), 4. the saved object, whose storages appear as persistent ids
//!    `("storage", <type>, <key>, <device>, <elements>, <view>)`, 5. the list of storage keys in
//!    the order their data follows;
//!
//! then, for each key in that order, the element count as a little-endian `i64` and the elements.
//!
//! The pickle opcodes come from the pickle protocol 2 description in Python's `pickletools`
//! documentation. Only what a state dictionary of tensors needs is understood: an ordered
//! dictionary, the tensor rebuild function and the float and integer storage types. Any other
//! global, opcode or shape is refused, and nothing from the file is ever run. Every length and
//! count is checked against the bytes that are left before anything is allocated.

use std::collections::HashMap;

use crate::SeparationError;

/// The magic number at the start of a legacy checkpoint.
const MAGIC: u128 = 0x1950_a86a_20f9_469c_fc6c;
/// The only protocol version this reader knows.
const PROTOCOL: i64 = 1001;
/// Deepest pickle stack and most memo entries a checkpoint may use.
const MAX_STACK: usize = 1 << 16;
const MAX_MEMO: usize = 1 << 20;

/// A tensor's data as 32-bit floats (integer tensors are converted), with its shape.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// The tensors of a checkpoint, by name.
#[derive(Clone, Debug, Default)]
pub struct Checkpoint {
    pub tensors: HashMap<String, TensorData>,
}

impl Checkpoint {
    /// The tensor `name`, which must have `shape`.
    pub fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, SeparationError> {
        let t = self.tensors.remove(name).ok_or_else(|| bad(format!("missing tensor `{name}`")))?;
        if t.shape != shape {
            return Err(bad(format!("tensor `{name}` has shape {:?}, expected {shape:?}", t.shape)));
        }
        Ok(t.data)
    }
}

fn bad(msg: impl Into<String>) -> SeparationError {
    SeparationError::Model(msg.into())
}

/// Element type of a storage.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    F32,
    F64,
    I64,
    I32,
}

impl Kind {
    fn from_global(name: &str) -> Option<Kind> {
        match name {
            "torch.FloatStorage" => Some(Kind::F32),
            "torch.DoubleStorage" => Some(Kind::F64),
            "torch.LongStorage" => Some(Kind::I64),
            "torch.IntStorage" => Some(Kind::I32),
            _ => None,
        }
    }
    fn size(self) -> usize {
        match self {
            Kind::F32 | Kind::I32 => 4,
            Kind::F64 | Kind::I64 => 8,
        }
    }
}

#[derive(Clone, Debug)]
enum Value {
    Mark,
    None,
    Bool(bool),
    Int(i64),
    /// A float; its value is not needed.
    Float,
    Str(String),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Global(String),
    Storage {
        key: String,
        kind: Kind,
        len: usize,
    },
    Tensor {
        key: String,
        kind: Kind,
        offset: usize,
        shape: Vec<usize>,
        stride: Vec<usize>,
    },
}

impl Value {
    fn as_usize(&self) -> Option<usize> {
        match self {
            Value::Int(i) => usize::try_from(*i).ok(),
            _ => None,
        }
    }
    fn as_usizes(&self) -> Option<Vec<usize>> {
        match self {
            Value::Tuple(v) | Value::List(v) => v.iter().map(Value::as_usize).collect(),
            _ => None,
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], SeparationError> {
        let end = self.pos.checked_add(n).filter(|e| *e <= self.b.len()).ok_or_else(|| bad("checkpoint is truncated"))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, SeparationError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, SeparationError> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Result<u32, SeparationError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn i64(&mut self) -> Result<i64, SeparationError> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(i64::from_le_bytes(a))
    }
    fn line(&mut self) -> Result<String, SeparationError> {
        let rest = &self.b[self.pos..];
        let n = rest.iter().position(|c| *c == b'\n').ok_or_else(|| bad("checkpoint is truncated"))?;
        let s = std::str::from_utf8(&rest[..n]).map_err(|_| bad("a global name is not UTF-8"))?.to_string();
        self.pos += n + 1;
        Ok(s)
    }
    fn text(&mut self, n: usize) -> Result<String, SeparationError> {
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| bad("a string is not UTF-8"))
    }

    /// Run one pickle stream to its STOP and return its value.
    fn pickle(&mut self) -> Result<Value, SeparationError> {
        let mut stack: Vec<Value> = Vec::new();
        let mut memo: HashMap<u32, Value> = HashMap::new();
        loop {
            if stack.len() > MAX_STACK || memo.len() > MAX_MEMO {
                return Err(bad("checkpoint pickle is too deep"));
            }
            let op = self.u8()?;
            match op {
                0x80 => {
                    let proto = self.u8()?;
                    if proto > 2 {
                        return Err(bad(format!("pickle protocol {proto} is not supported")));
                    }
                }
                b'.' => return stack.pop().ok_or_else(|| bad("empty pickle")),
                b'(' => stack.push(Value::Mark),
                b'N' => stack.push(Value::None),
                0x88 => stack.push(Value::Bool(true)),
                0x89 => stack.push(Value::Bool(false)),
                b'K' => stack.push(Value::Int(i64::from(self.u8()?))),
                b'M' => stack.push(Value::Int(i64::from(self.u16()?))),
                b'J' => stack.push(Value::Int(i64::from(self.u32()? as i32))),
                0x8a => {
                    let n = usize::from(self.u8()?);
                    stack.push(self.long(n)?);
                }
                b'G' => {
                    self.take(8)?;
                    stack.push(Value::Float);
                }
                b'X' | b'T' => {
                    let n = self.u32()? as usize;
                    stack.push(Value::Str(self.text(n)?));
                }
                b'U' => {
                    let n = usize::from(self.u8()?);
                    stack.push(Value::Str(self.text(n)?));
                }
                b'}' => stack.push(Value::Dict(Vec::new())),
                b']' => stack.push(Value::List(Vec::new())),
                b')' => stack.push(Value::Tuple(Vec::new())),
                b't' => {
                    let items = pop_mark(&mut stack)?;
                    stack.push(Value::Tuple(items));
                }
                0x85..=0x87 => {
                    let n = usize::from(op - 0x84);
                    let at = stack.len().checked_sub(n).ok_or_else(|| bad("pickle stack underflow"))?;
                    let items = stack.split_off(at);
                    stack.push(Value::Tuple(items));
                }
                b'q' => {
                    let k = u32::from(self.u8()?);
                    memo.insert(k, top(&stack)?.clone());
                }
                b'r' => {
                    let k = self.u32()?;
                    memo.insert(k, top(&stack)?.clone());
                }
                b'h' => {
                    let k = u32::from(self.u8()?);
                    stack.push(memo.get(&k).cloned().ok_or_else(|| bad("pickle memo miss"))?);
                }
                b'j' => {
                    let k = self.u32()?;
                    stack.push(memo.get(&k).cloned().ok_or_else(|| bad("pickle memo miss"))?);
                }
                b'c' => {
                    let module = self.line()?;
                    let name = self.line()?;
                    stack.push(Value::Global(format!("{module}.{name}")));
                }
                b'Q' => {
                    let pid = pop(&mut stack)?;
                    stack.push(storage(pid)?);
                }
                b'R' => {
                    let args = pop(&mut stack)?;
                    let func = pop(&mut stack)?;
                    stack.push(reduce(func, args)?);
                }
                b'b' => {
                    // state of an object: an ordered dictionary's `_metadata`, which is not needed
                    let _state = pop(&mut stack)?;
                    top(&stack)?;
                }
                b's' => {
                    let v = pop(&mut stack)?;
                    let k = pop(&mut stack)?;
                    match stack.last_mut() {
                        Some(Value::Dict(d)) => d.push((k, v)),
                        _ => return Err(bad("pickle SETITEM on a non-dictionary")),
                    }
                }
                b'u' => {
                    let items = pop_mark(&mut stack)?;
                    if items.len() % 2 != 0 {
                        return Err(bad("pickle SETITEMS with an odd count"));
                    }
                    let Some(Value::Dict(d)) = stack.last_mut() else {
                        return Err(bad("pickle SETITEMS on a non-dictionary"));
                    };
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        d.push((k, v));
                    }
                }
                b'a' => {
                    let v = pop(&mut stack)?;
                    match stack.last_mut() {
                        Some(Value::List(l)) => l.push(v),
                        _ => return Err(bad("pickle APPEND on a non-list")),
                    }
                }
                b'e' => {
                    let items = pop_mark(&mut stack)?;
                    match stack.last_mut() {
                        Some(Value::List(l)) => l.extend(items),
                        _ => return Err(bad("pickle APPENDS on a non-list")),
                    }
                }
                b'0' => {
                    pop(&mut stack)?;
                }
                _ => return Err(bad(format!("pickle opcode 0x{op:02x} is not supported"))),
            }
        }
    }

    /// A little-endian two's-complement integer of `n` bytes (at most 16).
    fn long(&mut self, n: usize) -> Result<Value, SeparationError> {
        if n > 16 {
            return Err(bad("pickle integer is too long"));
        }
        let s = self.take(n)?;
        let mut v: u128 = 0;
        for (i, b) in s.iter().enumerate() {
            v |= u128::from(*b) << (8 * i);
        }
        if n == 0 {
            return Ok(Value::Int(0));
        }
        if n < 16 && s[n - 1] & 0x80 != 0 {
            v |= u128::MAX << (8 * n);
        }
        let signed = v as i128;
        match i64::try_from(signed) {
            Ok(i) => Ok(Value::Int(i)),
            // only the magic number is wider than 64 bits; keep its bits in a string
            Err(_) => Ok(Value::Str(format!("0x{v:x}"))),
        }
    }
}

fn top(stack: &[Value]) -> Result<&Value, SeparationError> {
    stack.last().ok_or_else(|| bad("pickle stack underflow"))
}

fn pop(stack: &mut Vec<Value>) -> Result<Value, SeparationError> {
    match stack.pop() {
        Some(Value::Mark) | None => Err(bad("pickle stack underflow")),
        Some(v) => Ok(v),
    }
}

fn pop_mark(stack: &mut Vec<Value>) -> Result<Vec<Value>, SeparationError> {
    let at = stack.iter().rposition(|v| matches!(v, Value::Mark)).ok_or_else(|| bad("pickle mark missing"))?;
    let items = stack.split_off(at + 1);
    stack.pop();
    Ok(items)
}

/// A persistent id: `("storage", <type>, <key>, <device>, <elements>, <view>)`.
fn storage(pid: Value) -> Result<Value, SeparationError> {
    let Value::Tuple(v) = pid else {
        return Err(bad("persistent id is not a tuple"));
    };
    match v.as_slice() {
        [Value::Str(tag), Value::Global(ty), Value::Str(key), Value::Str(_device), Value::Int(len), Value::None] if tag == "storage" => {
            let kind = Kind::from_global(ty).ok_or_else(|| bad(format!("storage type {ty} is not supported")))?;
            let len = usize::try_from(*len).map_err(|_| bad("negative storage size"))?;
            Ok(Value::Storage { key: key.clone(), kind, len })
        }
        _ => Err(bad("persistent id is not a whole storage")),
    }
}

/// The only calls a state dictionary needs: an empty ordered dictionary and tensor rebuilds.
fn reduce(func: Value, args: Value) -> Result<Value, SeparationError> {
    let Value::Global(name) = func else {
        return Err(bad("pickle REDUCE of a non-global"));
    };
    let Value::Tuple(a) = args else {
        return Err(bad("pickle REDUCE arguments are not a tuple"));
    };
    match name.as_str() {
        "collections.OrderedDict" if a.is_empty() => Ok(Value::Dict(Vec::new())),
        "torch._utils._rebuild_tensor_v2" if a.len() >= 4 => {
            let Value::Storage { key, kind, len } = &a[0] else {
                return Err(bad("tensor without a storage"));
            };
            let offset = a[1].as_usize().ok_or_else(|| bad("tensor offset"))?;
            let shape = a[2].as_usizes().ok_or_else(|| bad("tensor shape"))?;
            let stride = a[3].as_usizes().ok_or_else(|| bad("tensor stride"))?;
            if shape.len() != stride.len() {
                return Err(bad("tensor shape and stride differ in rank"));
            }
            // the last element the view reaches must be inside the storage
            let mut last = offset;
            for (d, s) in shape.iter().zip(&stride) {
                if *d == 0 {
                    last = offset;
                    break;
                }
                last = d.checked_sub(1).and_then(|d| d.checked_mul(*s)).and_then(|x| x.checked_add(last)).ok_or_else(|| bad("tensor view overflows"))?;
            }
            let elems = shape.iter().try_fold(1usize, |a, d| a.checked_mul(*d)).ok_or_else(|| bad("tensor view overflows"))?;
            if elems > 0 && last >= *len {
                return Err(bad("tensor view reaches past its storage"));
            }
            Ok(Value::Tensor { key: key.clone(), kind: *kind, offset, shape, stride })
        }
        _ => Err(bad(format!("checkpoint calls {name}, which is not allowed"))),
    }
}

/// Read a legacy PyTorch checkpoint holding a dictionary of tensors.
pub fn read(bytes: &[u8]) -> Result<Checkpoint, SeparationError> {
    let mut r = Reader { b: bytes, pos: 0 };
    match r.pickle()? {
        Value::Str(s) if s == format!("0x{MAGIC:x}") => {}
        _ => return Err(bad("not a legacy PyTorch checkpoint")),
    }
    match r.pickle()? {
        Value::Int(PROTOCOL) => {}
        _ => return Err(bad("unsupported checkpoint protocol version")),
    }
    let Value::Dict(sys) = r.pickle()? else {
        return Err(bad("checkpoint system information is missing"));
    };
    let little = sys.iter().any(|(k, v)| matches!((k, v), (Value::Str(k), Value::Bool(true)) if k == "little_endian"));
    if !little {
        return Err(bad("big-endian checkpoints are not supported"));
    }
    let Value::Dict(obj) = r.pickle()? else {
        return Err(bad("the checkpoint is not a dictionary of tensors"));
    };
    let Value::List(keys) = r.pickle()? else {
        return Err(bad("the checkpoint's storage list is missing"));
    };
    let mut kinds: HashMap<&str, (Kind, usize)> = HashMap::new();
    for (_, v) in &obj {
        if let Value::Tensor { key, kind, .. } = v {
            kinds.insert(key.as_str(), (*kind, 0));
        }
    }
    let mut storages: HashMap<String, (Kind, &[u8])> = HashMap::new();
    for k in &keys {
        let Value::Str(k) = k else {
            return Err(bad("a storage key is not a string"));
        };
        let n = usize::try_from(r.i64()?).map_err(|_| bad("negative storage size"))?;
        let kind = kinds.get(k.as_str()).map_or(Kind::F32, |(k, _)| *k);
        let len = n.checked_mul(kind.size()).ok_or_else(|| bad("storage size overflows"))?;
        storages.insert(k.clone(), (kind, r.take(len)?));
    }
    let mut out = Checkpoint::default();
    for (k, v) in obj {
        let (Value::Str(name), Value::Tensor { key, kind, offset, shape, stride }) = (k, v) else {
            continue;
        };
        let (skind, data) = storages.get(&key).ok_or_else(|| bad(format!("tensor `{name}` has no storage")))?;
        if *skind != kind {
            return Err(bad(format!("tensor `{name}` disagrees with its storage type")));
        }
        let count = data.len() / kind.size();
        let elems: usize = shape.iter().product();
        let mut vals = Vec::with_capacity(elems);
        let mut idx = vec![0usize; shape.len()];
        for _ in 0..elems {
            let at = offset + idx.iter().zip(&stride).map(|(i, s)| i * s).sum::<usize>();
            if at >= count {
                return Err(bad(format!("tensor `{name}` reaches past its storage")));
            }
            vals.push(element(data, kind, at));
            for d in (0..idx.len()).rev() {
                idx[d] += 1;
                if idx[d] < shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        out.tensors.insert(name, TensorData { shape, data: vals });
    }
    Ok(out)
}

fn element(data: &[u8], kind: Kind, i: usize) -> f32 {
    let s = &data[i * kind.size()..(i + 1) * kind.size()];
    match kind {
        Kind::F32 => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        Kind::I32 => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32,
        Kind::F64 => f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f32,
        Kind::I64 => i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny legacy checkpoint written by hand: `{"w": float tensor [2, 3] (transposed view)}`.
    fn sample() -> Vec<u8> {
        let mut b = Vec::new();
        // magic as LONG1 (10 bytes)
        b.extend([0x80, 2, 0x8a, 10]);
        b.extend(&MAGIC.to_le_bytes()[..10]);
        b.push(b'.');
        b.extend([0x80, 2, b'M', 0xe9, 0x03, b'.']);
        b.extend([0x80, 2, b'}', b'X', 13, 0, 0, 0]);
        b.extend(b"little_endian");
        b.extend([0x88, b's', b'.']);
        // OrderedDict() then {"w": _rebuild_tensor_v2(storage, 0, (2, 3), (1, 2), False, None)}
        b.extend([0x80, 2]);
        b.extend(b"ccollections\nOrderedDict\n");
        b.extend([b')', b'R', b'q', 0, b'(', b'X', 1, 0, 0, 0, b'w']);
        b.extend(b"ctorch._utils\n_rebuild_tensor_v2\n");
        b.extend([b'(', b'(', b'X', 7, 0, 0, 0]);
        b.extend(b"storage");
        b.extend(b"ctorch\nFloatStorage\n");
        b.extend([b'X', 1, 0, 0, 0, b'7', b'X', 3, 0, 0, 0]);
        b.extend(b"cpu");
        b.extend([b'K', 6, b'N', b't', b'Q', b'K', 0, b'K', 2, b'K', 3, 0x86, b'K', 1, b'K', 2, 0x86, 0x89, b'N', b't', b'R', b'u', b'.']);
        b.extend([0x80, 2, b']', b'X', 1, 0, 0, 0, b'7', b'a', b'.']);
        b.extend(6i64.to_le_bytes());
        for v in [0f32, 1., 2., 3., 4., 5.] {
            b.extend(v.to_le_bytes());
        }
        b
    }

    #[test]
    fn reads_a_strided_tensor_in_logical_order() {
        let c = read(&sample()).unwrap();
        let t = &c.tensors["w"];
        assert_eq!(t.shape, vec![2, 3]);
        // stride (1, 2): element [i][j] is storage[i + 2 j]
        assert_eq!(t.data, vec![0., 2., 4., 1., 3., 5.]);
    }

    #[test]
    fn refuses_globals_outside_the_allowlist() {
        let s = sample();
        let at = s.windows(11).position(|w| w == b"OrderedDict").unwrap();
        let mut b = s.clone();
        b[at..at + 11].copy_from_slice(b"system_call");
        assert!(read(&b).is_err());
    }

    #[test]
    fn every_truncation_fails_without_panicking() {
        let s = sample();
        for n in 0..s.len() {
            assert!(read(&s[..n]).is_err(), "prefix of {n} bytes");
        }
    }
}
