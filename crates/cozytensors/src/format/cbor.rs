//! The header's bytes (spec §9, `spec/schema/header.cddl`): RFC 8949 core deterministic
//! CBOR, read strictly. Allowed: unsigned and negative integers, byte and text strings, arrays,
//! maps with text keys, `true`, `false`, and inside configs only finite floats (in their
//! shortest exact form) and `null`; every head in its shortest form, definite lengths only, map keys in
//! bytewise order of their encodings. A header has one encoding, so decoding and re-encoding
//! reproduces its bytes. A reader skips, still strictly, any elements after the fields it knows
//! at the end of the root and of every record: later versions append fields.

use std::collections::{BTreeMap, HashSet};

use super::{
    check_format, invalid, Body, ClassRef, Component, ComponentV2, ConfigValue, Dtype, Encoding,
    Error, GroupKind, GroupMeta, Header, HeaderVersion, Location, Metadata, ObjectRef, Part,
    Pipeline, Result, Tensor, Value, CONFIG_FILE, HEADER_FORMAT, HEADER_FORMAT_V2,
};

/// The deepest nesting a value may use.
const DEPTH: usize = 64;

const UINT: u8 = 0;
const NINT: u8 = 1;
const BYTES: u8 = 2;
const TEXT: u8 = 3;
const ARRAY: u8 = 4;
const MAP: u8 = 5;
const SIMPLE: u8 = 7;
const FALSE: u8 = 0xf4;
const TRUE: u8 = 0xf5;
const NULL: u8 = 0xf6;

struct Writer(Vec<u8>);

impl Writer {
    fn head(&mut self, major: u8, n: u64) {
        let m = major << 5;
        match n {
            0..=23 => self.0.push(m | n as u8),
            24..=0xff => self.0.extend([m | 24, n as u8]),
            0x100..=0xffff => {
                self.0.push(m | 25);
                self.0.extend((n as u16).to_be_bytes());
            }
            0x1_0000..=0xffff_ffff => {
                self.0.push(m | 26);
                self.0.extend((n as u32).to_be_bytes());
            }
            _ => {
                self.0.push(m | 27);
                self.0.extend(n.to_be_bytes());
            }
        }
    }
    fn uint(&mut self, n: u64) {
        self.head(UINT, n)
    }
    fn text(&mut self, s: &str) {
        self.head(TEXT, s.len() as u64);
        self.0.extend(s.as_bytes());
    }
    fn array(&mut self, n: usize) {
        self.head(ARRAY, n as u64)
    }
    fn shape(&mut self, shape: &[u64]) {
        self.array(shape.len());
        shape.iter().for_each(|n| self.uint(*n));
    }
    fn location(&mut self, at: &Location) {
        self.array(3);
        self.uint(at.chunk);
        self.uint(at.offset);
        self.uint(at.length);
    }
    fn class(&mut self, c: &ClassRef) {
        self.array(3);
        [&c.library, &c.version, &c.name].into_iter().for_each(|t| self.text(t));
    }
    fn object(&mut self, r: &ObjectRef) {
        self.array(2);
        self.head(BYTES, 32);
        let hex = r.sha256.as_bytes();
        self.0.extend(hex.chunks(2).map(|d| nibble(d[0]) << 4 | nibble(d[1])));
        self.uint(r.length);
    }
    fn int(&mut self, i: i128) -> Result<()> {
        match (u64::try_from(i), i64::try_from(i)) {
            (Ok(n), _) => self.uint(n),
            (_, Ok(n)) => self.head(NINT, !(n as u64)),
            _ => return invalid(format!("{i} is outside [-2^63, 2^64)")),
        }
        Ok(())
    }
    fn value(&mut self, v: &Value) -> Result<()> {
        match v {
            Value::Bool(b) => self.0.push(if *b { TRUE } else { FALSE }),
            Value::Int(i) => self.int(*i)?,
            Value::Str(s) => self.text(s),
            Value::List(items) => {
                self.array(items.len());
                items.iter().try_for_each(|item| self.value(item))?;
            }
            Value::Map(map) => self.map(map, Writer::value)?,
        }
        Ok(())
    }
    fn config(&mut self, v: &ConfigValue) -> Result<()> {
        match v {
            ConfigValue::Null => self.0.push(NULL),
            ConfigValue::Bool(b) => self.0.push(if *b { TRUE } else { FALSE }),
            ConfigValue::Number(n) => match (n.as_u64(), n.as_i64(), n.as_f64()) {
                (Some(u), _, _) => self.uint(u),
                (_, Some(i), _) => self.int(i.into())?,
                (_, _, Some(f)) => self.float(f),
                _ => return invalid(format!("config number {n}")),
            },
            ConfigValue::String(s) => self.text(s),
            ConfigValue::Array(items) => {
                self.array(items.len());
                items.iter().try_for_each(|item| self.config(item))?;
            }
            ConfigValue::Object(map) => self.map(map, Writer::config)?,
        }
        Ok(())
    }
    /// The shortest of half, single and double that holds a finite `f` exactly.
    fn float(&mut self, f: f64) {
        if let Some(h) = half(f) {
            self.0.push(0xf9);
            self.0.extend(h.to_be_bytes());
        } else if f as f32 as f64 == f {
            self.0.push(0xfa);
            self.0.extend((f as f32).to_bits().to_be_bytes());
        } else {
            self.0.push(0xfb);
            self.0.extend(f.to_bits().to_be_bytes());
        }
    }
    /// Text keys in bytewise order of their encodings: shorter first, then by bytes.
    fn map<'m, V: 'm>(
        &mut self,
        map: impl IntoIterator<Item = (&'m String, &'m V)>,
        mut item: impl FnMut(&mut Self, &V) -> Result<()>,
    ) -> Result<()> {
        let mut entries: Vec<(&String, &V)> = map.into_iter().collect();
        entries.sort_by(|a, b| (a.0.len(), a.0.as_bytes()).cmp(&(b.0.len(), b.0.as_bytes())));
        self.head(MAP, entries.len() as u64);
        for (k, v) in entries {
            self.text(k);
            item(self, v)?;
        }
        Ok(())
    }
}

/// A finite `f` as an IEEE half, when that is exact.
fn half(f: f64) -> Option<u16> {
    let sign = if f.is_sign_negative() { 0x8000 } else { 0 };
    let a = f.abs();
    let e = (a.to_bits() >> 52) as i32 - 1023;
    let (bits, m) = match e {
        16.. => return None,
        -14..=15 => (((e + 15) as u16) << 10, a * 2f64.powi(10 - e) - 1024.0),
        _ => (0, a * 2f64.powi(24)),
    };
    (m.fract() == 0.0 && m < 1024.0).then_some(sign | bits | m as u16)
}

/// An IEEE half's value; NaN for an infinity or NaN.
fn from_half(h: u16) -> f64 {
    let (e, m) = (i32::from(h >> 10 & 31), f64::from(h & 1023));
    let a = match e {
        0 => m * 2f64.powi(-24),
        31 => f64::NAN,
        _ => (1024.0 + m) * 2f64.powi(e - 25),
    };
    if h >> 15 == 1 { -a } else { a }
}

pub(crate) fn write(h: &Header) -> Result<Vec<u8>> {
    let is_v2 = h.is_v2();
    let encodings = h.encodings();
    let index = |e: &Encoding| encodings.iter().position(|x| *x == e).unwrap() as u64 + 1;
    let mut w = Writer(Vec::with_capacity(256 * 1024));
    w.array(6);
    w.text(h.format_tag());
    w.array(h.chunks.len());
    h.chunks.iter().for_each(|c| w.object(c));
    w.array(encodings.len());
    for e in &encodings {
        w.array(2);
        w.text(&e.scheme);
        w.map(&e.params, Writer::value)?;
    }
    match h.pipeline() {
        None => w.array(0),
        Some(p) => {
            w.array(2);
            w.class(&p.class);
            w.map(&p.config, Writer::config)?;
        }
    }
    w.array(h.components().len());
    for (ci, c) in h.components().iter().enumerate() {
        if is_v2 {
            w.array(8);
        } else {
            w.array(5 + c.config_file.is_some() as usize);
        }
        w.text(&c.name);
        w.class(&c.class);
        w.map(&c.config, Writer::config)?;
        w.array(c.tensors.len());
        for (ti, t) in c.tensors.iter().enumerate() {
            let group_id = h.tensor_group_id_at(ci, ti);
            if is_v2 && group_id.is_none() {
                return invalid(format!(
                    "{}/{}: cozytensors/2 tensor missing required group_id",
                    c.name, t.key
                ));
            }
            w.array(5 + usize::from(group_id.is_some()));
            w.text(&t.key);
            w.text(t.dtype.name());
            w.shape(&t.shape);
            match &t.body {
                Body::Data(at) => {
                    w.uint(0);
                    w.location(at);
                }
                Body::Encoded { encoding, parts } => {
                    w.uint(index(encoding));
                    w.array(parts.len());
                    for p in parts {
                        w.array(4);
                        w.text(&p.role);
                        w.text(p.dtype.name());
                        w.shape(&p.shape);
                        w.location(&p.at());
                    }
                }
            }
            if let Some(gid) = group_id {
                w.uint(u64::from(gid));
            }
        }
        w.map(&c.assets, |w, r| { w.object(r); Ok(()) })?;
        if is_v2 {
            w.text(c.config_name());
            let arch = h.component_arch_at(ci).ok_or_else(|| {
                Error::Invalid(format!("component {:?}: cozytensors/2 missing arch", c.name))
            })?;
            w.text(arch);
            let groups = h.component_groups_at(ci).ok_or_else(|| {
                Error::Invalid(format!(
                    "component {:?}: cozytensors/2 missing groups",
                    c.name
                ))
            })?;
            w.array(groups.len());
            for (&gid, meta) in groups {
                w.array(3);
                w.uint(u64::from(gid));
                match meta.kind {
                    GroupKind::PinnedShared => {
                        w.array(1);
                        w.text("pinned_shared");
                    }
                    GroupKind::StreamedBlock { index } => {
                        w.array(2);
                        w.text("streamed_block");
                        w.uint(u64::from(index));
                    }
                    GroupKind::StageOnly => {
                        w.array(1);
                        w.text("stage_only");
                    }
                }
                w.uint(meta.aligned_bytes);
            }
        } else if let Some(file) = &c.config_file {
            w.text(file);
        }
    }
    w.map(&h.metadata, Writer::value)?;
    Ok(w.0)
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let digits = bytes
        .iter()
        .flat_map(|b| [DIGITS[(b >> 4) as usize], DIGITS[(b & 15) as usize]]);
    String::from_utf8(digits.collect()).expect("hex is ASCII")
}

/// A lowercase hex digit's value ([`ObjectRef`] holds only those).
fn nibble(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        _ => c - b'a' + 10,
    }
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        match self.b.get(self.at..).and_then(|rest| rest.get(..n)) {
            Some(s) => {
                self.at += n;
                Ok(s)
            }
            None => invalid(format!("truncated at byte {}", self.at)),
        }
    }

    /// A head: its major type and argument, in shortest form, never indefinite.
    fn head(&mut self) -> Result<(u8, u64)> {
        let at = self.at;
        let first = self.take(1)?[0];
        let (major, info) = (first >> 5, first & 31);
        match first {
            FALSE | TRUE => return Ok((SIMPLE, (first == TRUE) as u64)),
            NULL => return invalid(format!("null outside a config at byte {at}")),
            0xf7 => return invalid(format!("undefined at byte {at}")),
            0xf9..=0xfb => return invalid(format!("a float outside a config at byte {at}")),
            _ if major == SIMPLE => {
                return invalid(format!("simple value {first:#x} at byte {at}"));
            }
            _ if major == 6 => return invalid(format!("a tag at byte {at}")),
            _ => {}
        }
        let mut wide = |n: usize| -> Result<u64> {
            Ok(self.take(n)?.iter().fold(0, |a, b| a << 8 | *b as u64))
        };
        let (n, min) = match info {
            0..=23 => (info as u64, 0),
            24 => (wide(1)?, 24),
            25 => (wide(2)?, 0x100),
            26 => (wide(4)?, 0x1_0000),
            27 => (wide(8)?, 0x1_0000_0000),
            31 => return invalid(format!("an indefinite length at byte {at}")),
            _ => return invalid(format!("reserved head {first:#x} at byte {at}")),
        };
        if n < min {
            return invalid(format!("a non-preferred head at byte {at}"));
        }
        Ok((major, n))
    }

    fn expect(&mut self, major: u8, what: &str) -> Result<u64> {
        let at = self.at;
        match self.head()? {
            (m, n) if m == major => Ok(n),
            _ => invalid(format!("{what}: wrong type at byte {at}")),
        }
    }
    fn uint(&mut self, what: &str) -> Result<u64> {
        self.expect(UINT, what)
    }
    fn text(&mut self, what: &str) -> Result<&'a str> {
        let n = self.expect(TEXT, what)?;
        let at = self.at;
        std::str::from_utf8(self.take(len(n)?)?)
            .or_else(|_| invalid(format!("{what}: invalid UTF-8 at byte {at}")))
    }
    /// `[library, version, name]`, exactly.
    fn class(&mut self, what: &str) -> Result<ClassRef> {
        if self.list(what)? != 3 {
            return invalid(format!("{what}: not [library, version, name]"));
        }
        let mut text = || self.text(what).map(str::to_owned);
        Ok(ClassRef { library: text()?, version: text()?, name: text()? })
    }
    /// A record of at least `n` fields; the count of fields after them, to [`Reader::skip`].
    fn record(&mut self, n: u64, what: &str) -> Result<u64> {
        match self.expect(ARRAY, what)? {
            got if got >= n => Ok(got - n),
            got => invalid(format!("{what}: {got} fields, not at least {n}")),
        }
    }

    /// Passes over `n` trailing extension items a newer writer may have added (spec §9):
    /// accepts strictly the deterministic CBOR value domain (unsigned and negative integers in
    /// `[-2^63, 2^64)`, text strings, byte strings recursively, arrays, canonical text-keyed
    /// maps, and `false`/`true`) and rejects `null`, `undefined`, floats, CBOR tags, and any
    /// non-canonical encoding.
    fn skip(&mut self, n: u64, depth: usize) -> Result<()> {
        if depth > DEPTH {
            return invalid("items nested too deep");
        }
        for _ in 0..n {
            let at = self.at;
            match self.head()? {
                (BYTES, n) => drop(self.take(len(n)?)?),
                (TEXT, _) => {
                    self.at = at;
                    self.text("a string")?;
                }
                (ARRAY, n) => self.skip(n, depth + 1)?,
                (MAP, n) => {
                    let mut previous: &[u8] = &[];
                    for _ in 0..n {
                        let start = self.at;
                        let key = self.text("a map key")?;
                        if previous >= &self.b[start..self.at] {
                            return invalid(format!("map key {key:?} is out of order or repeated"));
                        }
                        previous = &self.b[start..self.at];
                        self.skip(1, depth + 1)?;
                    }
                }
                (NINT, n) if n > i64::MAX as u64 => {
                    return invalid(format!("an integer below -2^63 at byte {at}"));
                }
                (UINT, _) | (NINT, _) | (SIMPLE, _) => {}
                (other, _) => return invalid(format!("unsupported CBOR major type {other} at byte {at}")),
            }
        }
        Ok(())
    }
    fn list(&mut self, what: &str) -> Result<u64> {
        self.expect(ARRAY, what)
    }
    fn shape(&mut self) -> Result<Vec<u64>> {
        let n = self.list("a shape")?;
        (0..n).map(|_| self.uint("a shape extent")).collect()
    }
    /// A dtype name; an unknown one is a newer dtype, read raw.
    fn dtype(&mut self) -> Result<Dtype> {
        match self.text("a dtype")? {
            "" => invalid("an empty dtype"),
            name => Ok(Dtype::parse(name)),
        }
    }
    fn object(&mut self, what: &str) -> Result<ObjectRef> {
        let fields = self.record(2, what)?;
        let sha = self.expect(BYTES, what)?;
        if sha != 32 {
            return invalid(format!("{what}: its sha256 is {sha} bytes"));
        }
        let sha256 = hex(self.take(32)?);
        let length = self.uint(what)?;
        self.skip(fields, 2)?;
        Ok(ObjectRef { sha256, length })
    }
    fn location(&mut self) -> Result<Location> {
        let more = self.record(3, "a location")?;
        let at = Location {
            chunk: self.uint("a chunk index")?,
            offset: self.uint("an offset")?,
            length: self.uint("a length")?,
        };
        self.skip(more, 2)?;
        Ok(at)
    }

    fn value(&mut self, depth: usize) -> Result<Value> {
        if depth > DEPTH {
            return invalid("values nested too deep");
        }
        let at = self.at;
        let (major, n) = self.head()?;
        Ok(match major {
            UINT => Value::Int(n.into()),
            NINT if n <= i64::MAX as u64 => Value::Int(-1 - i128::from(n)),
            NINT => return invalid(format!("an integer below -2^63 at byte {at}")),
            TEXT => {
                self.at = at;
                Value::Str(self.text("a string")?.to_owned())
            }
            ARRAY => Value::List(
                (0..n)
                    .map(|_| self.value(depth + 1))
                    .collect::<Result<_>>()?,
            ),
            MAP => {
                self.at = at;
                Value::Map(self.map(depth, Reader::value)?)
            }
            SIMPLE => Value::Bool(n == 1),
            _ => return invalid(format!("a byte string value at byte {at}")),
        })
    }

    /// A config value: a value, or a finite float in its shortest exact form, or null.
    fn config(&mut self, depth: usize) -> Result<ConfigValue> {
        if depth > DEPTH {
            return invalid("values nested too deep");
        }
        let at = self.at;
        match self.b.get(at).copied() {
            Some(NULL) => {
                self.at += 1;
                return Ok(ConfigValue::Null);
            }
            Some(first @ 0xf9..=0xfb) => {
                let bits = self.take(1 + (1usize << (first - 0xf8)))?[1..]
                    .iter()
                    .fold(0u64, |a, b| a << 8 | *b as u64);
                let f = match first {
                    0xf9 => from_half(bits as u16),
                    0xfa => f32::from_bits(bits as u32) as f64,
                    _ => f64::from_bits(bits),
                };
                let Some(n) = serde_json::Number::from_f64(f) else {
                    return invalid(format!("a float that is not finite at byte {at}"));
                };
                let mut shortest = Writer(Vec::with_capacity(9));
                shortest.float(f);
                if shortest.0 != self.b[at..self.at] {
                    return invalid(format!("a float not in its shortest form at byte {at}"));
                }
                return Ok(ConfigValue::Number(n));
            }
            _ => {}
        }
        let (major, n) = self.head()?;
        Ok(match major {
            UINT => ConfigValue::from(n),
            NINT if n <= i64::MAX as u64 => ConfigValue::from(-1 - n as i64),
            NINT => return invalid(format!("an integer below -2^63 at byte {at}")),
            TEXT => {
                self.at = at;
                ConfigValue::from(self.text("a string")?)
            }
            ARRAY => ConfigValue::Array(
                (0..n)
                    .map(|_| self.config(depth + 1))
                    .collect::<Result<_>>()?,
            ),
            MAP => {
                self.at = at;
                ConfigValue::Object(self.map(depth, Reader::config)?.into_iter().collect())
            }
            SIMPLE => ConfigValue::Bool(n == 1),
            _ => return invalid(format!("a byte string value at byte {at}")),
        })
    }

    /// A map with text keys in bytewise order of their encodings, none repeated.
    fn map<T>(
        &mut self,
        depth: usize,
        mut item: impl FnMut(&mut Self, usize) -> Result<T>,
    ) -> Result<BTreeMap<String, T>> {
        let n = self.expect(MAP, "a map")?;
        let mut out = BTreeMap::new();
        let mut previous: &[u8] = &[];
        for _ in 0..n {
            let start = self.at;
            let key = self.text("a map key")?;
            let encoded = &self.b[start..self.at];
            if previous >= encoded {
                return invalid(format!("map key {key:?} is out of order or repeated"));
            }
            previous = encoded;
            out.insert(key.to_owned(), item(self, depth + 1)?);
        }
        Ok(out)
    }
}

fn len(n: u64) -> Result<usize> {
    usize::try_from(n).or_else(|_| invalid("a length beyond this platform"))
}

/// Room to reserve for `n` items an untrusted count announces.
fn room(n: u64) -> usize {
    n.min(1 << 12) as usize
}

pub(crate) fn read(bytes: &[u8]) -> Result<Header> {
    parse(bytes)
}

fn parse(bytes: &[u8]) -> Result<Header> {
    let mut r = Reader { b: bytes, at: 0 };
    let fields = r.list("the header")?;
    let format_str = r.text("format")?;
    let version = if check_format(format_str, HEADER_FORMAT).is_ok() {
        HeaderVersion::V1
    } else if check_format(format_str, HEADER_FORMAT_V2).is_ok() {
        HeaderVersion::V2
    } else {
        return Err(Error::Format {
            found: format_str.into(),
            expected: HEADER_FORMAT,
        });
    };
    let Some(more) = fields.checked_sub(6) else {
        return invalid(format!("the header: {fields} fields, not at least 6"));
    };
    let n = r.list("chunks")?;
    let mut chunks = Vec::with_capacity(room(n));
    for _ in 0..n {
        chunks.push(r.object("a chunk")?);
    }
    let mut encodings = Vec::new();
    let mut seen = HashSet::new();
    for _ in 0..r.list("encodings")? {
        let fields = r.record(2, "an encoding")?;
        let start = r.at;
        let scheme = r.text("a scheme")?.to_owned();
        let params = r.map(1, Reader::value)?;
        let identity = &bytes[start..r.at];
        r.skip(fields, 2)?;
        if scheme.is_empty() || !seen.insert(identity) {
            return invalid(format!("encoding {scheme:?} is unnamed or repeated"));
        }
        encodings.push(Encoding { scheme, params });
    }
    let pipeline = match r.list("the pipeline")? {
        0 => None,
        1 => return invalid("the pipeline: 1 field, not 0 or at least 2"),
        n => {
            let class = r.class("the pipeline's class")?;
            let config = r.map(1, Reader::config)?.into_iter().collect();
            r.skip(n - 2, 2)?;
            Some(Pipeline { class, config })
        }
    };
    let mut cited = 0;
    let n = r.list("components")?;
    if version == HeaderVersion::V2 {
        let mut components_v2 = Vec::with_capacity(room(n));
        for _ in 0..n {
            let fields = r.record(8, "a v2 component")?;
            let name = r.text("a component name")?.to_owned();
            let class = r.class("a component class")?;
            let config = r.map(2, Reader::config)?.into_iter().collect();
            let tn = r.list("tensors")?;
            let mut tensors = Vec::with_capacity(room(tn));
            let mut comp_groups = Vec::with_capacity(room(tn));
            for _ in 0..tn {
                let (t, group_id) = tensor(&mut r, &encodings, &mut cited)?;
                let Some(gid) = group_id else {
                    return invalid(format!(
                        "{name}/{}: cozytensors/2 tensor missing required group_id",
                        t.key
                    ));
                };
                comp_groups.push(gid);
                tensors.push(t);
            }
            let assets = r.map(2, |r, _| r.object("an asset"))?;
            let cf = r.text("a config file")?;
            let config_file = (cf != CONFIG_FILE).then(|| cf.to_owned());
            let arch = r.text("a component arch")?.to_owned();
            let gn = r.list("component groups")?;
            let mut groups = BTreeMap::new();
            let mut prev_gid: Option<u32> = None;
            for _ in 0..gn {
                let gmore = r.record(3, "a group_meta")?;
                let raw_gid = r.uint("a group_id")?;
                let gid = u32::try_from(raw_gid).map_err(|_| {
                    Error::Invalid(format!(
                        "component {name:?}: group_id {raw_gid} exceeds u32::MAX"
                    ))
                })?;
                if let Some(prev) = prev_gid {
                    if gid <= prev {
                        return invalid(format!(
                            "component {name:?}: groups must be strictly ascending by group_id (got {gid} after {prev})"
                        ));
                    }
                }
                prev_gid = Some(gid);
                let kind = parse_group_kind(&mut r, &name, gid)?;
                let aligned_bytes = r.uint("group aligned_bytes")?;
                r.skip(gmore, 3)?;
                groups.insert(gid, GroupMeta { kind, aligned_bytes });
            }
            r.skip(fields, 2)?;
            components_v2.push(ComponentV2 {
                component: Component {
                    name,
                    class,
                    config,
                    tensors,
                    assets,
                    config_file,
                },
                arch,
                groups,
                tensor_groups: comp_groups,
            });
        }
        if cited != encodings.len() {
            return invalid(format!(
                "{cited} of {} encodings are cited",
                encodings.len()
            ));
        }
        let metadata: Metadata = r.map(0, Reader::value)?;
        r.skip(more, 1)?;
        if r.at != bytes.len() {
            return invalid(format!("{} bytes after the header", bytes.len() - r.at));
        }
        return Header::new_v2(chunks, pipeline, components_v2, metadata);
    }

    let mut components = Vec::with_capacity(room(n));
    let mut tensor_groups = std::collections::HashMap::new();
    for ci in 0..n {
        let mut fields = r.record(5, "a component")?;
        let name = r.text("a component name")?.to_owned();
        let class = r.class("a component class")?;
        let config = r.map(2, Reader::config)?.into_iter().collect();
        let tn = r.list("tensors")?;
        let mut tensors = Vec::with_capacity(room(tn));
        for ti in 0..tn {
            let (t, group_id) = tensor(&mut r, &encodings, &mut cited)?;
            if let Some(gid) = group_id {
                tensor_groups.insert((ci as usize, ti as usize), gid);
            }
            tensors.push(t);
        }
        let assets = r.map(2, |r, _| r.object("an asset"))?;
        // Later fields follow config_file, which is then `config.json` for the default.
        let config_file = match fields {
            0 => None,
            _ => {
                fields -= 1;
                Some(r.text("a config file")?.to_owned())
                    .filter(|f| fields == 0 || f != CONFIG_FILE)
            }
        };
        r.skip(fields, 2)?;
        components.push(Component {
            name,
            class,
            config,
            tensors,
            assets,
            config_file,
        });
    }
    if cited != encodings.len() {
        return invalid(format!(
            "{cited} of {} encodings are cited",
            encodings.len()
        ));
    }
    let metadata: Metadata = r.map(0, Reader::value)?;
    r.skip(more, 1)?;
    if r.at != bytes.len() {
        return invalid(format!("{} bytes after the header", bytes.len() - r.at));
    }
    let mut header = Header::new(chunks, pipeline, components, metadata)?;
    header.set_tensor_groups_raw(tensor_groups);
    Ok(header)
}

fn parse_group_kind(r: &mut Reader, comp: &str, gid: u32) -> Result<GroupKind> {
    let klen = r.list("a group kind")?;
    if klen == 0 {
        return invalid(format!("component {comp:?}: group {gid}: empty group kind"));
    }
    let tag = r.text("a group kind tag")?;
    match tag {
        "pinned_shared" => {
            r.skip(klen - 1, 4)?;
            Ok(GroupKind::PinnedShared)
        }
        "streamed_block" => {
            if klen < 2 {
                return invalid(format!(
                    "component {comp:?}: group {gid}: streamed_block requires block index"
                ));
            }
            let raw_idx = r.uint("a streamed_block index")?;
            let index = u32::try_from(raw_idx).map_err(|_| {
                Error::Invalid(format!(
                    "component {comp:?}: group {gid}: streamed_block index {raw_idx} exceeds u32::MAX"
                ))
            })?;
            r.skip(klen - 2, 4)?;
            Ok(GroupKind::StreamedBlock { index })
        }
        "stage_only" => {
            r.skip(klen - 1, 4)?;
            Ok(GroupKind::StageOnly)
        }
        other => invalid(format!(
            "component {comp:?}: group {gid}: unknown group kind {other:?}"
        )),
    }
}

/// One tensor plus its optional pack-time logical `group_id`.
/// `cited` counts the encodings cited so far: each is first cited in table order.
fn tensor(r: &mut Reader, encodings: &[Encoding], cited: &mut usize) -> Result<(Tensor, Option<u32>)> {
    let mut fields = r.record(5, "a tensor")?;
    let key = r.text("a tensor key")?.to_owned();
    let dtype = r.dtype()?;
    let shape = r.shape()?;
    let body = match r.uint("an encoding index")? {
        0 => Body::Data(r.location()?),
        i => {
            let i = usize::try_from(i - 1).unwrap_or(usize::MAX);
            if i > *cited || i >= encodings.len() {
                return invalid(format!(
                    "{key}: encoding {} is out of range or order",
                    i + 1
                ));
            }
            *cited = (*cited).max(i + 1);
            let n = r.list("parts")?;
            let mut parts = Vec::with_capacity(room(n).min(8));
            for _ in 0..n {
                let more = r.record(4, "a part")?;
                let role = r.text("a role")?.to_owned();
                let dtype = r.dtype()?;
                let shape = r.shape()?;
                let at = r.location()?;
                r.skip(more, 4)?;
                let (chunk, offset, length) = (at.chunk, at.offset, at.length);
                parts.push(Part {
                    role,
                    dtype,
                    shape,
                    chunk,
                    offset,
                    length,
                });
            }
            Body::Encoded {
                encoding: encodings[i].clone(),
                parts,
            }
        }
    };
    // Optional trailing field 6: pack-time logical `group_id: uint` (tfs-315, spec §4 & §10).
    let group_id = if fields > 0 {
        fields -= 1;
        let raw = r.uint("a tensor group_id")?;
        let gid = u32::try_from(raw)
            .map_err(|_| super::Error::Invalid(format!("{key}: group_id {raw} exceeds u32::MAX")))?;
        Some(gid)
    } else {
        None
    };
    r.skip(fields, 3)?;
    Ok((
        Tensor {
            key,
            dtype,
            shape,
            body,
        },
        group_id,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Takes a minimal canonical 6-element header CBOR (`0x86 ...`) and appends one trailing
    /// extension element (`0x87 ... <ext>`).
    fn header_with_trailing(ext: &[u8]) -> Vec<u8> {
        let mut base = write(&Header::default()).unwrap();
        assert_eq!(base[0], 0x86, "canonical default header starts with 6-element array");
        base[0] = 0x87;
        base.extend_from_slice(ext);
        base
    }

    #[test]
    fn skip_enforces_spec_section_9_strictly() {
        // Valid trailing extensions per spec §9: uint, nint in [-2^63, -1], text, bytes
        // (including recursively inside arrays/maps), canonical maps, arrays, and booleans.
        let valid_cases: &[(&str, &[u8])] = &[
            ("uint", &[0x18, 42]),
            ("nint -1", &[0x20]),
            ("nint -2^63", &[0x3b, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]),
            ("bool false", &[0xf4]),
            ("bool true", &[0xf5]),
            ("text", &[0x62, b'o', b'k']),
            ("bytes", &[0x43, 1, 2, 3]),
            ("nested array with bytes", &[0x82, 0x42, 0xde, 0xad, 0x61, b'x']),
            ("canonical map with bytes", &[0xa2, 0x61, b'a', 0x41, 0xff, 0x61, b'b', 0xf5]),
        ];
        for (label, ext) in valid_cases {
            let bytes = header_with_trailing(ext);
            assert!(
                read(&bytes).is_ok(),
                "expected valid spec §9 trailing extension {label:?} to be accepted"
            );
        }

        // Forbidden trailing extensions per spec §9: null, undefined, floats, CBOR tags,
        // non-shortest heads, integers < -2^63, and non-canonical maps.
        let forbidden_cases: &[(&str, &[u8])] = &[
            ("null", &[0xf6]),
            ("undefined", &[0xf7]),
            ("half float", &[0xf9, 0x3c, 0x00]),
            ("single float", &[0xfa, 0x3f, 0x80, 0x00, 0x00]),
            ("double float", &[0xfb, 0x3f, 0xf0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
            ("cbor tag 0", &[0xc0, 0x61, b't']),
            ("nested tag in array", &[0x81, 0xc1, 0x01]),
            ("nested null in map", &[0xa1, 0x61, b'k', 0xf6]),
            ("nested float in map", &[0xa1, 0x61, b'k', 0xf9, 0x3c, 0x00]),
            ("non-shortest uint", &[0x18, 0x01]),
            ("nint below -2^63", &[0x3b, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
            ("unordered map keys", &[0xa2, 0x61, b'b', 0x01, 0x61, b'a', 0x02]),
            ("duplicate map keys", &[0xa2, 0x61, b'a', 0x01, 0x61, b'a', 0x02]),
        ];
        for (label, ext) in forbidden_cases {
            let bytes = header_with_trailing(ext);
            assert!(
                read(&bytes).is_err(),
                "expected forbidden spec §9 trailing extension {label:?} to be rejected"
            );
        }
    }

    #[test]
    fn tensor_group_id_roundtrips_deterministically_through_cbor() {
        let chunks = vec![
            ObjectRef { sha256: "a".repeat(64), length: 64 << 20 },
            ObjectRef { sha256: "b".repeat(64), length: 16 << 20 },
        ];
        let mut h = Header::new(
            chunks,
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("cozy", "1", "DiT"),
                tensors: vec![
                    Tensor {
                        key: "block.0.qkv".into(),
                        dtype: Dtype::U8,
                        shape: vec![48 << 20],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 48 << 20 }),
                    },
                    Tensor {
                        key: "block.0.mlp".into(),
                        dtype: Dtype::U8,
                        shape: vec![24 << 20],
                        body: Body::Data(Location { chunk: 0, offset: 48 << 20, length: 24 << 20 }),
                    },
                    Tensor {
                        key: "norm_out.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 1, offset: 8 << 20, length: 4096 }),
                    },
                ],
                ..Default::default()
            }],
            Metadata::new(),
        )
        .unwrap();

        // Untouched header has None for all tensors and roundtrips identically.
        assert_eq!(h.tensor_group_id("transformer", "block.0.qkv"), None);
        let bytes_without = h.to_cbor().unwrap();
        assert_eq!(Header::from_cbor(&bytes_without).unwrap(), h);

        // Assign logical group_id = 7 spanning >64 MiB (72 MiB across chunk 0 + chunk 1).
        h.set_tensor_group_id("transformer", "block.0.qkv", Some(7)).unwrap();
        h.set_tensor_group_id("transformer", "block.0.mlp", Some(7)).unwrap();
        let bytes_with = h.to_cbor().unwrap();
        assert_ne!(bytes_with, bytes_without);
        let parsed = Header::from_cbor(&bytes_with).unwrap();
        assert_eq!(parsed, h);
        assert_eq!(parsed.to_cbor().unwrap(), bytes_with);
        assert_eq!(parsed.tensor_group_id("transformer", "block.0.qkv"), Some(7));
        assert_eq!(parsed.tensor_group_id("transformer", "block.0.mlp"), Some(7));
        assert_eq!(parsed.tensor_group_id("transformer", "norm_out.weight"), None);

        let groups = parsed.logical_groups("transformer");
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].group_id, 7);
        assert_eq!(groups[0].chunks, vec![0, 1]);
        assert_eq!(groups[0].total_bytes, 72 << 20);
    }

    #[test]
    fn v2_header_roundtrips_deterministically_with_open_arches_and_256b_slabs() {
        use crate::format::{GROUP_PINNED_SHARED, GROUP_STAGE_ONLY_BASE, HEADER_FORMAT_V2, SLAB_ALIGN};

        // Chunk 0 (group 0, PinnedShared): two BF16 tensors packed at 0 and 256 (aligned_bytes = 512)
        // Chunk 1 (group 1, StreamedBlock{0}): fp8.rowwise weight (4096 B @ 0) + F32 scale (256 B @ 4096) => 4352 B
        // Chunk 2 (group StageOnly): plain F32 bias (128 B @ 0), padded to 256 B
        let chunks = vec![
            ObjectRef { sha256: "1".repeat(64), length: 512 },
            ObjectRef { sha256: "2".repeat(64), length: 4352 },
            ObjectRef { sha256: "3".repeat(64), length: 256 },
        ];
        let mut dit_cfg = crate::format::Config::new();
        dit_cfg.insert("dim".into(), serde_json::json!(64));
        dit_cfg.insert("num_layers".into(), serde_json::json!(1));

        let dit = ComponentV2 {
            component: Component {
                name: "transformer".into(),
                class: ClassRef::default(),
                config: dit_cfg,
                tensors: vec![
                    Tensor {
                        key: "proj_in.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![8, 8], // 128 bytes
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 128 }),
                    },
                    Tensor {
                        key: "norm_out.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![64], // 128 bytes at 256B intra-slab offset!
                        body: Body::Data(Location { chunk: 0, offset: SLAB_ALIGN, length: 128 }),
                    },
                    Tensor {
                        key: "transformer_blocks.0.attn.to_q.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![64, 64],
                        body: Body::Encoded {
                            encoding: Encoding::fp8_rowwise(),
                            parts: vec![
                                Part {
                                    role: "weight".into(),
                                    dtype: Dtype::F8_E4M3,
                                    shape: vec![64, 64],
                                    chunk: 1,
                                    offset: 0,
                                    length: 4096,
                                },
                                Part {
                                    role: "scale".into(),
                                    dtype: Dtype::F32,
                                    shape: vec![64],
                                    chunk: 1,
                                    offset: 4096,
                                    length: 256,
                                },
                            ],
                        },
                    },
                    Tensor {
                        key: "time_embedder.bias".into(),
                        dtype: Dtype::F32,
                        shape: vec![32], // 128 bytes
                        body: Body::Data(Location { chunk: 2, offset: 0, length: 128 }),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            },
            // Open third-party creator namespace accepted without central registry!
            arch: "alice/my_dit/1".into(),
            groups: BTreeMap::from([
                (GROUP_PINNED_SHARED, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 512 }),
                (1, GroupMeta { kind: GroupKind::StreamedBlock { index: 0 }, aligned_bytes: 4352 }),
                (GROUP_STAGE_ONLY_BASE, GroupMeta { kind: GroupKind::StageOnly, aligned_bytes: 256 }),
            ]),
            tensor_groups: vec![GROUP_PINNED_SHARED, GROUP_PINNED_SHARED, 1, GROUP_STAGE_ONLY_BASE],
        };

        let tokenizer = ComponentV2 {
            component: Component {
                name: "tokenizer".into(),
                class: ClassRef::default(),
                config: crate::format::Config::new(),
                tensors: Vec::new(),
                assets: BTreeMap::from([(
                    "tokenizer.json".into(),
                    ObjectRef { sha256: "9".repeat(64), length: 42 },
                )]),
                config_file: Some("tokenizer_config.json".into()),
            },
            arch: "cozy.tokenizer/1".into(),
            groups: BTreeMap::new(),
            tensor_groups: Vec::new(),
        };

        let mut meta = Metadata::new();
        meta.insert("provenance".into(), Value::Map(BTreeMap::from([
            ("recipe".into(), Value::Str("migrate-v2".into())),
        ])));

        let header = Header::new_v2(chunks, None, vec![dit, tokenizer], meta).unwrap();
        assert!(header.is_v2());
        assert_eq!(header.version(), HeaderVersion::V2);
        assert_eq!(header.format_tag(), HEADER_FORMAT_V2);
        assert_eq!(header.component_arch("transformer"), Some("alice/my_dit/1"));
        assert_eq!(header.component_arch("tokenizer"), Some("cozy.tokenizer/1"));
        assert_eq!(header.tensor_group_id("transformer", "norm_out.weight"), Some(0));
        assert_eq!(
            header.tensor_group_id("transformer", "transformer_blocks.0.attn.to_q.weight"),
            Some(1)
        );
        assert_eq!(
            header.tensor_group_id("transformer", "time_embedder.bias"),
            Some(GROUP_STAGE_ONLY_BASE)
        );

        let bytes_a = header.to_cbor().unwrap();
        let parsed = Header::from_cbor(&bytes_a).unwrap();
        assert_eq!(parsed, header);
        let bytes_b = parsed.to_cbor().unwrap();
        assert_eq!(bytes_a, bytes_b, "cozytensors/2 CBOR must be deterministic");
    }

    #[test]
    fn v2_cbor_rejects_unsorted_groups_and_missing_tensor_group_id() {
        use crate::format::{GROUP_PINNED_SHARED, HEADER_FORMAT_V2};

        let chunk = ObjectRef { sha256: "a".repeat(64), length: 256 };
        // Hand-craft v2 CBOR whose tensor omits field 6 (`group_id`): must be rejected.
        let mut w = Writer(Vec::new());
        w.array(6);
        w.text(HEADER_FORMAT_V2);
        w.array(1);
        w.object(&chunk);
        w.array(0); // encodings
        w.array(0); // pipeline
        w.array(1); // components
        w.array(8);
        w.text("net");
        w.class(&ClassRef::default());
        w.map(&BTreeMap::<String, ConfigValue>::new(), Writer::config).unwrap();
        w.array(1); // tensors
        w.array(5); // MISSING group_id!
        w.text("w");
        w.text("BF16");
        w.shape(&[64]);
        w.uint(0);
        w.location(&Location { chunk: 0, offset: 0, length: 128 });
        w.map(&BTreeMap::<String, ObjectRef>::new(), |w, r| { w.object(r); Ok(()) }).unwrap();
        w.text(CONFIG_FILE);
        w.text("org.example.custom/1");
        w.array(1); // groups
        w.array(3);
        w.uint(u64::from(GROUP_PINNED_SHARED));
        w.array(1);
        w.text("pinned_shared");
        w.uint(256);
        w.map(&Metadata::new(), Writer::value).unwrap();
        let err = read(&w.0).unwrap_err();
        assert!(err.to_string().contains("group_id"), "got: {err}");

        // Hand-craft v2 CBOR with unsorted groups `[1, 0]`: must be rejected for CBOR determinism.
        let mut w2 = Writer(Vec::new());
        w2.array(6);
        w2.text(HEADER_FORMAT_V2);
        w2.array(2);
        w2.object(&chunk);
        w2.object(&ObjectRef { sha256: "b".repeat(64), length: 256 });
        w2.array(0);
        w2.array(0);
        w2.array(1);
        w2.array(8);
        w2.text("net");
        w2.class(&ClassRef::default());
        w2.map(&BTreeMap::<String, ConfigValue>::new(), Writer::config).unwrap();
        w2.array(2);
        w2.array(6);
        w2.text("a");
        w2.text("BF16");
        w2.shape(&[64]);
        w2.uint(0);
        w2.location(&Location { chunk: 0, offset: 0, length: 128 });
        w2.uint(0);
        w2.array(6);
        w2.text("b");
        w2.text("BF16");
        w2.shape(&[64]);
        w2.uint(0);
        w2.location(&Location { chunk: 1, offset: 0, length: 128 });
        w2.uint(1);
        w2.map(&BTreeMap::<String, ObjectRef>::new(), |w, r| { w.object(r); Ok(()) }).unwrap();
        w2.text(CONFIG_FILE);
        w2.text("cozy.birefnet/1");
        w2.array(2);
        // Unsorted: group 1 before group 0
        w2.array(3);
        w2.uint(1);
        w2.array(2);
        w2.text("streamed_block");
        w2.uint(0);
        w2.uint(256);
        w2.array(3);
        w2.uint(0);
        w2.array(1);
        w2.text("pinned_shared");
        w2.uint(256);
        w2.map(&Metadata::new(), Writer::value).unwrap();
        let err = read(&w2.0).unwrap_err();
        assert!(err.to_string().contains("strictly ascending"), "got: {err}");
    }
}
