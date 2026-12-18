//! Minimal, dependency-free ONNX (protobuf) reader for *initializer tensors only*.
//!
//! The System-1 graph (`GRUFiLMPolicy`) is re-implemented natively in `s1_gru.rs`, so all the
//! runtime needs from an exported `.onnx` file is its named float weights plus a few
//! `metadata_props`. This keeps the game free of ONNX Runtime / C++ deps while letting it
//! hot-swap `s1_winner_v2.onnx` / `s1_winner_v3.onnx` directly. A tiny writer is included so
//! tests (and tools) can build synthetic checkpoints.

use std::collections::HashMap;
use std::path::Path;

const ONNX_FLOAT: u64 = 1;

#[derive(Debug, Clone, PartialEq)]
pub struct OnnxTensor {
    pub dims: Vec<i64>,
    pub data: Vec<f32>,
}

impl OnnxTensor {
    pub fn numel(&self) -> usize {
        self.dims.iter().map(|&d| d.max(0) as usize).product::<usize>().max(if self.dims.is_empty() { 1 } else { 0 })
    }
}

#[derive(Debug, Clone, Default)]
pub struct OnnxWeights {
    pub tensors: HashMap<String, OnnxTensor>,
    pub metadata: HashMap<String, String>,
    pub producer: String,
}

impl OnnxWeights {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read onnx {}: {e}", path.display()))?;
        Self::parse(&bytes).map_err(|e| format!("parse onnx {}: {e}", path.display()))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut out = OnnxWeights::default();
        let mut r = PbReader::new(bytes);
        while let Some((field, wt)) = r.next_key()? {
            match (field, wt) {
                (2, 2) => out.producer = String::from_utf8_lossy(r.bytes()?).into_owned(),
                (7, 2) => parse_graph(r.bytes()?, &mut out)?,
                (14, 2) => {
                    let (k, v) = parse_string_pair(r.bytes()?)?;
                    out.metadata.insert(k, v);
                }
                _ => r.skip(wt)?,
            }
        }
        Ok(out)
    }

    /// Tensor by exact name, or by `model.`-prefixed / unprefixed alias.
    pub fn get(&self, name: &str) -> Option<&OnnxTensor> {
        self.tensors
            .get(name)
            .or_else(|| self.tensors.get(name.strip_prefix("model.").unwrap_or(name)))
            .or_else(|| self.tensors.get(&format!("model.{name}")))
    }

    pub fn require(&self, name: &str) -> Result<&OnnxTensor, String> {
        self.get(name).ok_or_else(|| format!("onnx initializer {name} missing"))
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.trim().parse::<f32>().ok())
    }
}

fn parse_graph(buf: &[u8], out: &mut OnnxWeights) -> Result<(), String> {
    let mut r = PbReader::new(buf);
    while let Some((field, wt)) = r.next_key()? {
        if field == 5 && wt == 2 {
            if let Some((name, t)) = parse_tensor(r.bytes()?)? {
                out.tensors.insert(name, t);
            }
        } else {
            r.skip(wt)?;
        }
    }
    Ok(())
}

fn parse_tensor(buf: &[u8]) -> Result<Option<(String, OnnxTensor)>, String> {
    let mut r = PbReader::new(buf);
    let mut dims = Vec::new();
    let mut dtype = 0u64;
    let mut name = String::new();
    let mut raw: Option<&[u8]> = None;
    let mut floats: Vec<f32> = Vec::new();
    while let Some((field, wt)) = r.next_key()? {
        match (field, wt) {
            (1, 0) => dims.push(r.varint()? as i64),
            (1, 2) => {
                let mut pr = PbReader::new(r.bytes()?);
                while !pr.eof() {
                    dims.push(pr.varint()? as i64);
                }
            }
            (2, 0) => dtype = r.varint()?,
            (4, 2) => {
                for c in r.bytes()?.as_chunks::<4>().0 {
                    floats.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            (4, 5) => floats.push(f32::from_bits(r.fixed32()?)),
            (8, 2) => name = String::from_utf8_lossy(r.bytes()?).into_owned(),
            (9, 2) => raw = Some(r.bytes()?),
            _ => r.skip(wt)?,
        }
    }
    if dtype != ONNX_FLOAT || name.is_empty() {
        return Ok(None);
    }
    let data = if let Some(rb) = raw {
        if rb.len() % 4 != 0 {
            return Err(format!("tensor {name}: raw_data not a multiple of 4"));
        }
        rb.as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    } else {
        floats
    };
    let t = OnnxTensor { dims, data };
    if t.numel() != t.data.len() {
        return Err(format!("tensor {name}: dims {:?} vs {} values", t.dims, t.data.len()));
    }
    Ok(Some((name, t)))
}

fn parse_string_pair(buf: &[u8]) -> Result<(String, String), String> {
    let mut r = PbReader::new(buf);
    let mut k = String::new();
    let mut v = String::new();
    while let Some((field, wt)) = r.next_key()? {
        match (field, wt) {
            (1, 2) => k = String::from_utf8_lossy(r.bytes()?).into_owned(),
            (2, 2) => v = String::from_utf8_lossy(r.bytes()?).into_owned(),
            _ => r.skip(wt)?,
        }
    }
    Ok((k, v))
}

struct PbReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PbReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn varint(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = *self.buf.get(self.pos).ok_or("truncated varint")?;
            self.pos += 1;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("varint overflow".into())
    }

    fn next_key(&mut self) -> Result<Option<(u64, u8)>, String> {
        if self.eof() {
            return Ok(None);
        }
        let k = self.varint()?;
        Ok(Some((k >> 3, (k & 7) as u8)))
    }

    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = self.varint()? as usize;
        let end = self.pos.checked_add(n).ok_or("length overflow")?;
        let s = self.buf.get(self.pos..end).ok_or("truncated bytes field")?;
        self.pos = end;
        Ok(s)
    }

    fn fixed32(&mut self) -> Result<u32, String> {
        let s = self.buf.get(self.pos..self.pos + 4).ok_or("truncated fixed32")?;
        self.pos += 4;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn skip(&mut self, wt: u8) -> Result<(), String> {
        match wt {
            0 => {
                self.varint()?;
            }
            1 => self.pos += 8,
            2 => {
                self.bytes()?;
            }
            5 => self.pos += 4,
            other => return Err(format!("unsupported wire type {other}")),
        }
        if self.pos > self.buf.len() {
            return Err("truncated field".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Writer (initializers + metadata only; enough for the Rust loader and for test fixtures)
// ---------------------------------------------------------------------------------------------

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn put_bytes(out: &mut Vec<u8>, field: u64, payload: &[u8]) {
    put_varint(out, (field << 3) | 2);
    put_varint(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

/// Serialise `(name, dims, data)` initializers + string metadata into an ONNX `ModelProto`.
pub fn write_onnx_weights(tensors: &[(String, Vec<i64>, Vec<f32>)], metadata: &[(String, String)]) -> Vec<u8> {
    let mut graph = Vec::new();
    put_bytes(&mut graph, 2, b"npc_bench_s1_weights");
    for (name, dims, data) in tensors {
        let mut t = Vec::new();
        for &d in dims {
            put_varint(&mut t, 1 << 3);
            put_varint(&mut t, d as u64);
        }
        put_varint(&mut t, 2 << 3);
        put_varint(&mut t, ONNX_FLOAT);
        put_bytes(&mut t, 8, name.as_bytes());
        let mut raw = Vec::with_capacity(data.len() * 4);
        for v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        put_bytes(&mut t, 9, &raw);
        put_bytes(&mut graph, 5, &t);
    }
    let mut model = Vec::new();
    put_varint(&mut model, 1 << 3);
    put_varint(&mut model, 8); // ir_version
    put_bytes(&mut model, 2, b"npc-bench-rust");
    put_bytes(&mut model, 7, &graph);
    for (k, v) in metadata {
        let mut kv = Vec::new();
        put_bytes(&mut kv, 1, k.as_bytes());
        put_bytes(&mut kv, 2, v.as_bytes());
        put_bytes(&mut model, 14, &kv);
    }
    model
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_writer_reader() {
        let bytes = write_onnx_weights(
            &[
                ("model.a".into(), vec![2, 3], (0..6).map(|i| i as f32 * 0.5).collect()),
                ("model.b".into(), vec![1], vec![-7.25]),
            ],
            &[("interrupt_threshold".into(), "0.9".into())],
        );
        let w = OnnxWeights::parse(&bytes).unwrap();
        assert_eq!(w.require("model.a").unwrap().dims, vec![2, 3]);
        assert_eq!(w.require("a").unwrap().data[5], 2.5);
        assert_eq!(w.require("model.b").unwrap().data, vec![-7.25]);
        assert_eq!(w.meta_f32("interrupt_threshold"), Some(0.9));
        assert!(OnnxWeights::parse(&bytes[..bytes.len() - 3]).is_err());
    }
}
