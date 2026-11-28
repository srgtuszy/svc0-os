//! Zero-copy GGUF v2/v3 parser and `mmap`-backed tensor views.
//!
//! All 2D quantized weight matrices (`Q4_0`, `Q8_0`, `BF16`, `F16`, `F32`) remain
//! directly mapped in the read-only OS page cache (`Arc<Mmap>`) without copying
//! gigabytes of weights onto the anonymous heap (`RssAnon`).

use half::{bf16, f16};
use memmap2::Mmap;
use std::collections::HashMap;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("invalid GGUF header: {0}")]
    InvalidHeader(String),
    #[error("missing GGUF metadata key `{0}`")]
    MissingMetadata(String),
    #[error("missing GGUF tensor `{0}`")]
    MissingTensor(String),
    #[error("invalid tensor `{name}`: {reason}")]
    InvalidTensor { name: String, reason: String },
    #[error("runtime inference error: {0}")]
    Runtime(String),
}

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    BF16,
    Unsupported(u32),
}

impl QuantType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            30 => Self::BF16,
            other => Self::Unsupported(other),
        }
    }

    #[inline]
    pub fn block_elems(self) -> Result<usize> {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => Ok(1),
            Self::Q4_0 | Self::Q8_0 => Ok(32),
            Self::Unsupported(code) => Err(EngineError::InvalidHeader(format!(
                "unsupported GGML tensor dtype code {code}"
            ))),
        }
    }

    #[inline]
    pub fn block_bytes(self) -> Result<usize> {
        match self {
            Self::F32 => Ok(4),
            Self::F16 | Self::BF16 => Ok(2),
            Self::Q4_0 => Ok(18),
            Self::Q8_0 => Ok(34),
            Self::Unsupported(code) => Err(EngineError::InvalidHeader(format!(
                "unsupported GGML tensor dtype code {code}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::BF16 => "BF16",
            Self::Unsupported(_) => "UNSUPPORTED",
        }
    }
}

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    BoolArray(Vec<bool>),
    U32Array(Vec<u32>),
    I32Array(Vec<i32>),
    F32Array(Vec<f32>),
    SkippedArray(usize),
}

impl MetaValue {
    pub fn to_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(v) => Some(v as usize),
            Self::U16(v) => Some(v as usize),
            Self::U32(v) => Some(v as usize),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::I64(v) if v >= 0 => usize::try_from(v as u64).ok(),
            _ => None,
        }
    }

    pub fn to_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn to_bool_vec(&self) -> Option<Vec<bool>> {
        match self {
            Self::BoolArray(v) => Some(v.clone()),
            Self::U32Array(v) => Some(v.iter().map(|&x| x != 0).collect()),
            Self::I32Array(v) => Some(v.iter().map(|&x| x != 0).collect()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorDesc {
    /// Logical shape in row-major order (`[rows, cols]` for 2D weights, `[len]` for 1D vectors).
    pub shape: Vec<usize>,
    pub dtype: QuantType,
    /// Absolute byte offset inside the `Mmap`.
    pub abs_offset: usize,
    pub byte_len: usize,
}

#[derive(Debug)]
pub struct GgufModelFile {
    mmap: Arc<Mmap>,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: HashMap<String, TensorDesc>,
}

struct SliceReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| EngineError::InvalidHeader("header cursor overflow".into()))?;
        if end > self.buf.len() {
            return Err(EngineError::InvalidHeader(format!(
                "unexpected EOF at byte {} (need {end}, len {})",
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    #[inline]
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| EngineError::InvalidHeader("string length overflow".into()))?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| EngineError::InvalidHeader(format!("invalid UTF-8 in GGUF key/str: {e}")))
    }

    fn skip_string(&mut self) -> Result<()> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| EngineError::InvalidHeader("string length overflow".into()))?;
        let _ = self.take(len)?;
        Ok(())
    }

    fn read_meta_value(&mut self, vtype: u32, keep_arrays: bool) -> Result<MetaValue> {
        match vtype {
            0 => Ok(MetaValue::U8(self.read_u8()?)),
            1 => Ok(MetaValue::I8(self.read_u8()? as i8)),
            2 => Ok(MetaValue::U16(self.read_u16()?)),
            3 => Ok(MetaValue::I16(self.read_u16()? as i16)),
            4 => Ok(MetaValue::U32(self.read_u32()?)),
            5 => Ok(MetaValue::I32(self.read_u32()? as i32)),
            6 => Ok(MetaValue::F32(self.read_f32()?)),
            7 => Ok(MetaValue::Bool(self.read_u8()? != 0)),
            8 => Ok(MetaValue::String(self.read_string()?)),
            10 => Ok(MetaValue::U64(self.read_u64()?)),
            11 => Ok(MetaValue::I64(self.read_u64()? as i64)),
            12 => Ok(MetaValue::F64(self.read_f64()?)),
            9 => {
                let elem_ty = self.read_u32()?;
                let len = usize::try_from(self.read_u64()?)
                    .map_err(|_| EngineError::InvalidHeader("array length overflow".into()))?;
                if keep_arrays {
                    match elem_ty {
                        7 => {
                            let bytes = self.take(len)?;
                            return Ok(MetaValue::BoolArray(
                                bytes.iter().map(|&b| b != 0).collect(),
                            ));
                        }
                        4 => {
                            let mut out = Vec::with_capacity(len);
                            for _ in 0..len {
                                out.push(self.read_u32()?);
                            }
                            return Ok(MetaValue::U32Array(out));
                        }
                        5 => {
                            let mut out = Vec::with_capacity(len);
                            for _ in 0..len {
                                out.push(self.read_u32()? as i32);
                            }
                            return Ok(MetaValue::I32Array(out));
                        }
                        6 => {
                            let mut out = Vec::with_capacity(len);
                            for _ in 0..len {
                                out.push(self.read_f32()?);
                            }
                            return Ok(MetaValue::F32Array(out));
                        }
                        _ => {}
                    }
                }
                // Skip large tokenizer arrays (`tokenizer.ggml.tokens`, `merges`, `scores`) in O(1) where fixed-width
                match elem_ty {
                    0 | 1 | 7 => {
                        let _ = self.take(len)?;
                    }
                    2 | 3 => {
                        let _ = self.take(len.saturating_mul(2))?;
                    }
                    4 | 5 | 6 => {
                        let _ = self.take(len.saturating_mul(4))?;
                    }
                    10 | 11 | 12 => {
                        let _ = self.take(len.saturating_mul(8))?;
                    }
                    8 => {
                        for _ in 0..len {
                            self.skip_string()?;
                        }
                    }
                    other => {
                        for _ in 0..len {
                            let _ = self.read_meta_value(other, false)?;
                        }
                    }
                }
                Ok(MetaValue::SkippedArray(len))
            }
            other => Err(EngineError::InvalidHeader(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

impl GgufModelFile {
    pub fn parse(mmap: Arc<Mmap>) -> Result<Self> {
        let mut r = SliceReader::new(&mmap[..]);
        let magic = r.take(4)?;
        if magic != b"GGUF" {
            return Err(EngineError::InvalidHeader(format!(
                "expected magic GGUF, got {magic:?}"
            )));
        }
        let version = r.read_u32()?;
        if !(2..=3).contains(&version) {
            return Err(EngineError::InvalidHeader(format!(
                "unsupported GGUF version {version}"
            )));
        }
        let n_tensors = usize::try_from(r.read_u64()?)
            .map_err(|_| EngineError::InvalidHeader("n_tensors overflow".into()))?;
        let n_kv = usize::try_from(r.read_u64()?)
            .map_err(|_| EngineError::InvalidHeader("n_kv overflow".into()))?;

        let mut metadata = HashMap::with_capacity(n_kv.min(256));
        for _ in 0..n_kv {
            let key = r.read_string()?;
            let vtype = r.read_u32()?;
            let keep_arrays = !key.starts_with("tokenizer.");
            let val = r.read_meta_value(vtype, keep_arrays)?;
            if !matches!(val, MetaValue::SkippedArray(_)) {
                metadata.insert(key, val);
            }
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetaValue::to_usize)
            .unwrap_or(32)
            .max(1);

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = r.read_string()?;
            let n_dims = r.read_u32()? as usize;
            let mut ne = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(r.read_u64()?)
                    .map_err(|_| EngineError::InvalidHeader("tensor dim overflow".into()))?;
                ne.push(d);
            }
            // Reverse GGML's column-first `ne` into standard row-major `[rows, cols]`.
            ne.reverse();
            let dtype = QuantType::from_u32(r.read_u32()?);
            let rel_offset = usize::try_from(r.read_u64()?)
                .map_err(|_| EngineError::InvalidHeader("tensor offset overflow".into()))?;
            raw_tensors.push((name, ne, dtype, rel_offset));
        }

        let data_base = r.pos.div_ceil(alignment) * alignment;
        let mut tensors = HashMap::with_capacity(n_tensors);
        for (name, shape, dtype, rel_offset) in raw_tensors {
            let elems: usize = shape.iter().copied().product();
            let block_elems = dtype.block_elems()?;
            if !elems.is_multiple_of(block_elems) {
                return Err(EngineError::InvalidTensor {
                    name,
                    reason: format!(
                        "element count {elems} is not divisible by block size {block_elems}"
                    ),
                });
            }
            let byte_len = (elems / block_elems) * dtype.block_bytes()?;
            let abs_offset = data_base.checked_add(rel_offset).ok_or_else(|| {
                EngineError::InvalidTensor {
                    name: name.clone(),
                    reason: "byte offset overflow".into(),
                }
            })?;
            let end = abs_offset
                .checked_add(byte_len)
                .ok_or_else(|| EngineError::InvalidTensor {
                    name: name.clone(),
                    reason: "byte end overflow".into(),
                })?;
            if end > mmap.len() {
                return Err(EngineError::InvalidTensor {
                    name,
                    reason: format!("tensor end {end} exceeds file size {}", mmap.len()),
                });
            }
            tensors.insert(
                name,
                TensorDesc {
                    shape,
                    dtype,
                    abs_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            metadata,
            tensors,
        })
    }

    pub fn mmap(&self) -> &Arc<Mmap> {
        &self.mmap
    }

    pub fn meta_usize(&self, key: &str) -> Result<usize> {
        self.metadata
            .get(key)
            .and_then(MetaValue::to_usize)
            .ok_or_else(|| EngineError::MissingMetadata(key.to_string()))
    }

    pub fn meta_f32_any(&self, keys: &[&str]) -> Option<f32> {
        for &k in keys {
            if let Some(v) = self.metadata.get(k).and_then(MetaValue::to_f32) {
                return Some(v);
            }
        }
        None
    }

    pub fn matrix(&self, name: &str) -> Result<MmapMatrix> {
        let desc = self
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        if desc.shape.len() != 2 {
            return Err(EngineError::InvalidTensor {
                name: name.to_string(),
                reason: format!("expected 2D matrix, got {:?}", desc.shape),
            });
        }
        let rows = desc.shape[0];
        let cols = desc.shape[1];
        let block_elems = desc.dtype.block_elems()?;
        if !cols.is_multiple_of(block_elems) {
            return Err(EngineError::InvalidTensor {
                name: name.to_string(),
                reason: format!("cols {cols} not divisible by block size {block_elems}"),
            });
        }
        let row_bytes = (cols / block_elems) * desc.dtype.block_bytes()?;
        Ok(MmapMatrix {
            mmap: self.mmap.clone(),
            abs_offset: desc.abs_offset,
            rows,
            cols,
            row_bytes,
            dtype: desc.dtype,
        })
    }

    pub fn optional_matrix(&self, name: &str) -> Result<Option<MmapMatrix>> {
        if self.tensors.contains_key(name) {
            Ok(Some(self.matrix(name)?))
        } else {
            Ok(None)
        }
    }

    /// Dequantize a small 1D parameter vector (such as `RmsNorm` weights, `rope_freqs`, or
    /// `layer_output_scale`) once into a contiguous `Vec<f32>`.
    pub fn read_1d_f32(&self, name: &str) -> Result<Vec<f32>> {
        let desc = self
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
        let elems: usize = desc.shape.iter().copied().product();
        let raw = &self.mmap[desc.abs_offset..desc.abs_offset + desc.byte_len];
        let mut out = vec![0.0f32; elems];
        dequantize_slice(desc.dtype, raw, &mut out)?;
        Ok(out)
    }

    pub fn optional_1d_f32(&self, name: &str) -> Result<Option<Vec<f32>>> {
        if self.tensors.contains_key(name) {
            Ok(Some(self.read_1d_f32(name)?))
        } else {
            Ok(None)
        }
    }
}

/// Zero-copy 2D weight matrix (`[rows, cols]`) backed directly by read-only `mmap`.
#[derive(Debug, Clone)]
pub struct MmapMatrix {
    mmap: Arc<Mmap>,
    abs_offset: usize,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    dtype: QuantType,
}

impl MmapMatrix {
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn dtype(&self) -> QuantType {
        self.dtype
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap[self.abs_offset..self.abs_offset + self.rows * self.row_bytes]
    }

    #[inline]
    pub fn row_slice(&self, row: usize) -> &[u8] {
        let start = self.abs_offset + row * self.row_bytes;
        &self.mmap[start..start + self.row_bytes]
    }

    #[inline]
    pub fn dequantize_row_into(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        if row >= self.rows {
            return Err(EngineError::Runtime(format!(
                "row index {row} out of bounds for {} rows",
                self.rows
            )));
        }
        dequantize_slice(self.dtype, self.row_slice(row), dst)
    }
}

pub fn dequantize_slice(dtype: QuantType, raw: &[u8], dst: &mut [f32]) -> Result<()> {
    match dtype {
        QuantType::F32 => {
            for (d, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        QuantType::F16 => {
            for (d, chunk) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        QuantType::BF16 => {
            for (d, chunk) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                *d = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        QuantType::Q8_0 => {
            for (b_idx, block) in raw.chunks_exact(34).enumerate() {
                let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                let out = &mut dst[b_idx * 32..(b_idx + 1) * 32];
                for j in 0..32 {
                    out[j] = (block[2 + j] as i8 as f32) * d;
                }
            }
        }
        QuantType::Q4_0 => {
            for (b_idx, block) in raw.chunks_exact(18).enumerate() {
                let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                let out = &mut dst[b_idx * 32..(b_idx + 1) * 32];
                for j in 0..16 {
                    let byte = block[2 + j];
                    let lo = (byte & 0x0F) as i32 - 8;
                    let hi = (byte >> 4) as i32 - 8;
                    out[j] = (lo as f32) * d;
                    out[j + 16] = (hi as f32) * d;
                }
            }
        }
        QuantType::Unsupported(code) => {
            return Err(EngineError::Runtime(format!(
                "cannot dequantize unsupported GGML dtype {code}"
            )));
        }
    }
    Ok(())
}
