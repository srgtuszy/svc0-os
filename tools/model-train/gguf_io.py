#!/usr/bin/env python3
"""Pure-Python + NumPy GGUF v3 reader, Q8_0/Q4_0/BF16/F16 codec, and writer.

Matches `crates/gguf-engine/src/gguf.rs` and `crates/gguf-engine/src/simd.rs` bit-for-bit:
  - GGML dimensions `ne = [cols, rows]` correspond to `rows` contiguous rows of `cols` elements.
  - `Q8_0` blocks are 34 bytes (`f16` scale + 32 signed `int8` values).
  - `Q4_0` blocks are 18 bytes (`f16` scale + 16 nibble-packed unsigned `[0..15] - 8` bytes).
  - `RmsNorm` 1D `F32` weights in GGUF already include the `+ 1.0` offset (`rms_norm(x) * w`).
"""

from __future__ import annotations

from dataclasses import dataclass
import mmap
import pathlib
import struct
from typing import Any

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGML tensor type codes (`crates/gguf-engine/src/gguf.rs`)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

# GGUF metadata value type codes
META_U8 = 0
META_I8 = 1
META_U16 = 2
META_I16 = 3
META_U32 = 4
META_I32 = 5
META_F32 = 6
META_BOOL = 7
META_STRING = 8
META_ARRAY = 9
META_U64 = 10
META_I64 = 11
META_F64 = 12


@dataclass
class MetaEntry:
    vtype: int
    value: Any
    elem_type: int | None = None


@dataclass
class TensorInfo:
    name: str
    dims_ggml: tuple[int, ...]  # GGML order: `[cols]` for 1D, `[cols, rows]` for 2D
    ggml_type: int
    rel_offset: int
    abs_offset: int = 0
    byte_len: int = 0


def ggml_byte_len(dims_ggml: tuple[int, ...], ggml_type: int) -> int:
    n_elems = 1
    for d in dims_ggml:
        n_elems *= d
    if ggml_type == GGML_TYPE_F32:
        return n_elems * 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return n_elems * 2
    if ggml_type == GGML_TYPE_Q8_0:
        assert n_elems % 32 == 0
        return (n_elems // 32) * 34
    if ggml_type == GGML_TYPE_Q4_0:
        assert n_elems % 32 == 0
        return (n_elems // 32) * 18
    raise ValueError(f"Unsupported ggml_type={ggml_type}")


def align_up(offset: int, alignment: int = GGUF_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


class GgufReader:
    """Zero-copy memory-mapped GGUF v2/v3 reader."""

    def __init__(self, path: pathlib.Path | str) -> None:
        self.path = pathlib.Path(path)
        self._file = self.path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._pos = 0
        self.metadata: dict[str, MetaEntry] = {}
        self.tensors: dict[str, TensorInfo] = {}
        self.tensor_data_offset: int = 0
        self._parse_header()

    def close(self) -> None:
        self._mm.close()
        self._file.close()

    def __enter__(self) -> "GgufReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _read(self, n: int) -> bytes:
        b = self._mm[self._pos : self._pos + n]
        self._pos += n
        return b

    def _r_str(self) -> str:
        (ln,) = struct.unpack_from("<Q", self._mm, self._pos)
        self._pos += 8
        s = self._mm[self._pos : self._pos + ln].decode("utf-8")
        self._pos += ln
        return s

    def _r_scalar(self, vtype: int) -> Any:
        if vtype == META_U8:
            v = struct.unpack_from("<B", self._mm, self._pos)[0]
            self._pos += 1
            return v
        if vtype == META_I8:
            v = struct.unpack_from("<b", self._mm, self._pos)[0]
            self._pos += 1
            return v
        if vtype == META_U16:
            v = struct.unpack_from("<H", self._mm, self._pos)[0]
            self._pos += 2
            return v
        if vtype == META_I16:
            v = struct.unpack_from("<h", self._mm, self._pos)[0]
            self._pos += 2
            return v
        if vtype == META_U32:
            v = struct.unpack_from("<I", self._mm, self._pos)[0]
            self._pos += 4
            return v
        if vtype == META_I32:
            v = struct.unpack_from("<i", self._mm, self._pos)[0]
            self._pos += 4
            return v
        if vtype == META_F32:
            v = struct.unpack_from("<f", self._mm, self._pos)[0]
            self._pos += 4
            return float(v)
        if vtype == META_BOOL:
            v = struct.unpack_from("<?", self._mm, self._pos)[0]
            self._pos += 1
            return bool(v)
        if vtype == META_STRING:
            return self._r_str()
        if vtype == META_U64:
            v = struct.unpack_from("<Q", self._mm, self._pos)[0]
            self._pos += 8
            return v
        if vtype == META_I64:
            v = struct.unpack_from("<q", self._mm, self._pos)[0]
            self._pos += 8
            return v
        if vtype == META_F64:
            v = struct.unpack_from("<d", self._mm, self._pos)[0]
            self._pos += 8
            return float(v)
        raise ValueError(f"Unsupported GGUF metadata scalar vtype={vtype}")

    def _r_entry(self) -> MetaEntry:
        (vtype,) = struct.unpack_from("<I", self._mm, self._pos)
        self._pos += 4
        if vtype == META_ARRAY:
            elem_t, alen = struct.unpack_from("<IQ", self._mm, self._pos)
            self._pos += 12
            if elem_t == META_F32:
                arr = np.frombuffer(self._mm, dtype="<f4", count=alen, offset=self._pos).tolist()
                self._pos += alen * 4
                return MetaEntry(META_ARRAY, arr, elem_t)
            if elem_t == META_I32:
                arr = np.frombuffer(self._mm, dtype="<i4", count=alen, offset=self._pos).tolist()
                self._pos += alen * 4
                return MetaEntry(META_ARRAY, arr, elem_t)
            if elem_t == META_U32:
                arr = np.frombuffer(self._mm, dtype="<u4", count=alen, offset=self._pos).tolist()
                self._pos += alen * 4
                return MetaEntry(META_ARRAY, arr, elem_t)
            vals = [self._r_scalar(elem_t) for _ in range(alen)]
            return MetaEntry(META_ARRAY, vals, elem_t)
        return MetaEntry(vtype, self._r_scalar(vtype))

    def _parse_header(self) -> None:
        magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", self._mm, 0)
        if magic != GGUF_MAGIC or ver not in (2, 3):
            raise ValueError(f"Invalid GGUF header magic={magic!r} ver={ver}")
        self._pos = 24
        for _ in range(n_kv):
            key = self._r_str()
            self.metadata[key] = self._r_entry()

        raw_tensors: list[TensorInfo] = []
        for _ in range(n_tensors):
            name = self._r_str()
            (n_dims,) = struct.unpack_from("<I", self._mm, self._pos)
            self._pos += 4
            dims = struct.unpack_from(f"<{n_dims}Q", self._mm, self._pos)
            self._pos += 8 * n_dims
            ggml_t, rel_off = struct.unpack_from("<IQ", self._mm, self._pos)
            self._pos += 12
            raw_tensors.append(TensorInfo(name=name, dims_ggml=dims, ggml_type=ggml_t, rel_offset=rel_off))

        alignment = int(self.metadata.get("general.alignment", MetaEntry(META_U32, GGUF_ALIGNMENT)).value)
        self.tensor_data_offset = align_up(self._pos, alignment)
        for ti in raw_tensors:
            ti.abs_offset = self.tensor_data_offset + ti.rel_offset
            ti.byte_len = ggml_byte_len(ti.dims_ggml, ti.ggml_type)
            self.tensors[ti.name] = ti

    def raw_tensor_bytes(self, name: str) -> memoryview:
        ti = self.tensors[name]
        return memoryview(self._mm)[ti.abs_offset : ti.abs_offset + ti.byte_len]

    def dequantize_f32(self, name: str) -> np.ndarray:
        """Return tensor in PyTorch/NumPy row-major shape (`[rows, cols]` for 2D, `[cols]` for 1D)."""
        ti = self.tensors[name]
        buf = self.raw_tensor_bytes(name)
        np_shape = tuple(reversed(ti.dims_ggml))

        if ti.ggml_type == GGML_TYPE_F32:
            return np.frombuffer(buf, dtype="<f4").reshape(np_shape).copy()
        if ti.ggml_type == GGML_TYPE_F16:
            return np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(np_shape)
        if ti.ggml_type == GGML_TYPE_BF16:
            u16 = np.frombuffer(buf, dtype="<u2")
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32).reshape(np_shape).copy()
        if ti.ggml_type == GGML_TYPE_Q8_0:
            n_blocks = ti.byte_len // 34
            raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_blocks, 34)
            scales = raw[:, :2].copy().view("<f2").astype(np.float32)  # [n_blocks, 1]
            qs = raw[:, 2:].view(np.int8).astype(np.float32)  # [n_blocks, 32]
            return (qs * scales).reshape(np_shape)
        if ti.ggml_type == GGML_TYPE_Q4_0:
            n_blocks = ti.byte_len // 18
            raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_blocks, 18)
            scales = raw[:, :2].copy().view("<f2").astype(np.float32)
            nibbles = raw[:, 2:]
            lo = (nibbles & 0x0F).astype(np.float32) - 8.0
            hi = (nibbles >> 4).astype(np.float32) - 8.0
            joined = np.concatenate([lo, hi], axis=1)
            return (joined * scales).reshape(np_shape)
        raise ValueError(f"Unsupported dequantize type {ti.ggml_type} for {name}")


def quantize_q8_0(arr_f32: np.ndarray) -> bytes:
    """Quantize a contiguous float32 array (`size % 32 == 0`) into exact 34-byte GGML `Q8_0` blocks."""
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)  # [N, 1]
    d_raw = amax / 127.0
    inv_d = np.where(d_raw > 0.0, 1.0 / np.where(d_raw > 0.0, d_raw, 1.0), 0.0)
    qs = np.clip(np.rint(flat * inv_d), -127.0, 127.0).astype(np.int8)
    d_f16 = d_raw.astype("<f2")
    out = np.empty((flat.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q4_0(arr_f32: np.ndarray) -> bytes:
    """Quantize a contiguous float32 array (`size % 32 == 0`) into 18-byte GGML `Q4_0` blocks."""
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 32)
    idx_max = np.argmax(np.abs(flat), axis=1, keepdims=True)
    max_signed = np.take_along_axis(flat, idx_max, axis=1)
    d_raw = max_signed / -8.0
    inv_d = np.where(d_raw != 0.0, 1.0 / np.where(d_raw != 0.0, d_raw, 1.0), 0.0)
    xi = np.clip(np.trunc(flat * inv_d + 8.5), 0.0, 15.0).astype(np.uint8)
    lo = xi[:, :16]
    hi = xi[:, 16:]
    packed = lo | (hi << 4)
    d_f16 = d_raw.astype("<f2")
    out = np.empty((flat.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8)
    out[:, 2:] = packed
    return out.tobytes()


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_scalar(vtype: int, val: Any) -> bytes:
    if vtype == META_U8:
        return struct.pack("<B", int(val))
    if vtype == META_I8:
        return struct.pack("<b", int(val))
    if vtype == META_U16:
        return struct.pack("<H", int(val))
    if vtype == META_I16:
        return struct.pack("<h", int(val))
    if vtype == META_U32:
        return struct.pack("<I", int(val))
    if vtype == META_I32:
        return struct.pack("<i", int(val))
    if vtype == META_F32:
        return struct.pack("<f", float(val))
    if vtype == META_BOOL:
        return struct.pack("<?", bool(val))
    if vtype == META_STRING:
        return _pack_str(str(val))
    if vtype == META_U64:
        return struct.pack("<Q", int(val))
    if vtype == META_I64:
        return struct.pack("<q", int(val))
    if vtype == META_F64:
        return struct.pack("<d", float(val))
    raise ValueError(f"Unsupported GGUF scalar vtype={vtype}")


def write_gguf_v3(
    out_path: pathlib.Path | str,
    metadata: dict[str, MetaEntry],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
) -> None:
    """Write a canonical 32-byte-aligned GGUF v3 file.

    Each item in `tensors` is `(name, dims_ggml, ggml_type, raw_bytes)`.
    """
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".gguf.part")

    with tmp.open("wb") as f:
        f.write(struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(metadata)))
        for key, entry in metadata.items():
            f.write(_pack_str(key))
            f.write(struct.pack("<I", entry.vtype))
            if entry.vtype == META_ARRAY:
                assert entry.elem_type is not None
                vals = entry.value
                f.write(struct.pack("<IQ", entry.elem_type, len(vals)))
                if entry.elem_type == META_F32:
                    f.write(np.asarray(vals, dtype="<f4").tobytes())
                elif entry.elem_type == META_I32:
                    f.write(np.asarray(vals, dtype="<i4").tobytes())
                elif entry.elem_type == META_U32:
                    f.write(np.asarray(vals, dtype="<u4").tobytes())
                else:
                    for item in vals:
                        f.write(_pack_scalar(entry.elem_type, item))
            else:
                f.write(_pack_scalar(entry.vtype, entry.value))

        rel_offset = 0
        expected_offsets: list[int] = []
        for name, dims_ggml, ggml_t, raw_bytes in tensors:
            expected_len = ggml_byte_len(dims_ggml, ggml_t)
            if len(raw_bytes) != expected_len:
                raise ValueError(
                    f"Tensor {name} byte_len {len(raw_bytes)} != expected {expected_len} for dims={dims_ggml}"
                )
            rel_offset = align_up(rel_offset, GGUF_ALIGNMENT)
            expected_offsets.append(rel_offset)
            f.write(_pack_str(name))
            f.write(struct.pack("<I", len(dims_ggml)))
            f.write(struct.pack(f"<{len(dims_ggml)}Q", *dims_ggml))
            f.write(struct.pack("<IQ", ggml_t, rel_offset))
            rel_offset += len(raw_bytes)

        data_start = align_up(f.tell(), GGUF_ALIGNMENT)
        if f.tell() < data_start:
            f.write(b"\x00" * (data_start - f.tell()))

        for (_, _, _, raw_bytes), exp_rel in zip(tensors, expected_offsets, strict=True):
            target_pos = data_start + exp_rel
            cur_pos = f.tell()
            if cur_pos < target_pos:
                f.write(b"\x00" * (target_pos - cur_pos))
            assert f.tell() == target_pos
            f.write(raw_bytes)

    tmp.replace(out)
