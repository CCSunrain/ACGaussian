from __future__ import annotations

import zlib
from typing import Dict

import numpy as np
import torch

from src.geometry.knn import morton_order


def encode_index_assignment(
    index_assignment: torch.Tensor,
    source_xyz: torch.Tensor,
    *,
    codec_name: str,
    morton_bits: int = 10,
) -> Dict:
    index_assignment = _compact_index_tensor(index_assignment)
    if int(index_assignment.numel()) != int(source_xyz.shape[0]):
        raise ValueError(
            f"index_assignment has {index_assignment.numel()} entries, "
            f"but source_xyz has {source_xyz.shape[0]} points."
        )
    if index_assignment.numel() > 0 and int(index_assignment.min()) < 0:
        raise ValueError("index_assignment contains negative index values.")
    order = morton_order(source_xyz.detach().cpu().float().numpy(), bits=int(morton_bits))
    ordered = np.ascontiguousarray(index_assignment.numpy()[order])
    if str(codec_name) == "morton-zlib":
        return _encode_morton_zlib(ordered, index_assignment, morton_bits=int(morton_bits))
    if str(codec_name) == "morton-rle-zlib":
        return _encode_morton_rle_zlib(ordered.astype(np.int64), morton_bits=int(morton_bits))
    raise ValueError(f"Unsupported index_assignment codec: {codec_name}")


def decode_index_assignment(
    codec: Dict,
    source_xyz: torch.Tensor,
    *,
    expected: int,
) -> torch.Tensor:
    expected = int(expected)
    if int(source_xyz.shape[0]) != expected:
        raise ValueError(f"source_xyz has {source_xyz.shape[0]} points; expected {expected}.")
    name = codec.get("name", "plain")
    if name == "morton-zlib":
        ordered = _decode_morton_zlib(codec, expected=expected)
    elif name == "morton-rle-zlib":
        ordered = _decode_morton_rle_zlib(codec, expected=expected)
    else:
        raise ValueError(f"Unsupported index_assignment codec: {name}")
    if int(ordered.shape[0]) != expected:
        raise ValueError(f"Decoded index_assignment has {ordered.shape[0]} entries; expected {expected}.")

    order = morton_order(source_xyz.detach().cpu().float().numpy(), bits=int(codec.get("morton_bits", 10)))
    decoded = np.empty((expected,), dtype=ordered.dtype)
    decoded[order] = ordered
    return torch.from_numpy(decoded).long()


def _encode_morton_zlib(ordered: np.ndarray, index_assignment: torch.Tensor, *, morton_bits: int) -> Dict:
    raw = np.ascontiguousarray(ordered).tobytes()
    encoded = zlib.compress(raw, level=9)
    return {
        "name": "morton-zlib",
        "dtype": str(index_assignment.numpy().dtype),
        "shape": [int(index_assignment.numel())],
        "morton_bits": int(morton_bits),
        "num_raw_bytes": int(len(raw)),
        "num_encoded_bytes": int(len(encoded)),
        "payload": encoded,
    }


def _decode_morton_zlib(codec: Dict, *, expected: int) -> np.ndarray:
    encoded = codec.get("payload")
    if not isinstance(encoded, (bytes, bytearray)):
        raise ValueError("morton-zlib index codec is missing byte payload.")
    raw = zlib.decompress(encoded)
    dtype = np.dtype(codec.get("dtype", "int16"))
    ordered = np.frombuffer(raw, dtype=dtype).copy()
    shape = codec.get("shape", [int(expected)])
    expected = int(shape[0])
    if ordered.shape[0] != expected:
        raise ValueError(f"Decoded index_assignment has {ordered.shape[0]} entries; expected {expected}.")
    return ordered


def _encode_morton_rle_zlib(ordered: np.ndarray, *, morton_bits: int) -> Dict:
    if ordered.size == 0:
        values = np.empty((0,), dtype=np.uint64)
        lengths = np.empty((0,), dtype=np.uint64)
    else:
        changes = np.concatenate((np.ones((1,), dtype=bool), ordered[1:] != ordered[:-1]))
        starts = np.flatnonzero(changes)
        values = ordered[starts].astype(np.uint64)
        lengths = np.diff(np.concatenate((starts, np.asarray([ordered.shape[0]], dtype=np.int64)))).astype(np.uint64)
    values_raw = _varint_encode(values)
    lengths_raw = _varint_encode(lengths)
    values_payload = zlib.compress(values_raw, level=9)
    lengths_payload = zlib.compress(lengths_raw, level=9)
    return {
        "name": "morton-rle-zlib",
        "shape": [int(ordered.shape[0])],
        "morton_bits": int(morton_bits),
        "num_runs": int(values.shape[0]),
        "num_raw_bytes": int(len(values_raw) + len(lengths_raw)),
        "num_encoded_bytes": int(len(values_payload) + len(lengths_payload)),
        "values_payload": values_payload,
        "lengths_payload": lengths_payload,
    }


def _decode_morton_rle_zlib(codec: Dict, *, expected: int) -> np.ndarray:
    values_payload = codec.get("values_payload")
    lengths_payload = codec.get("lengths_payload")
    if not isinstance(values_payload, (bytes, bytearray)) or not isinstance(lengths_payload, (bytes, bytearray)):
        raise ValueError("morton-rle-zlib index codec is missing byte payloads.")
    num_runs = int(codec.get("num_runs", 0))
    values = _varint_decode(zlib.decompress(values_payload), count=num_runs)
    lengths = _varint_decode(zlib.decompress(lengths_payload), count=num_runs)
    expected = int((codec.get("shape") or [expected])[0])
    if int(lengths.sum(dtype=np.uint64)) != expected:
        raise ValueError("Decoded RLE index lengths do not match expected source count.")
    return np.repeat(values.astype(np.int64), lengths.astype(np.int64)).astype(np.int64, copy=False)


def _varint_encode(values: np.ndarray) -> bytes:
    out = bytearray()
    for value in np.asarray(values, dtype=np.uint64).reshape(-1).tolist():
        value = int(value)
        while value >= 0x80:
            out.append((value & 0x7F) | 0x80)
            value >>= 7
        out.append(value & 0x7F)
    return bytes(out)


def _varint_decode(payload: bytes, *, count: int) -> np.ndarray:
    values = np.empty((int(count),), dtype=np.uint64)
    value = 0
    shift = 0
    index = 0
    for byte in payload:
        value |= int(byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
            continue
        if index >= int(count):
            raise ValueError("Varint payload contains more values than expected.")
        values[index] = value
        index += 1
        value = 0
        shift = 0
    if shift != 0 or index != int(count):
        raise ValueError("Varint payload ended before all values were decoded.")
    return values


def _compact_index_tensor(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach().cpu().long()
    if tensor.numel() == 0:
        return tensor.to(torch.int16)
    min_value = int(tensor.min())
    max_value = int(tensor.max())
    if min_value >= -32768 and max_value <= 32767:
        return tensor.to(torch.int16)
    if min_value >= -2147483648 and max_value <= 2147483647:
        return tensor.to(torch.int32)
    return tensor
