"""Minimal GGUF v3 writer used by the tests to build tiny model files."""
import struct

U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
_FMT = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i", F32: "<f",
        BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d"}


def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _val(t, v):
    if t == STRING:
        return _str(v)
    if t == ARRAY:
        et, items = v
        out = struct.pack("<IQ", et, len(items))
        return out + b"".join(_val(et, x) for x in items)
    return struct.pack(_FMT[t], v)


def build_gguf(metadata, tensors, alignment=32, with_data=True):
    """metadata: list of (key, type, value); tensors: list of (name, dims, ggml_type, nbytes).

    Returns the bytes of a valid GGUF v3 file. Tensor data is zero-filled.
    """
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, t, v in metadata:
        out += _str(key) + struct.pack("<I", t) + _val(t, v)
    offset = 0
    offsets = []
    for name, dims, gtype, nbytes in tensors:
        offsets.append(offset)
        out += _str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", gtype, offset)
        offset += (nbytes + alignment - 1) // alignment * alignment
    if with_data:
        pad = (-len(out)) % alignment
        out += b"\0" * pad
        out += b"\0" * offset
    return bytes(out)
