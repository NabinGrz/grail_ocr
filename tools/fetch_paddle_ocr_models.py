#!/usr/bin/env python3
"""Download and verify lightweight mobile PaddleOCR ONNX models for Grail OCR.

Downloads:
  - ch_PP-OCRv5_mobile_det.onnx (~4.8 MB) -> assets/models/paddle_ocr/det.onnx
  - english/rec.onnx (~7.5 MB)            -> assets/models/paddle_ocr/rec.onnx
  - english/dict.txt                      -> assets/models/paddle_ocr/dict.txt

Inspects exact input/output tensor names, dtypes, and shapes directly from the
ONNX protobuf graph (using onnxruntime if installed, or built-in protobuf wire
decoding with zero third-party dependencies) and verifies CTC vocabulary alignment.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import ssl
import struct
import sys
import urllib.request

try:
    import certifi  # type: ignore
except ImportError:
    certifi = None

MODELS = [
    (
        "det.onnx",
        "https://huggingface.co/ogkalu/ppocr-v5-onnx/resolve/main/ch_PP-OCRv5_mobile_det.onnx",
    ),
    (
        "rec.onnx",
        "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx",
    ),
    (
        "dict.txt",
        "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt",
    ),
]

ONNX_ELEM_TYPES = {
    0: "UNDEFINED",
    1: "FLOAT32",
    2: "UINT8",
    3: "INT8",
    4: "UINT16",
    5: "INT16",
    6: "INT32",
    7: "INT64",
    8: "STRING",
    9: "BOOL",
    10: "FLOAT16",
    11: "FLOAT64",
}


def download_file(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip] {dest} already exists ({dest.stat().st_size:,} bytes)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "grail-ocr-fetcher/1.0"})
    ssl_ctx = (
        ssl.create_default_context(cafile=certifi.where())
        if certifi is not None
        else ssl.create_default_context()
    )
    with urllib.request.urlopen(req, timeout=120, context=ssl_ctx) as resp, tmp.open(
        "wb"
    ) as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[ok] Saved {dest} ({dest.stat().st_size:,} bytes / {size_mb:.2f} MB)")


# ---------------------------------------------------------------------------
# Pure-Python ONNX protobuf wire-format inspector (fallback if onnx/ort absent)
# ---------------------------------------------------------------------------

def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _iter_fields(buf: memoryview):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:  # 64-bit
            val = struct.unpack_from("<Q", buf, pos)[0]
            pos += 8
            yield field_num, wire_type, val
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
            yield field_num, wire_type, val
        elif wire_type == 5:  # 32-bit
            val = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            yield field_num, wire_type, val
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _parse_tensor_shape(buf: memoryview) -> list[int | str]:
    dims: list[int | str] = []
    for fnum, wtype, val in _iter_fields(buf):
        if fnum == 1 and wtype == 2:  # TensorShapeProto.dim
            dim_repr: int | str = "?"
            for dfnum, dwtype, dval in _iter_fields(val):
                if dfnum == 1 and dwtype == 0:  # dim_value (int64)
                    # Convert unsigned varint to signed int64 if needed
                    dim_repr = dval if dval < (1 << 63) else dval - (1 << 64)
                elif dfnum == 2 and dwtype == 2:  # dim_param (string)
                    dim_repr = bytes(dval).decode("utf-8", errors="replace")
            dims.append(dim_repr)
    return dims


def _parse_type_proto(buf: memoryview) -> tuple[str, list[int | str]]:
    elem_type = "UNKNOWN"
    shape: list[int | str] = []
    for fnum, wtype, val in _iter_fields(buf):
        if fnum == 1 and wtype == 2:  # TypeProto.tensor_type
            for tfnum, twtype, tval in _iter_fields(val):
                if tfnum == 1 and twtype == 0:
                    elem_type = ONNX_ELEM_TYPES.get(tval, f"TYPE_{tval}")
                elif tfnum == 2 and twtype == 2:
                    shape = _parse_tensor_shape(tval)
    return elem_type, shape


def _parse_value_info(buf: memoryview) -> dict:
    name = ""
    elem_type = "UNKNOWN"
    shape: list[int | str] = []
    for fnum, wtype, val in _iter_fields(buf):
        if fnum == 1 and wtype == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif fnum == 2 and wtype == 2:
            elem_type, shape = _parse_type_proto(val)
    return {"name": name, "dtype": elem_type, "shape": shape}


def _parse_tensor_name(buf: memoryview) -> str:
    for fnum, wtype, val in _iter_fields(buf):
        if fnum == 8 and wtype == 2:  # TensorProto.name
            return bytes(val).decode("utf-8", errors="replace")
    return ""


def inspect_onnx_protobuf(path: Path) -> dict:
    raw = path.read_bytes()
    mv = memoryview(raw)
    inputs: list[dict] = []
    outputs: list[dict] = []
    initializers: set[str] = set()
    ir_version = None

    for fnum, wtype, val in _iter_fields(mv):
        if fnum == 1 and wtype == 0:
            ir_version = val
        elif fnum == 7 and wtype == 2:  # ModelProto.graph
            for gfnum, gwtype, gval in _iter_fields(val):
                if gfnum == 5 and gwtype == 2:  # initializer
                    init_name = _parse_tensor_name(gval)
                    if init_name:
                        initializers.add(init_name)
                elif gfnum == 11 and gwtype == 2:  # input
                    inputs.append(_parse_value_info(gval))
                elif gfnum == 12 and gwtype == 2:  # output
                    outputs.append(_parse_value_info(gval))

    real_inputs = [i for i in inputs if i["name"] not in initializers]
    return {
        "ir_version": ir_version,
        "inputs": real_inputs,
        "outputs": outputs,
    }


def inspect_onnx(path: Path) -> dict:
    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return {
            "backend": f"onnxruntime {ort.__version__}",
            "inputs": [
                {"name": i.name, "dtype": i.type, "shape": list(i.shape)}
                for i in sess.get_inputs()
            ],
            "outputs": [
                {"name": o.name, "dtype": o.type, "shape": list(o.shape)}
                for o in sess.get_outputs()
            ],
        }
    except ImportError:
        info = inspect_onnx_protobuf(path)
        info["backend"] = "pure-python protobuf"
        return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default="assets/models/paddle_ocr",
        help="Destination directory for downloaded models",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = (repo_root / args.out_dir).resolve()

    for filename, url in MODELS:
        download_file(url, out_dir / filename, force=args.force)

    det_path = out_dir / "det.onnx"
    rec_path = out_dir / "rec.onnx"
    dict_path = out_dir / "dict.txt"

    print("\n=== File Sizes ===")
    total_bytes = 0
    for p in (det_path, rec_path, dict_path):
        sz = p.stat().st_size
        total_bytes += sz
        print(f"  {p.name:10s}: {sz:10,d} bytes ({sz / (1024 * 1024):.2f} MB)")
    print(f"  {'TOTAL':10s}: {total_bytes:10,d} bytes ({total_bytes / (1024 * 1024):.2f} MB)")

    print("\n=== det.onnx Tensor Contract ===")
    det_info = inspect_onnx(det_path)
    print(f"  backend: {det_info['backend']}")
    for inp in det_info["inputs"]:
        print(f"  input : name={inp['name']!r}, dtype={inp['dtype']}, shape={inp['shape']}")
    for out in det_info["outputs"]:
        print(f"  output: name={out['name']!r}, dtype={out['dtype']}, shape={out['shape']}")

    print("\n=== rec.onnx Tensor Contract ===")
    rec_info = inspect_onnx(rec_path)
    print(f"  backend: {rec_info['backend']}")
    for inp in rec_info["inputs"]:
        print(f"  input : name={inp['name']!r}, dtype={inp['dtype']}, shape={inp['shape']}")
    for out in rec_info["outputs"]:
        print(f"  output: name={out['name']!r}, dtype={out['dtype']}, shape={out['shape']}")

    raw_lines = dict_path.read_text(encoding="utf-8").splitlines()
    # Keep non-empty lines, preserving single-space lines if present
    tokens = [line for line in raw_lines if line != ""]
    n_tokens = len(tokens)
    print("\n=== dict.txt & CTC Vocabulary Alignment ===")
    print(f"  raw line count       : {len(raw_lines)}")
    print(f"  non-empty token count: {n_tokens} (N)")
    print(f"  first 10 tokens      : {tokens[:10]!r}")
    print(f"  last 10 tokens       : {tokens[-10:]!r}")
    print(f"  contains ' ' token   : {' ' in tokens}")

    rec_out_shape = rec_info["outputs"][0]["shape"] if rec_info["outputs"] else []
    c_classes = rec_out_shape[-1] if rec_out_shape and isinstance(rec_out_shape[-1], int) else None
    print(f"  rec output classes C : {c_classes}")
    if c_classes is not None:
        diff = c_classes - n_tokens
        print(f"  C - N                : {diff}")
        if diff == 1:
            print("  CTC layout           : index 0 = <blank>, indices 1..N = dict.txt[0..N-1] (no extra trailing space)")
        elif diff == 2:
            print("  CTC layout           : index 0 = <blank>, indices 1..N = dict.txt[0..N-1], index N+1 = ' ' (trailing space)")
        else:
            print(f"  WARNING: unexpected C - N = {diff}!", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
