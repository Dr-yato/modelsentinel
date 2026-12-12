"""What was actually checked, and what could not be.

A scanner that stays quiet about a file it could not read is describing its
own blind spot as a clean result. This module closes that gap in two ways:

- ``parse_deep`` unpacks bzip2 and xz streams (bounded) and feeds the content
  back to the native parser, so a compressed pickle is still a pickle.
- ``classify_unknown`` decides what a file with no model magic is. Text,
  images and tokenizer vocabularies are named as such. Anything else is an
  unidentified binary, and the pipeline reports it as unverified.
"""

from __future__ import annotations

import bz2
import lzma
import os
import tempfile
import zlib
from pathlib import Path

from modelsentinel.native import parse_file

# Most bytes one compressed stream may expand to before the unpack stops.
MAX_UNPACK = 256 * 1024 * 1024
MAX_UNPACK_DEPTH = 3
TEXT_PROBE = 32 * 1024 * 1024
CHUNK = 1024 * 1024

class _Inflate:
    """gzip/zlib decoder with the interface of the bz2 and lzma ones."""

    def __init__(self) -> None:
        self._obj = zlib.decompressobj(wbits=47)  # auto-detect gzip or zlib
        self._tail = b""

    @property
    def eof(self) -> bool:
        return self._obj.eof

    @property
    def needs_input(self) -> bool:
        return not self._tail and not self._obj.eof

    @property
    def unused_data(self) -> bytes:
        return self._obj.unused_data

    def decompress(self, data: bytes, max_length: int) -> bytes:
        out = self._obj.decompress(self._tail + data, max_length)
        self._tail = self._obj.unconsumed_tail
        return out


_DECOMPRESSORS = {"bzip2": bz2.BZ2Decompressor, "xz": lzma.LZMADecompressor, "gzip": _Inflate, "zlib": _Inflate}


def _zstd_decompressor():
    try:  # Python 3.14+
        from compression import zstd  # type: ignore

        return zstd.ZstdDecompressor
    except ImportError:
        return None


def _unpack(path: Path, kind: str, dest: Path) -> tuple[bool, str | None]:
    """Decompress ``path`` into ``dest``. Returns (truncated, error)."""
    factory = _DECOMPRESSORS.get(kind) or (_zstd_decompressor() if kind == "zstd" else None)
    if factory is None:
        return False, f"no {kind} decoder available"
    written = 0
    try:
        decoder = factory()
        with path.open("rb") as src, dest.open("wb") as out:
            pending = b""
            while written <= MAX_UNPACK:
                if decoder.eof:
                    # bz2 and xz files may hold several streams back to back,
                    # and the standard readers decode all of them. So do we:
                    # a clean first stream must not hide a second one.
                    pending = decoder.unused_data
                    if not pending:
                        pending = src.read(CHUNK)
                    if not pending.strip(b"\0"):
                        break
                    decoder = factory()
                elif decoder.needs_input:
                    pending = src.read(CHUNK)
                    if not pending:
                        break
                else:
                    pending = b""
                data = decoder.decompress(pending, MAX_UNPACK + 1 - written)
                out.write(data)
                written += len(data)
    except (OSError, EOFError, lzma.LZMAError, zlib.error, ValueError) as exc:
        if written == 0:
            return False, f"{kind} stream could not be decoded: {exc}"
    return written > MAX_UNPACK, None


def parse_deep(path: Path, _depth: int = 0) -> dict:
    """``parse_file`` plus bounded unpacking of what the native parser left opaque.

    - bzip2, xz and zstd streams are unpacked here and their content parsed.
    - gzip and zlib are unpacked natively; when their content is in no model
      format it is unpacked again here only to name it (text, image, binary),
      so a compressed README is not reported as unverified.
    """
    report = parse_file(path)
    kind = str(report.get("format") or "")
    inner_unknown = kind in {"gzip+unknown", "zlib+unknown"}
    if inner_unknown:
        kind = kind.split("+", 1)[0]
    elif kind not in {"bzip2", "xz", "zstd"}:
        return report
    if _depth >= MAX_UNPACK_DEPTH:
        return report
    with tempfile.TemporaryDirectory(prefix="sentinel-unpack-") as tmp:
        body = Path(tmp) / "body"
        truncated, error = _unpack(path, kind, body)
        if error or not body.is_file() or body.stat().st_size == 0:
            if not inner_unknown:
                report.setdefault("warnings", []).append(error or f"{kind} stream is empty")
            return report
        if inner_unknown:
            report["format"] = f"{kind}+{classify_unknown(body)['kind']}"
            return report
        child = parse_deep(body, _depth + 1)
        child["extension"] = ""
        child["extension_mismatch"] = False
        if child.get("format") == "unknown":
            child["format"] = classify_unknown(body)["kind"]
    report["format"] = f"{kind}+{child.get('format')}"
    report["nested"] = [{"member": f"{kind}-body", "report": child}]
    report["warnings"] = [w for w in report.get("warnings") or [] if "was not scanned" not in w]
    if truncated:
        report.setdefault("limits_exceeded", []).append(
            f"{kind} stream expands past {MAX_UNPACK} bytes; only that prefix was scanned (possible decompression bomb)"
        )
    return report


_IMAGE_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM")


def _is_text(data: bytes) -> bool:
    if b"\x00" in data:
        return False
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        # A multi-byte character cut by the probe boundary is still text.
        if exc.start < len(data) - 4:
            return False
        text = data[: exc.start].decode("utf-8", errors="ignore")
    if not text:
        return True
    control = sum(1 for ch in text if ord(ch) < 32 and ch not in "\t\n\r\f\x1b")
    return control <= len(text) // 200


def _is_sentencepiece(path: Path, size: int) -> bool:
    """Structural check of a SentencePiece ModelProto.

    The file is a run of length-delimited protobuf fields, almost all of them
    field 1 (a vocabulary piece: string, float score, optional type). Walking
    the whole top level without a single framing error is not something
    arbitrary binary data survives.
    """
    if size > 64 * 1024 * 1024:
        return False
    data = path.read_bytes()
    pos, pieces, fields = 0, 0, 0
    while pos < len(data):
        tag = data[pos]
        if tag & 0x07 != 2 or tag >> 3 not in {1, 2, 3, 4, 5}:
            return False
        pos += 1
        length, shift = 0, 0
        while True:
            if pos >= len(data) or shift > 28:
                return False
            byte = data[pos]
            pos += 1
            length |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                break
        if pos + length > len(data):
            return False
        if tag >> 3 == 1:
            if length < 2 or data[pos] != 0x0A:
                return False
            pieces += 1
        pos += length
        fields += 1
    return pieces >= 16 and pieces >= fields - 8


def _is_msgpack_tree(path: Path, size: int, max_nodes: int = 2_000_000) -> bool:
    """True when the whole file is exactly one MessagePack map.

    Flax checkpoints (``flax_model.msgpack``) are nested maps of names to array
    records. MessagePack holds data only, and a walk that consumes every byte
    with correct framing is strong evidence of the format.
    """
    import mmap
    import struct

    if size < 16:
        return False
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        first = data[0]
        if not (0x80 <= first <= 0x8F or first in (0xDE, 0xDF)):
            return False
        pos, pending, nodes, payload = 0, 1, 0, 0
        try:
            while pending:
                nodes += 1
                if nodes > max_nodes:
                    return False
                b = data[pos]
                pos += 1
                pending -= 1
                if b <= 0x7F or b >= 0xE0 or b in (0xC0, 0xC2, 0xC3):
                    continue
                if 0x80 <= b <= 0x8F:
                    pending += 2 * (b & 0x0F)
                elif 0x90 <= b <= 0x9F:
                    pending += b & 0x0F
                elif 0xA0 <= b <= 0xBF:
                    pos += b & 0x1F
                elif b in (0xC4, 0xD9):
                    n = data[pos]; pos += 1 + n; payload += n
                elif b in (0xC5, 0xDA):
                    n = struct.unpack_from(">H", data, pos)[0]; pos += 2 + n; payload += n
                elif b in (0xC6, 0xDB):
                    n = struct.unpack_from(">I", data, pos)[0]; pos += 4 + n; payload += n
                elif b in (0xC7, 0xC8, 0xC9):
                    width = {0xC7: 1, 0xC8: 2, 0xC9: 4}[b]
                    n = int.from_bytes(data[pos:pos + width], "big"); pos += width + 1 + n; payload += n
                elif b in (0xCA, 0xCE, 0xD2):
                    pos += 4
                elif b in (0xCB, 0xCF, 0xD3):
                    pos += 8
                elif b in (0xCC, 0xD0):
                    pos += 1
                elif b in (0xCD, 0xD1):
                    pos += 2
                elif 0xD4 <= b <= 0xD8:
                    pos += 1 + (1 << (b - 0xD4))
                elif b == 0xDC:
                    pending += struct.unpack_from(">H", data, pos)[0]; pos += 2
                elif b == 0xDD:
                    pending += struct.unpack_from(">I", data, pos)[0]; pos += 4
                elif b == 0xDE:
                    pending += 2 * struct.unpack_from(">H", data, pos)[0]; pos += 2
                elif b == 0xDF:
                    pending += 2 * struct.unpack_from(">I", data, pos)[0]; pos += 4
                else:  # 0xC1 is never used
                    return False
                if pos > size:
                    return False
        except (IndexError, struct.error):
            return False
        return pos == size and payload >= size // 2


def classify_unknown(path: Path) -> dict:
    """Name a file the model parser did not recognise.

    Returns ``{"kind": ..., "verified": bool}``. ``verified`` is False only for
    ``binary``: content with no recognised structure, which nothing here can
    vouch for.
    """
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            head = handle.read(min(size, TEXT_PROBE))
            tail = b""
            if size > TEXT_PROBE:
                handle.seek(max(TEXT_PROBE, size - CHUNK))
                tail = handle.read(CHUNK)
    except OSError:
        return {"kind": "unreadable", "verified": False}
    if size == 0:
        return {"kind": "empty", "verified": True}
    if any(head.startswith(magic) for magic in _IMAGE_MAGIC) or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
        return {"kind": "image", "verified": True}
    if head.startswith(b"%PDF-"):
        return {"kind": "pdf", "verified": True}
    if head[4:8] == b"TFL3":
        return {"kind": "tflite", "verified": True}
    if _is_text(head) and (not tail or _is_text(tail)):
        return {"kind": "text", "verified": True}
    from modelsentinel import tfscan

    graph = tfscan.inspect(path)
    if graph is not None:
        return {"kind": graph["kind"], "verified": True, "tf": graph}
    if head[:1] == b"\x0a" and _is_sentencepiece(path, size):
        return {"kind": "sentencepiece", "verified": True}
    if _is_msgpack_tree(path, size):
        return {"kind": "msgpack", "verified": True}
    return {"kind": "binary", "verified": False}


def is_partial(report: dict) -> bool:
    """True when any part of the file (or a member) was cut off by a limit or left unread."""
    if report.get("limits_exceeded") or report.get("unscanned") or report.get("error"):
        return True
    return any(is_partial(item.get("report") or {}) for item in report.get("nested") or [])


def home_relative(path: str) -> str:
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path.startswith(home + os.sep) else path
