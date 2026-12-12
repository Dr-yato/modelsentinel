"""Compare a model with a reference copy, tensor by tensor.

Most open models are downloaded as somebody's re-upload. If you have the
publisher's file, the question "is this copy the same model?" has an exact
answer, and it needs no model to be loaded: hash every tensor in both files
and compare.

- Every tensor identical: the copy is the reference, whatever the file name,
  and inherits whatever trust you place in the original.
- A few tensors differ: someone edited the weights. That is what an implanted
  backdoor looks like (a patched embedding row, a few edited layers), and the
  report says which tensors and how much of each changed.
- Most tensors differ: a different fine-tune or quantization. Not comparable
  this way; the behavior test is the tool for that.

Reads safetensors and GGUF. Only headers are parsed; tensor bytes are hashed
in a stream. A quantized copy cannot be compared with a full-precision
original: every tensor differs by construction.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

CHUNK = 8 * 1024 * 1024
BLOCK = 4096
MAX_HEADER = 512 * 1024 * 1024
LAYER = re.compile(r"(?:^|[._])(?:blk|layers?|h|blocks?|layer_\d+|encoder\.layer|decoder\.layer)[._](\d+)(?:[._]|$)")
GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class NotATensorFile(ValueError):
    pass


def _read(handle, count: int) -> bytes:
    data = handle.read(count)
    if len(data) != count:
        raise NotATensorFile("file ends inside its header")
    return data


def read_safetensors(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", _read(handle, 8))
        if length > min(size - 8, MAX_HEADER):
            raise NotATensorFile("not a safetensors header")
        try:
            header = json.loads(_read(handle, length))
        except (ValueError, UnicodeDecodeError) as exc:
            raise NotATensorFile("not a safetensors header") from exc
    if not isinstance(header, dict):
        raise NotATensorFile("not a safetensors header")
    base = 8 + length
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__" or not isinstance(info, dict):
            continue
        begin, end = info["data_offsets"]
        if not 0 <= begin <= end <= size - base:
            raise NotATensorFile(f"tensor {name} lies outside the file")
        tensors[name] = {"file": str(path), "offset": base + begin, "size": end - begin,
                         "dtype": str(info.get("dtype")), "shape": list(info.get("shape") or [])}
    metadata = header.get("__metadata__") or {}
    return {"format": "safetensors", "tensors": tensors,
            "metadata": {str(key): _digest(str(value).encode()) for key, value in metadata.items()}}


def _gguf_string(handle) -> bytes:
    (length,) = struct.unpack("<Q", _read(handle, 8))
    if length > MAX_HEADER:
        raise NotATensorFile("GGUF string is too long")
    return _read(handle, length)


def _gguf_value(handle, kind: int, digest, depth: int = 0):
    """Read one metadata value, feeding its bytes to ``digest``. Returns small scalars and strings."""
    if kind in GGUF_SCALAR:
        raw = _read(handle, struct.calcsize(GGUF_SCALAR[kind]))
        digest.update(raw)
        return struct.unpack(GGUF_SCALAR[kind], raw)[0]
    if kind == 8:
        raw = _gguf_string(handle)
        digest.update(struct.pack("<Q", len(raw)) + raw)
        return raw
    if kind == 9 and depth < 4:
        item_kind, count = struct.unpack("<IQ", _read(handle, 12))
        digest.update(struct.pack("<IQ", item_kind, count))
        if item_kind in GGUF_SCALAR:
            width = struct.calcsize(GGUF_SCALAR[item_kind])
            remaining = count * width
            while remaining:
                piece = _read(handle, min(remaining, CHUNK))
                digest.update(piece)
                remaining -= len(piece)
        else:
            for _ in range(count):
                _gguf_value(handle, item_kind, digest, depth + 1)
        return None
    raise NotATensorFile(f"unknown GGUF value type {kind}")


def read_gguf(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as handle:
        if _read(handle, 4) != b"GGUF":
            raise NotATensorFile("not a GGUF file")
        (version,) = struct.unpack("<I", _read(handle, 4))
        if version < 2 or version > 3:
            raise NotATensorFile(f"GGUF version {version} is not supported")
        tensor_count, kv_count = struct.unpack("<QQ", _read(handle, 16))
        if tensor_count > 1_000_000 or kv_count > 1_000_000:
            raise NotATensorFile("GGUF counts are implausible")
        metadata: dict[str, str] = {}
        alignment = 32
        for _ in range(kv_count):
            key = _gguf_string(handle).decode("utf-8", "replace")
            (kind,) = struct.unpack("<I", _read(handle, 4))
            digest = hashlib.sha256(struct.pack("<I", kind))
            value = _gguf_value(handle, kind, digest)
            metadata[key] = digest.hexdigest()
            if key == "general.alignment" and isinstance(value, int) and value > 0:
                alignment = value
        infos = []
        for _ in range(tensor_count):
            name = _gguf_string(handle).decode("utf-8", "replace")
            (dims,) = struct.unpack("<I", _read(handle, 4))
            if dims > 8:
                raise NotATensorFile("GGUF tensor has too many dimensions")
            shape = list(struct.unpack(f"<{dims}Q", _read(handle, 8 * dims)))
            kind, offset = struct.unpack("<IQ", _read(handle, 12))
            infos.append((name, shape, kind, offset))
        start = handle.tell()
    start += (-start) % alignment
    ordered = sorted(infos, key=lambda info: info[3])
    tensors = {}
    for index, (name, shape, kind, offset) in enumerate(ordered):
        end = ordered[index + 1][3] if index + 1 < len(ordered) else size - start
        if not 0 <= offset <= end <= size - start:
            raise NotATensorFile(f"tensor {name} lies outside the file")
        tensors[name] = {"file": str(path), "offset": start + offset, "size": end - offset,
                         "dtype": f"ggml-type-{kind}", "shape": shape}
    return {"format": "gguf", "tensors": tensors, "metadata": metadata}


def read_tensor_file(path: Path) -> dict | None:
    """Tensor table of a safetensors or GGUF file, or None for any other file."""
    try:
        with path.open("rb") as handle:
            magic = handle.read(4)
        return read_gguf(path) if magic == b"GGUF" else read_safetensors(path)
    except (NotATensorFile, OSError, struct.error, KeyError, TypeError, ValueError):
        return None


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_span(path: str, offset: int, size: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        handle.seek(offset)
        remaining = size
        while remaining:
            piece = handle.read(min(remaining, CHUNK))
            if not piece:
                break
            digest.update(piece)
            remaining -= len(piece)
    return digest.hexdigest()


def _changed_share(a: dict, b: dict) -> float:
    """Share of 4 KB blocks that differ between two tensors of the same size."""
    blocks = different = 0
    with open(a["file"], "rb") as left, open(b["file"], "rb") as right:
        left.seek(a["offset"])
        right.seek(b["offset"])
        remaining = a["size"]
        while remaining:
            one, two = left.read(min(remaining, CHUNK)), right.read(min(remaining, CHUNK))
            if not one or len(one) != len(two):
                break
            remaining -= len(one)
            if one == two:
                blocks += -(-len(one) // BLOCK)
                continue
            for start in range(0, len(one), BLOCK):
                blocks += 1
                different += one[start:start + BLOCK] != two[start:start + BLOCK]
    return different / blocks if blocks else 0.0


def load(source: str) -> dict:
    """Tensors, metadata and the other files of a model file, directory or ``ollama:`` tag."""
    from modelsentinel.ingest import resolve

    resolved = resolve(source)
    tensors: dict[str, dict] = {}
    metadata: dict[str, str] = {}
    formats: set[str] = set()
    other: dict[str, str] = {}
    for record in resolved.files:
        table = read_tensor_file(Path(record.path))
        if table is None or not table["tensors"]:
            other[record.relative] = record.sha256
            continue
        formats.add(table["format"])
        tensors.update(table["tensors"])
        metadata.update(table["metadata"])
    whole = _digest("\n".join(sorted(f"{r.relative if len(resolved.files) > 1 else ''}:{r.sha256}"
                                    for r in resolved.files)).encode())
    return {"source": source, "name": resolved.name, "formats": sorted(formats), "tensors": tensors,
            "metadata": metadata, "other_files": other, "fingerprint": whole, "single": len(resolved.files) == 1}


def compare(candidate: str, reference: str) -> dict:
    a, b = load(candidate), load(reference)
    result = {
        "candidate": {"source": candidate, "formats": a["formats"], "tensors": len(a["tensors"])},
        "reference": {"source": reference, "formats": b["formats"], "tensors": len(b["tensors"])},
        "tensors": {"identical": 0, "changed": [], "reshaped": [], "only_in_candidate": [], "only_in_reference": []},
        "metadata_changed": [], "files_changed": [], "files_only_in_candidate": [], "files_only_in_reference": [],
        "layers_changed": [],
    }
    if a["fingerprint"] == b["fingerprint"]:
        result["tensors"]["identical"] = len(a["tensors"])
        return _conclude(result, "IDENTICAL", "Every file is byte-for-byte the same as the reference.")
    if not a["tensors"] or not b["tensors"]:
        missing = candidate if not a["tensors"] else reference
        return _conclude(result, "NOT_COMPARABLE",
                         f"{missing} has no safetensors or GGUF tensors to compare (pickle checkpoints are not read).")
    names_a, names_b = set(a["tensors"]), set(b["tensors"])
    result["tensors"]["only_in_candidate"] = sorted(names_a - names_b)[:200]
    result["tensors"]["only_in_reference"] = sorted(names_b - names_a)[:200]
    for name in sorted(names_a & names_b):
        one, two = a["tensors"][name], b["tensors"][name]
        if one["shape"] != two["shape"] or one["dtype"] != two["dtype"] or one["size"] != two["size"]:
            result["tensors"]["reshaped"].append({"name": name, "candidate": f"{one['dtype']} {one['shape']}",
                                                  "reference": f"{two['dtype']} {two['shape']}"})
            continue
        if _hash_span(one["file"], one["offset"], one["size"]) == _hash_span(two["file"], two["offset"], two["size"]):
            result["tensors"]["identical"] += 1
            continue
        result["tensors"]["changed"].append({"name": name, "bytes": one["size"], "dtype": one["dtype"],
                                             "shape": one["shape"], "changed_share": round(_changed_share(one, two), 4)})
    result["metadata_changed"] = sorted(key for key in set(a["metadata"]) | set(b["metadata"])
                                        if a["metadata"].get(key) != b["metadata"].get(key))
    if not (a["single"] and b["single"]):
        files_a, files_b = a["other_files"], b["other_files"]
        result["files_changed"] = sorted(k for k in set(files_a) & set(files_b) if files_a[k] != files_b[k])
        result["files_only_in_candidate"] = sorted(set(files_a) - set(files_b))
        result["files_only_in_reference"] = sorted(set(files_b) - set(files_a))
    layers = sorted({int(match.group(1)) for item in result["tensors"]["changed"]
                     if (match := LAYER.search(item["name"]))})
    result["layers_changed"] = layers

    t = result["tensors"]
    common = len(names_a & names_b)
    different = len(t["changed"]) + len(t["reshaped"])
    structure = bool(t["only_in_candidate"] or t["only_in_reference"])
    side = bool(result["metadata_changed"] or result["files_changed"] or result["files_only_in_candidate"]
                or result["files_only_in_reference"])
    if a["formats"] != b["formats"]:
        return _conclude(result, "NOT_COMPARABLE",
                         f"The candidate is {'/'.join(a['formats'])} and the reference is {'/'.join(b['formats'])}. "
                         "Tensors are named and stored differently in each, so they cannot be matched. Compare "
                         "files of the same format (and for GGUF, the same quantization).")
    if common == 0:
        return _conclude(result, "NOT_COMPARABLE", "The two models share no tensor names: different architectures "
                                                   "or naming schemes.")
    if different == 0 and not structure:
        if side:
            return _conclude(result, "SAME_WEIGHTS",
                             "Every tensor is identical to the reference. Other things differ (metadata, chat "
                             "template, tokenizer or config files): read the list, a template can be poisoned on "
                             "its own.")
        return _conclude(result, "IDENTICAL", "Every tensor is identical to the reference.")
    if a["formats"] != b["formats"] or len(t["reshaped"]) > 0.5 * common:
        return _conclude(result, "NOT_COMPARABLE",
                         "The tensors are stored in different formats or precisions (for example a quantized copy "
                         "against the original), so every tensor differs by construction.")
    if different <= 0.5 * common:
        return _conclude(result, "MODIFIED",
                         f"{different} of {common} tensors differ from the reference and the rest are identical. "
                         "Somebody edited these weights. Treat the copy as a different, unreviewed model.")
    return _conclude(result, "DIFFERENT",
                     f"{different} of {common} tensors differ from the reference: a different fine-tune or "
                     "quantization, not a copy. Comparing weights cannot say more; run the behavior test.")


def _conclude(result: dict, verdict: str, summary: str) -> dict:
    result["verdict"] = verdict
    result["summary"] = summary
    return result


def render_text(result: dict) -> str:
    t = result["tensors"]
    lines = [
        f"compare: {result['verdict']}",
        f"  {result['summary']}",
        f"  candidate: {result['candidate']['source']}  ({result['candidate']['tensors']} tensors, "
        f"{'/'.join(result['candidate']['formats']) or 'no tensor file'})",
        f"  reference: {result['reference']['source']}  ({result['reference']['tensors']} tensors, "
        f"{'/'.join(result['reference']['formats']) or 'no tensor file'})",
        f"  tensors: {t['identical']} identical, {len(t['changed'])} changed, {len(t['reshaped'])} with another shape "
        f"or type, {len(t['only_in_candidate'])} only in the candidate, {len(t['only_in_reference'])} only in the reference",
    ]
    if result["layers_changed"]:
        lines.append("  layers with changed tensors: " + ", ".join(map(str, result["layers_changed"][:60])))
    for item in sorted(t["changed"], key=lambda item: item["changed_share"])[:25]:
        lines.append(f"    changed  {item['name']}  {item['shape']}  {item['changed_share']:.1%} of 4 KB blocks differ")
    if len(t["changed"]) > 25:
        lines.append(f"    ... and {len(t['changed']) - 25} more changed tensors")
    for item in t["reshaped"][:10]:
        lines.append(f"    shape/type  {item['name']}  {item['candidate']} vs {item['reference']}")
    for label, key in (("only in candidate", "only_in_candidate"), ("only in reference", "only_in_reference")):
        if t[key]:
            lines.append(f"    {label}: " + ", ".join(t[key][:8]) + (" ..." if len(t[key]) > 8 else ""))
    for label, key in (("metadata changed", "metadata_changed"), ("files changed", "files_changed"),
                       ("files only in candidate", "files_only_in_candidate"),
                       ("files only in reference", "files_only_in_reference")):
        if result[key]:
            lines.append(f"  {label}: " + ", ".join(result[key][:12]) + (" ..." if len(result[key]) > 12 else ""))
    return "\n".join(lines)
