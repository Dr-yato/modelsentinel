"""TensorFlow SavedModel and frozen GraphDef: which operations does the graph run?

A TensorFlow graph is not inert data. Some operations read or write files,
call back into Python, or send tensors to a URL, and they run whenever the
model is used. This module reads the protobuf by hand (no TensorFlow, nothing
is loaded or executed), lists every operation in the graph and in its function
library, and reports the ones a model has no business running.

Layout walked (field numbers from tensorflow/core/protobuf and framework):

    SavedModel   2: MetaGraphDef      MetaGraphDef  2: GraphDef
    GraphDef     1: NodeDef  2: FunctionDefLibrary
    FunctionDefLibrary 1: FunctionDef FunctionDef   3: NodeDef
    NodeDef      1: name  2: op  5: attr
"""

from __future__ import annotations

import re
from pathlib import Path

from modelsentinel.findings import Finding

MAX_BYTES = 512 * 1024 * 1024
OP_NAME = re.compile(rb"^[A-Za-z_][A-Za-z0-9_>.]{0,127}$")

# op -> (severity, what it does)
UNSAFE_OPS = {
    "WriteFile": ("critical", "writes a file at a path the graph chooses"),
    "PyFunc": ("high", "calls a Python function"),
    "PyFuncStateless": ("high", "calls a Python function"),
    "EagerPyFunc": ("high", "calls a Python function"),
    "ReadFile": ("high", "reads a file at a path the graph chooses"),
    "MatchingFiles": ("high", "lists files on disk"),
    "SqlDataset": ("high", "opens a database"),
    "DebugIdentity": ("high", "sends tensors to a debug URL"),
    "DebugIdentityV2": ("high", "sends tensors to a debug URL"),
    "DebugIdentityV3": ("high", "sends tensors to a debug URL"),
    "DebugNumericSummary": ("high", "sends tensors to a debug URL"),
    "DebugNumericSummaryV2": ("high", "sends tensors to a debug URL"),
    "TextLineDataset": ("medium", "reads files on disk"),
    "TFRecordDataset": ("medium", "reads files on disk"),
    "FixedLengthRecordDataset": ("medium", "reads files on disk"),
    "FixedLengthRecordDatasetV2": ("medium", "reads files on disk"),
    "WholeFileReader": ("medium", "reads files on disk"),
    "WholeFileReaderV2": ("medium", "reads files on disk"),
    "LMDBReader": ("medium", "reads files on disk"),
    "PrintV2": ("low", "prints, optionally to a file"),
}
ORDER = ["low", "medium", "high", "critical"]


class _Bad(Exception):
    pass


def _varint(data, pos: int, end: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if pos >= end or shift > 63:
            raise _Bad
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


def _fields(data, start: int, end: int):
    """Yield (field number, wire type, value start, value end) for one message."""
    pos = start
    while pos < end:
        tag, pos = _varint(data, pos, end)
        number, wire = tag >> 3, tag & 7
        if number == 0:
            raise _Bad
        if wire == 0:
            begin = pos
            _, pos = _varint(data, pos, end)
            yield number, wire, begin, pos
        elif wire == 1:
            pos += 8
            yield number, wire, pos - 8, pos
        elif wire == 5:
            pos += 4
            yield number, wire, pos - 4, pos
        elif wire == 2:
            length, pos = _varint(data, pos, end)
            if pos + length > end:
                raise _Bad
            yield number, wire, pos, pos + length
            pos += length
        else:
            raise _Bad
        if pos > end:
            raise _Bad


def _node(data, start: int, end: int) -> tuple[str, str] | None:
    """(name, op) of a NodeDef, or None if this is not one."""
    name = op = None
    for number, wire, begin, stop in _fields(data, start, end):
        if number in {1, 2}:
            if wire != 2:
                return None
            text = bytes(data[begin:stop])
            if number == 2:
                if not OP_NAME.match(text):
                    return None
                op = text.decode()
            else:
                name = text.decode("utf-8", "replace")
    return (name or "", op) if op else None


def _graph(data, start: int, end: int, ops: dict[str, list[str]]) -> int:
    """Collect ops of a GraphDef into ``ops``. Returns the number of nodes."""
    count = 0
    for number, wire, begin, stop in _fields(data, start, end):
        if wire != 2:
            continue
        if number == 1:
            node = _node(data, begin, stop)
            if node is None:
                raise _Bad
            ops.setdefault(node[1], []).append(node[0])
            count += 1
        elif number == 2:  # FunctionDefLibrary
            for lib_number, lib_wire, lib_begin, lib_stop in _fields(data, begin, stop):
                if lib_number != 1 or lib_wire != 2:
                    continue
                for fn_number, fn_wire, fn_begin, fn_stop in _fields(data, lib_begin, lib_stop):
                    if fn_number == 3 and fn_wire == 2:
                        node = _node(data, fn_begin, fn_stop)
                        if node is None:
                            raise _Bad
                        ops.setdefault(node[1], []).append(node[0])
                        count += 1
    return count


def inspect(path: Path) -> dict | None:
    """Return ``{"kind", "nodes", "ops", "unsafe"}`` for a SavedModel or GraphDef, else None."""
    try:
        size = path.stat().st_size
        if size < 8 or size > MAX_BYTES:
            return None
        with path.open("rb") as handle:
            head = handle.read(2)
            if head[:1] not in {b"\x08", b"\x0a", b"\x12"}:
                return None
            handle.seek(0)
            data = memoryview(handle.read())
    except OSError:
        return None
    for kind in ("tf_savedmodel", "tf_graphdef"):
        ops: dict[str, list[str]] = {}
        try:
            if kind == "tf_savedmodel":
                nodes = graphs = 0
                for number, wire, begin, stop in _fields(data, 0, len(data)):
                    if number == 2 and wire == 2:
                        for meta_number, meta_wire, meta_begin, meta_stop in _fields(data, begin, stop):
                            if meta_number == 2 and meta_wire == 2:
                                nodes += _graph(data, meta_begin, meta_stop, ops)
                                graphs += 1
                    elif number != 1:
                        raise _Bad
                if not graphs:
                    continue
            else:
                nodes = _graph(data, 0, len(data), ops)
        except (_Bad, IndexError):
            continue
        if nodes == 0:
            continue
        unsafe = [{"op": op, "severity": UNSAFE_OPS[op][0], "does": UNSAFE_OPS[op][1], "count": len(names),
                   "nodes": names[:5]} for op, names in sorted(ops.items()) if op in UNSAFE_OPS]
        return {"kind": kind, "nodes": nodes, "ops": {op: len(names) for op, names in sorted(ops.items())},
                "unsafe": unsafe}
    return None


def findings(report: dict, location: str) -> list[Finding]:
    unsafe = [item for item in report.get("unsafe") or [] if item["severity"] != "low"]
    if not unsafe:
        return []
    worst = max((item["severity"] for item in unsafe), key=ORDER.index)
    listing = "; ".join(f"{item['op']} x{item['count']} ({item['does']}; e.g. node {item['nodes'][0] or '?'})"
                        for item in unsafe[:8])
    return [Finding(
        severity=worst,
        category="malicious_model_code" if worst == "critical" else "tf_unsafe_op",
        code="tf_file_write_op" if worst == "critical" else "tf_unsafe_op",
        message=(
            "TensorFlow graph contains operations that act outside the model when it runs: "
            + ", ".join(sorted({item["op"] for item in unsafe})) + ". "
            + ("A graph that writes files can overwrite anything the process can reach."
               if worst == "critical" else "Check that the model needs them before running it.")
        ),
        evidence=listing[:1500],
        location=location,
    )]
