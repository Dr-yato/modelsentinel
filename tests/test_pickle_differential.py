"""Differential test of the Rust pickle walker against CPython's unpickler.

The question a pickle scanner must answer is "which globals would
``pickle.load`` import?". CPython is the ground truth, so we ask it, safely:
``find_class`` is overridden to record the request and hand back an inert
stub. Nothing is imported and nothing is called. Every global CPython asks
for must appear in the walker's report (or the walker must say it could not
resolve the operands, which is reported as a finding of its own).

Both the C and the pure-Python unpickler are consulted, because they differ
on malformed streams and a payload only needs one of them to accept it.
"""

from __future__ import annotations

import io
import pickle
import random
import struct
from pathlib import Path

import pytest

from modelsentinel.filescan import classify_global
from modelsentinel.native import find_binary, parse_file

pytestmark = pytest.mark.skipif(find_binary("sentinel-parse") is None, reason="sentinel-parse is not built")


class _Stub:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __call__(self, *args, **kwargs) -> "_Stub":
        return _Stub()

    def __setstate__(self, state) -> None:
        pass


def cpython_imports(data: bytes) -> set[tuple[str, str]]:
    seen: list[tuple[str, str]] = []
    for base in (pickle.Unpickler, pickle._Unpickler):
        class Recorder(base):  # type: ignore[misc, valid-type]
            def find_class(self, module, name):
                seen.append((module, name))
                return _Stub

            def persistent_load(self, pid):
                return _Stub()

        stream = io.BytesIO(data)
        try:
            while stream.tell() < len(data):
                Recorder(stream).load()
        except Exception:  # noqa: BLE001 - malformed streams are the point
            pass
    return set(seen)


def walker_imports(path: Path) -> tuple[set[tuple[str, str]], bool]:
    found: set[tuple[str, str]] = set()
    unresolved = False

    def visit(node: dict) -> None:
        nonlocal unresolved
        for item in (node.get("pickle") or {}).get("globals") or []:
            found.add((item["module"], item["name"]))
            unresolved = unresolved or item["confidence"] == "unresolved"
        for child in node.get("nested") or []:
            visit(child.get("report") or {})

    visit(parse_file(path))
    return found, unresolved


def short(text: str) -> bytes:
    data = text.encode()
    return b"\x8c" + bytes([len(data)]) + data


def unicode4(text: str) -> bytes:
    data = text.encode()
    return b"X" + struct.pack("<I", len(data)) + data


ARG = b"(" + unicode4("echo sentinel") + b"t"
HANDMADE = {
    "raw_unicode_escape": b"Vo\\u0073\nVsy\\u0073tem\n\x93" + ARG + b"R.",
    "raw_unicode_escape_long": b"V\\U0000006fs\nVsystem\n\x93" + ARG + b"R.",
    "string_hex_escape": b"S'o\\x73'\nS'sy\\x73tem'\n\x93" + ARG + b"R.",
    "string_octal_escape": b"S'\\157s'\nS'system'\n\x93" + ARG + b"R.",
    "double_quoted": b'S"os"\nS"system"\n\x93' + ARG + b"R.",
    "binunicode8": b"\x80\x04\x8d" + struct.pack("<Q", 2) + b"os\x8d" + struct.pack("<Q", 6) + b"system\x93" + ARG + b"R.",
    "memo_swap": b"\x80\x04" + short("system") + b"\x94" + short("os") + b"\x94" + b"00h\x01h\x00\x93" + ARG + b"R.",
    "long_binput": (b"\x80\x02" + unicode4("os") + b"r\xff\xff\x00\x00" + unicode4("system") + b"r\xfe\xff\x00\x00"
                    + b"00j\xff\xff\x00\x00j\xfe\xff\x00\x00\x93" + ARG + b"R."),
    "text_memo": b"S'os'\np7\n0S'system'\np8\n0g7\ng8\n\x93" + ARG + b"R.",
    "inst": b"(S'echo sentinel'\nios\nsystem\n.",
    "obj": b"(cos\nsystem\nS'echo sentinel'\no.",
    "newobj": b"\x80\x02csubprocess\nPopen\n" + ARG + b"\x81.",
    "newobj_ex": b"\x80\x04" + short("subprocess") + short("Popen") + b"\x93" + ARG + b"}\x92.",
    "behind_frame": b"\x80\x04\x95" + struct.pack("<Q", 5) + b"N0N0N0cos\nsystem\n" + ARG + b"R.",
    "global_inside_tuple": b"\x80\x02(cos\nsystem\ncposix\npopen\nt.",
    "after_pop_mark": b"\x80\x02(NNN1cos\nsystem\n" + ARG + b"R.",
    "second_pickle": b"\x80\x02N.\x80\x02cos\nsystem\n" + ARG + b"R.",
    "after_persid": b"\x80\x02Pfoo\ncos\nsystem\n" + ARG + b"R.",
    "protocol_switch": b"\x80\x02N0\x80\x04" + short("os") + short("system") + b"\x93" + ARG + b"R.",
    "no_protocol_header": b"cos\nsystem\n(S'echo sentinel'\ntR.",
    "no_stop": b"cos\nsystem\n(S'echo sentinel'\ntR",
    "import_only_no_stop": b"N0]0cbuiltins\neval\n",
    "dotted_name": b"\x80\x04" + short("os") + short("path.os.system") + b"\x93" + ARG + b"R.",
    "behind_3mb_string": b"\x80\x02B" + struct.pack("<I", 3_000_000) + b"A" * 3_000_000 + b"0cos\nsystem\n" + ARG + b"R.",
    "behind_many_opcodes": b"\x80\x02" + b"N0" * 200_000 + b"cos\nsystem\n" + ARG + b"R.",
}


@pytest.mark.parametrize("name", sorted(HANDMADE))
def test_handmade_evasions_match_cpython(tmp_path: Path, name: str) -> None:
    data = HANDMADE[name]
    path = tmp_path / "sample.bin"
    path.write_bytes(data)
    wanted = cpython_imports(data)
    assert wanted, "the sample must import something in CPython"
    found, unresolved = walker_imports(path)
    assert wanted <= found or unresolved, f"CPython imports {wanted - found}, the walker reported {found}"
    assert any(classify_global(module, attr)[0] == "critical" for module, attr in found)


def test_payload_behind_a_filler_larger_than_the_scan_window(tmp_path: Path) -> None:
    """40 MB of filler pushes the payload past the 32 MB walk; the literal sweep still finds it."""
    filler = 40_000_000
    text = b"\x80\x02B" + struct.pack("<I", filler) + b"A" * filler + b"0cos\nsystem\n" + ARG + b"R."
    binary = b"\x80\x04B" + struct.pack("<I", filler) + b"A" * filler + b"0" + short("posix") + b"\x94" + short("system") + b"\x94\x93" + ARG + b"R."
    for index, data in enumerate((text, binary)):
        path = tmp_path / f"big{index}.bin"
        path.write_bytes(data)
        found, _ = walker_imports(path)
        assert found & {("os", "system"), ("posix", "system")}, found


MODULES = ["os", "posix", "subprocess", "builtins", "torch._utils", "collections", "numpy", "sys", "nt"]
NAMES = ["system", "popen", "Popen", "eval", "exec", "_rebuild_tensor_v2", "OrderedDict", "dtype", "getattr"]
JUNK = [b"N0", b"K\x010", b"J\x01\x00\x00\x000", b"]0", b"}0", b"(t0", b")0", b"\x88\x8900", b"G" + b"\0" * 8 + b"0",
        b"I7\n0", b"F1.0\n0", b"\x8a\x01\x050", b"C\x02ab0"]


def _random_pickle(rng: random.Random) -> bytes:
    def string(text: str) -> bytes:
        kind = rng.randrange(5)
        data = text.encode()
        if kind == 0:
            return short(text)
        if kind == 1:
            return unicode4(text)
        if kind == 2:
            return b"\x8d" + struct.pack("<Q", len(data)) + data
        if kind == 3:
            body = "".join(("\\x%02x" % ord(c)) if rng.random() < 0.2 else ("\\%03o" % ord(c)) if rng.random() < 0.1 else c
                           for c in text)
            quote = rng.choice("'\"")
            return f"S{quote}{body}{quote}\n".encode()
        body = "".join(("\\u%04x" % ord(c)) if rng.random() < 0.2 else ("\\U%08x" % ord(c)) if rng.random() < 0.05 else c
                       for c in text)
        return f"V{body}\n".encode()

    def site() -> bytes:
        module, name = rng.choice(MODULES), rng.choice(NAMES)
        kind = rng.randrange(6)
        if kind == 0:
            return f"c{module}\n{name}\n".encode()
        if kind == 1:
            return string(module) + string(name) + b"\x93"
        if kind == 2:
            a, b = rng.randrange(200, 250), rng.randrange(100, 150)
            return (string(module) + b"q" + bytes([a]) + b"0" + string(name) + b"q" + bytes([b]) + b"0"
                    + rng.choice(JUNK) + b"h" + bytes([a]) + b"h" + bytes([b]) + b"\x93")
        if kind == 3:
            a, b = rng.randrange(1000, 2000), rng.randrange(3000, 4000)
            return string(module) + b"p%d\n0" % a + string(name) + b"p%d\n0" % b + b"g%d\ng%d\n\x93" % (a, b)
        if kind == 4:
            a, b = rng.randrange(60000, 65000), rng.randrange(70000, 75000)
            return (string(name) + b"r" + struct.pack("<I", a) + string(module) + b"r" + struct.pack("<I", b) + b"00"
                    + b"j" + struct.pack("<I", b) + b"j" + struct.pack("<I", a) + b"\x93")
        return b"(" + f"c{module}\n{name}\n".encode() + b"No"

    parts = [b"\x80" + bytes([rng.choice([2, 3, 4, 5])])] if rng.random() < 0.6 else []
    for _ in range(rng.randrange(1, 5)):
        parts.extend(rng.choice(JUNK) for _ in range(rng.randrange(0, 4)))
        parts.append(site())
        if rng.random() < 0.7:
            parts.append(rng.choice([b"(NtR", b"N\x85R", b")\x81", b")}\x92"]))
        if rng.random() < 0.3:
            parts.append(b"0")
    parts.append(b"." if rng.random() < 0.9 else b"")
    return b"".join(parts)


def test_random_pickles_match_cpython(tmp_path: Path) -> None:
    rng = random.Random(20261212)
    path = tmp_path / "fuzz.bin"
    sites = 0
    for index in range(400):
        data = _random_pickle(rng)
        wanted = cpython_imports(data)
        sites += len(wanted)
        path.write_bytes(data)
        found, unresolved = walker_imports(path)
        assert wanted <= found or unresolved, (index, wanted - found, data)
    assert sites > 500
