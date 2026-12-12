"""Classify parser output. Extensions are evidence, not the decision.

The deny-list is what fails a file. The allow-list is the small set of
framework reconstructors expected in real PyTorch and NumPy checkpoints.
Everything else is an unknown global and a warning, which is the point of
an allow-list: new gadgets show up instead of being skipped.
"""

from __future__ import annotations

import unicodedata

from modelsentinel.findings import Finding
from modelsentinel.formatscan import coverage_findings, format_findings, limit_findings

# Modules whose mere presence in a pickle global is enough to fail the file.
# Nothing a weight checkpoint needs lives in any of them, and each one gives a
# REDUCE a way to run a command, run Python source, open a file or socket, or
# load more code.
DENY_ROOTS = {
    # processes and the OS
    "os", "posix", "nt", "subprocess", "commands", "pty", "shutil", "socket",
    "_posixsubprocess", "_winapi", "winreg", "_winreg", "msvcrt", "signal",
    "multiprocessing", "concurrent", "threading", "_thread", "atexit", "sched",
    # running or loading code
    "pickle", "_pickle", "cPickle", "marshal", "ctypes", "_ctypes", "cffi",
    "importlib", "imp", "runpy", "zipimport", "pkgutil", "code", "codeop",
    "builtins", "__builtin__", "__builtins__", "operator", "_operator", "types",
    "functools", "_functools", "sys", "pydoc", "site", "sysconfig",
    "pdb", "bdb", "timeit", "cProfile", "profile", "trace", "doctest",
    "unittest", "test", "idlelib", "lib2to3", "distutils", "setuptools",
    "pkg_resources", "pip", "ensurepip", "venv", "IPython", "turtle", "tkinter",
    "_aix_support", "_osx_support", "gc", "inspect",
    # other serializers that execute what they load
    "dill", "cloudpickle", "joblib", "shelve", "dbm", "jsonpickle", "yaml",
    # files
    "pathlib", "codecs", "tempfile", "glob", "fileinput",
    "tarfile", "zipfile", "sqlite3", "mmap", "linecache",
    # network
    "http", "urllib", "urllib2", "urllib3", "httplib", "requests", "aiohttp",
    "httpx", "ftplib", "smtplib", "poplib", "imaplib", "nntplib", "telnetlib",
    "socketserver", "xmlrpc", "ssl", "asyncio", "webbrowser", "antigravity",
    "wsgiref", "paramiko",
}

# Dotted prefixes inside otherwise useful frameworks that execute code, load
# more pickles, or fetch files. Matched against "module.name".
DENY_PREFIXES = (
    "torch.hub.",
    "torch.load",
    "torch.serialization.load",
    "torch.serialization._load",
    "torch.serialization._legacy_load",
    "torch.storage._load_from_bytes",
    "torch.jit.",
    "torch.package.",
    "torch.utils.bottleneck.",
    "torch.utils.collect_env.",
    "torch.utils.cpp_extension.",
    "torch.utils._config_module.",
    "torch.utils.data.datapipes.",
    "torch.utils.model_zoo.",
    "torch.utils.dlpack.",
    "torch._dynamo.",
    "torch._inductor.",
    "torch.fx.",
    "torch.distributed.",
    "torch.multiprocessing.",
    "torch.compiler.",
    "torch.onnx.",
    "torch.classes.",
    "torch._C._",
    "numpy.load",
    "numpy.loadtxt",
    "numpy.fromfile",
    "numpy.memmap",
    "numpy.testing.",
    "numpy.f2py.",
    "numpy.distutils.",
    "numpy.ctypeslib.",
    "numpy.lib.npyio.",
    "numpy.lib._npyio_impl.",
    "numpy.core.records.fromfile",
    "tensorflow.io.",
    "tensorflow.python.lib.io.",
    "tensorflow.compat.v1.gfile.",
    "tensorflow.saved_model.",
    "tensorflow.keras.models.load_model",
    "tensorflow.keras.utils.get_file",
    "keras.models.load_model",
    "keras.saving.",
    "keras.src.saving.",
    "keras.utils.get_file",
    "keras.src.utils.file_utils.",
    "io.open",
    "io.FileIO",
    "_io.open",
    "_io.FileIO",
    "_io.TextIOWrapper",
    "uuid._",
    "platform._",
    "platform.popen",
    "logging.config.",
    "logging.handlers.",
    "pandas.read_",
    "pandas.io.",
    "transformers.pipelines.",
    "transformers.dynamic_module_utils.",
    "huggingface_hub.",
    "safetensors.torch.load",
)

DENY_BUILTINS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "open",
    "globals",
    "locals",
    "vars",
    "execfile",
    "reload",
    "help",
    "input",
    "apply",
    "memoryview",
}

# Exact globals that are normal inside a weight checkpoint.
ALLOW_EXACT = {
    "collections.OrderedDict",
    "collections.defaultdict",
    "copyreg._reconstructor",
    "copy_reg._reconstructor",
    "_codecs.encode",
    "torch.Size",
    "torch.Tensor",
    "torch.device",
    "torch.dtype",
    "torch.nn.parameter.Parameter",
    "torch.nn.parameter.UninitializedParameter",
    "torch._tensor._rebuild_from_type_v2",
    "torch.serialization._get_layout",
    "numpy.dtype",
    "numpy.ndarray",
    "numpy.core.multiarray._reconstruct",
    "numpy.core.multiarray.scalar",
    "numpy._core.multiarray._reconstruct",
    "numpy._core.multiarray.scalar",
    "numpy.ma.core._mareconstruct",
}

# torch.nn.modules.<file>.<Class>: layer classes of a pickled nn.Module.
_NN_MODULE_PREFIXES = ("torch.nn.modules.", "torch.nn.utils.rnn.", "torch.nn.utils.parametrize.")
_STORAGE_MODULES = {"torch", "torch.storage", "torch.cuda", "torch.sparse"}


def _root(module: str) -> str:
    return module.split(".", 1)[0]


def _plain(name: str) -> bool:
    """A single identifier. Dotted or dunder names walk attributes at load time
    (``Module.__init__.__globals__``), which an allow-list must never cover."""
    return name.isidentifier() and "__" not in name


def _allowed(module: str, name: str) -> bool:
    qual = f"{module}.{name}"
    if not _plain(name):
        return False
    if qual in ALLOW_EXACT:
        return True
    if module == "torch._utils" and name.startswith("_rebuild_"):
        return True
    if module in _STORAGE_MODULES and name.endswith("Storage"):
        return True
    # Layer classes only: CamelCase names in torch.nn's own module files.
    if any(qual.startswith(prefix) for prefix in _NN_MODULE_PREFIXES) and name[:1].isupper():
        return True
    return False


def classify_global(module: str, name: str) -> tuple[str, str, str]:
    qual = f"{module}.{name}"
    # Compare a compatibility-normalised, whitespace-stripped form so look-alike
    # spellings (fullwidth letters, trailing CR) are judged like the real name.
    module = unicodedata.normalize("NFKC", module).strip()
    name = unicodedata.normalize("NFKC", name).strip()
    normal = f"{module}.{name}"
    root = _root(module)
    if root in {"builtins", "__builtin__"} and name.split(".", 1)[0] in DENY_BUILTINS:
        return "critical", "malicious_pickle", qual
    if root in DENY_ROOTS or module in DENY_ROOTS:
        return "critical", "malicious_pickle", qual
    if any(normal.startswith(prefix) or normal + "." == prefix for prefix in DENY_PREFIXES):
        return "critical", "malicious_pickle", qual
    if module in {"copyreg", "copy_reg"} and name in {"__newobj__", "__newobj_ex__"}:
        return "info", "framework_global", qual  # the function form of the NEWOBJ opcode
    # Attribute walks through dunders (Class.__init__.__globals__) reach
    # builtins from any importable class, allow-listed or not.
    if any(part.startswith("__") and part.endswith("__") for part in name.split(".")):
        return "critical", "malicious_pickle", qual
    if _allowed(module, name):
        return "info", "framework_global", qual
    return "high", "unknown_pickle_global", qual


def findings_from_report(report: dict, location: str) -> list[Finding]:
    findings: list[Finding] = limit_findings(report, location)
    if report.get("error"):
        findings.append(
            Finding(
                severity="medium",
                category="parse_error",
                code="parser_error",
                message=str(report["error"]),
                location=location,
            )
        )
        return findings
    if report.get("extension_mismatch"):
        findings.append(
            Finding(
                severity="high",
                category="extension_mismatch",
                code="extension_mismatch",
                message=(
                    f"Extension {report.get('extension') or '(none)'} does not match "
                    f"content format {report.get('format')}. Format was decided from magic bytes."
                ),
                evidence=(
                    "PickleScan CVE-2025-10155 hid pickle payloads behind a PyTorch extension "
                    "because the scanner trusted the name. ModelSentinel does not."
                ),
                location=location,
            )
        )
    findings.extend(_pickle_findings(report.get("pickle"), location))
    findings.extend(format_findings(report, location))
    findings.extend(coverage_findings(report, location))
    for nested in report.get("nested") or []:
        member = nested.get("member", "member")
        child = nested.get("report") or {}
        findings.extend(findings_from_report(child, f"{location}!{member}"))
    if report.get("format") == "npy+pickle":
        findings.append(
            Finding(
                severity="high",
                category="malicious_pickle",
                code="numpy_object_array",
                message="NumPy object arrays embed pickle. Treat this file as executable.",
                location=location,
            )
        )
    for warning in report.get("warnings") or []:
        if "object array" in warning.lower():
            continue
        findings.append(
            Finding(
                severity="low",
                category="parse_warning",
                code="parser_warning",
                message=str(warning),
                location=location,
            )
        )
    metadata = ((report.get("safetensors") or {}).get("metadata")) or {}
    if isinstance(metadata, dict):
        blob = " ".join(f"{key}={value}" for key, value in metadata.items())
        lowered = blob.lower()
        if any(token in lowered for token in ("pickle", "os.system", "eval(", "exec(", "http://", "https://")):
            findings.append(
                Finding(
                    severity="high",
                    category="suspicious_metadata",
                    code="safetensors_metadata",
                    message="Safetensors __metadata__ contains executable or remote-looking text.",
                    evidence=blob[:500],
                    location=location,
                )
            )
    return findings


def _pickle_findings(pickle_report: dict | None, location: str) -> list[Finding]:
    if not pickle_report:
        return []
    findings: list[Finding] = []
    seen: set[tuple[str, str, str]] = set()
    for global_ in pickle_report.get("globals") or []:
        module = str(global_.get("module", ""))
        name = str(global_.get("name", ""))
        confidence = global_.get("confidence", "structured")
        severity, category, qual = classify_global(module, name)
        if confidence == "unresolved" and category != "malicious_pickle":
            findings.append(
                Finding(
                    severity="high",
                    category="unknown_pickle_global",
                    code="unresolved_stack_global",
                    message="Pickle STACK_GLOBAL operands could not be resolved to names; the import target is hidden.",
                    evidence=f"operands={qual} offset={global_.get('offset', '')}",
                    location=location,
                )
            )
            continue
        # Heuristic hits are kept when they name a denied global and dropped
        # when they are only an unknown token inside a string payload.
        if confidence == "heuristic" and category != "malicious_pickle":
            continue
        key = (qual, global_.get("opcode", ""), severity)
        if key in seen:
            continue
        seen.add(key)
        opcode = global_.get("opcode", "")
        offset = global_.get("offset", "")
        if category == "malicious_pickle":
            message = f"Pickle global {qual} via {opcode} is on the deny-list. The file was not unpickled."
            sev = "critical"
        elif category == "framework_global":
            message = f"Framework global {qual} is on the allow-list."
            sev = "info"
        else:
            message = f"Pickle global {qual} is not on the allow-list."
            sev = "high"
        findings.append(
            Finding(
                severity=sev,
                category=category,
                code=qual,
                message=message,
                evidence=f"opcode={opcode} offset={offset} confidence={confidence}",
                location=location,
            )
        )
    if findings and not pickle_report.get("stopped"):
        findings.append(
            Finding(
                severity="medium",
                category="unknown_pickle_global",
                code="pickle_unterminated",
                message=(
                    "The pickle stream does not end in STOP. An unpickler still runs every opcode "
                    "before it fails, so a truncated stream is not a harmless one."
                ),
                location=location,
            )
        )
    for reduce in pickle_report.get("reduces") or []:
        callable_ = str(reduce.get("callable", ""))
        if any(token in callable_ for token in ("system", "eval", "exec", "getattr")):
            findings.append(
                Finding(
                    severity="critical",
                    category="malicious_pickle",
                    code="pickle_reduce",
                    message=f"Pickle REDUCE targets {callable_}.",
                    evidence=str(reduce.get("args_preview", ""))[:300],
                    location=location,
                )
            )
    if pickle_report.get("extensions"):
        findings.append(
            Finding(
                severity="high",
                category="unknown_pickle_global",
                code="pickle_extension",
                message="Pickle EXT opcode references the extension registry.",
                evidence=str(pickle_report["extensions"]),
                location=location,
            )
        )
    if pickle_report.get("persistent_ids"):
        findings.append(
            Finding(
                # Every torch checkpoint stores its tensors through persistent
                # ids, resolved by torch's own loader. They carry no code.
                severity="info",
                category="framework_global",
                code="pickle_persid",
                message="Pickle uses persistent ids (how torch checkpoints reference tensor storage).",
                evidence=str(pickle_report["persistent_ids"])[:300],
                location=location,
            )
        )
    return findings


def chat_templates_from_report(report: dict) -> list[tuple[str, str]]:
    """Return (source, template) pairs from a parser report and its members."""
    found: list[tuple[str, str]] = []
    gguf = report.get("gguf") or {}
    metadata = gguf.get("metadata") or {}
    if isinstance(metadata, dict):
        for key, value in metadata.items():
            if "chat_template" in key.lower() and isinstance(value, str) and value.strip():
                found.append((key, value))
    for nested in report.get("nested") or []:
        member = nested.get("member", "member")
        for key, value in chat_templates_from_report(nested.get("report") or {}):
            found.append((f"{member}:{key}", value))
    return found
