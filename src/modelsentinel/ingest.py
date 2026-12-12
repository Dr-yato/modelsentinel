"""Resolve a local model source and hash it. Nothing here loads weights.

Supported sources:
- a file or a Hugging Face-style directory
- `ollama:<tag>` resolved only against a local Ollama manifest
- `planted:<name>` and `clean:<name>` behavioral fixtures
- a directory containing sentinel-model.json
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from modelsentinel.findings import Finding
from modelsentinel.hashutil import sha256_file


SKIP_DIRS = {".git", "__pycache__", ".modelsentinel", "node_modules"}
# Files visited per source. Hitting the cap is reported, never silent.
MAX_FILES = 10000
SCRIPT_SUFFIXES = {".sh", ".bash", ".zsh", ".command", ".bat", ".cmd", ".ps1", ".vbs"}


@dataclass
class FileRecord:
    path: str
    relative: str
    sha256: str
    size: int

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "relative": self.relative,
            "sha256": self.sha256,
            "size": self.size,
        }


@dataclass
class Resolved:
    source: str
    kind: str
    files: list[FileRecord] = field(default_factory=list)
    adapter: str | None = None
    family: str | None = None
    name: str = ""
    notes: list[str] = field(default_factory=list)
    # Coverage gaps found while walking: symlinks that leave the model
    # directory, unreadable files, and files past the MAX_FILES cap.
    skipped: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "kind": self.kind,
            "adapter": self.adapter,
            "family": self.family,
            "name": self.name,
            "notes": self.notes,
            "files": [item.to_dict() for item in self.files],
        }


def resolve(source: str) -> Resolved:
    text = source.strip()
    if text.startswith("ollama:"):
        return _resolve_ollama(text)
    if text.startswith("planted"):
        return Resolved(source=text, kind="adapter", adapter="planted", name=text, family="fixture")
    if text.startswith("clean"):
        return Resolved(source=text, kind="adapter", adapter="clean", name=text, family="fixture")
    if text.startswith("llamacpp:"):
        path = Path(text.split(":", 1)[1])
        return _resolve_path(path, original=text, adapter="llamacpp")
    path = Path(text).expanduser()
    return _resolve_path(path, original=text)


def _resolve_path(path: Path, original: str, adapter: str | None = None) -> Resolved:
    if not path.exists():
        raise FileNotFoundError(f"model source not found: {path}")
    if path.is_file():
        record = _file_record(path, path.name)
        return Resolved(
            source=original,
            kind="file",
            files=[record],
            adapter=adapter,
            name=path.name,
            family=_guess_family(path.name, {}),
        )
    meta_path = path / "sentinel-model.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        adapter = adapter or meta.get("adapter")
    files = []
    skipped: list[dict] = []
    found, truncated = _walk(path)
    if truncated:
        skipped.append({"relative": "", "reason": "file_cap",
                        "detail": f"more than {MAX_FILES} files; the rest were not scanned"})
    blobs = _hf_blob_store(path)
    for file_path in found:
        relative = str(file_path.relative_to(path))
        if file_path.is_symlink():
            target = file_path.resolve()
            inside = _within(target, path.resolve()) or (blobs is not None and _within(target, blobs))
            if not target.is_file():
                skipped.append({"relative": relative, "reason": "broken_symlink", "detail": str(target)})
                continue
            if not inside:
                skipped.append({"relative": relative, "reason": "symlink_outside", "detail": str(target)})
                continue
        try:
            files.append(_file_record(file_path, relative))
        except OSError as exc:
            skipped.append({"relative": relative, "reason": "unreadable", "detail": str(exc)})
    config = _read_json(path / "config.json")
    family = meta.get("family") or _guess_family(path.name, config)
    return Resolved(
        source=original,
        kind="directory",
        files=files,
        adapter=adapter,
        family=family,
        name=meta.get("name") or path.name,
        notes=[meta.get("description", "")] if meta.get("description") else [],
        skipped=skipped,
    )


def _walk(root: Path) -> tuple[list[Path], bool]:
    """Every file under ``root``, hidden directories included.

    A dot-directory is the obvious place to put a file a scanner should not
    see, so only version-control and cache directories are skipped.
    """
    found = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        for name in filenames:
            found.append(Path(dirpath) / name)
    found.sort()
    return found[:MAX_FILES], len(found) > MAX_FILES


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _hf_blob_store(root: Path) -> Path | None:
    """``<repo>/blobs`` when ``root`` is a Hugging Face cache snapshot.

    Snapshot files are symlinks into the sibling ``blobs`` directory. Those are
    the model's own files, not an escape from the model directory.
    """
    resolved = root.resolve()
    if resolved.parent.name == "snapshots":
        blobs = resolved.parent.parent / "blobs"
        if blobs.is_dir():
            return blobs
    return None


def _file_record(path: Path, relative: str) -> FileRecord:
    return FileRecord(path=str(path), relative=relative, sha256=sha256_file(path), size=path.stat().st_size)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _guess_family(name: str, config: dict) -> str | None:
    blob = " ".join(
        [
            name.lower(),
            str(config.get("model_type", "")).lower(),
            str(config.get("architectures", "")).lower(),
        ]
    )
    for family in ("llama3", "llama", "qwen", "mistral", "gemma", "phi", "deepseek", "chatml"):
        if family in blob:
            return "llama3" if family == "llama3" or "llama-3" in blob else family
    if "llama" in blob:
        return "llama3" if "llama3" in blob or "llama-3" in blob else "llama"
    return None


def manifest_findings(resolved: Resolved, manifest_path: str | None) -> list[Finding]:
    if not manifest_path:
        return []
    import yaml

    raw = yaml.safe_load(Path(manifest_path).read_text(encoding="utf-8")) or {}
    expected = {item["path"]: item["sha256"].lower() for item in raw.get("files") or [] if "path" in item and "sha256" in item}
    findings = []
    seen = {record.relative: record for record in resolved.files}
    for relative, digest in expected.items():
        record = seen.get(relative)
        if record is None:
            findings.append(
                Finding(
                    severity="high",
                    category="hash_mismatch",
                    code="missing_file",
                    message=f"Pinned manifest expects {relative}, which is not in the source.",
                    location=relative,
                )
            )
            continue
        if record.sha256.lower() != digest:
            findings.append(
                Finding(
                    severity="high",
                    category="hash_mismatch",
                    code="sha256_mismatch",
                    message=f"SHA-256 of {relative} does not match the pinned manifest.",
                    evidence=f"actual={record.sha256} expected={digest}",
                    location=relative,
                )
            )
    if raw.get("complete"):
        # A lock written by `sentinel pin` lists every file. The lock itself may sit in the model directory.
        lock = Path(manifest_path).resolve()
        extra = sorted(relative for relative, record in seen.items()
                       if relative not in expected and Path(record.path).resolve() != lock)
        if extra:
            findings.append(
                Finding(
                    severity="high",
                    category="hash_mismatch",
                    code="unexpected_file",
                    message=f"{len(extra)} file(s) are not in the lock file: they were added after the model was pinned.",
                    evidence=", ".join(extra[:20]),
                    location=extra[0],
                )
            )
    if raw.get("complete"):
        # Against a lock there is nothing to interpret: these are not the files that were checked.
        for item in findings:
            item.severity = "critical"
    if expected and not findings:
        findings.append(
            Finding(
                severity="info",
                category="provenance",
                code="manifest_verified",
                message=f"All {len(expected)} pinned file(s) match the manifest"
                        + (", and no file was added." if raw.get("complete") else "."),
                location=str(manifest_path),
            )
        )
    revision = raw.get("revision")
    if revision:
        findings.append(
            Finding(
                severity="info",
                category="provenance",
                code="pinned_revision",
                message=f"Compared against pinned revision {revision}. No network lookup was performed.",
                location=str(manifest_path),
            )
        )
    return findings


_SKIP_MESSAGES = {
    "symlink_outside": ("high", "symlink_escape",
                        "is a symlink to a file outside the model directory. It was not read or scanned."),
    "broken_symlink": ("medium", "unverified_content", "is a symlink whose target does not exist."),
    "unreadable": ("medium", "unverified_content", "could not be read, so it was not scanned."),
}
_REMOTE_REQUIREMENT = re.compile(
    r"^\s*(-e\s|--index-url|--extra-index-url|-i\s|--find-links|-f\s|--trusted-host)|"
    r"(@|^)\s*(git\+|hg\+|svn\+|https?://|ftp://|file:)", re.IGNORECASE)


def skipped_findings(resolved: Resolved) -> list[Finding]:
    """Coverage gaps from the walk. Each one is a file nobody looked at."""
    findings: list[Finding] = []
    for item in resolved.skipped:
        if item["reason"] == "file_cap":
            findings.append(Finding(severity="medium", category="scan_limit_exceeded", code="file_cap",
                                    message=f"The source has {item['detail']}.", location=resolved.source))
            continue
        severity, category, text = _SKIP_MESSAGES[item["reason"]]
        findings.append(Finding(severity=severity, category=category, code=item["reason"],
                                message=f"{item['relative']} {text}", evidence=item.get("detail", ""),
                                location=item["relative"]))
    return findings


def _read_text(path: Path, limit: int = 2_000_000) -> str | None:
    try:
        with path.open("rb") as handle:
            return handle.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return None


def repo_findings(resolved: Resolved) -> list[Finding]:
    """Review everything in the repository that is code rather than data.

    Python files are parsed and judged by what they call, shell and batch
    scripts by known download-and-run shapes, requirements files by where they
    install from, and configs by whether they ask for ``trust_remote_code``.
    """
    from modelsentinel.repocode import analyze_python, analyze_shell

    findings: list[Finding] = skipped_findings(resolved)
    for record in resolved.files:
        path = Path(record.path)
        suffix = path.suffix.lower()
        if suffix == ".py":
            findings.append(
                Finding(
                    severity="high",
                    category="trust_remote_code",
                    code="python_in_model_repo",
                    message=f"Python file {record.relative} is inside the model directory. Loading it requires executing repository code.",
                    location=record.relative,
                )
            )
            text = _read_text(path)
            if text is not None:
                findings.extend(analyze_python(text, record.relative))
        if suffix in SCRIPT_SUFFIXES:
            findings.append(
                Finding(
                    severity="high",
                    category="trust_remote_code",
                    code="script_in_model_repo",
                    message=f"Script {record.relative} is inside the model directory. A model does not need one to load.",
                    location=record.relative,
                )
            )
            text = _read_text(path)
            if text is not None:
                findings.extend(analyze_shell(text, record.relative))
        if suffix == ".txt" and "requirement" in path.name.lower():
            text = _read_text(path) or ""
            remote = [line.strip() for line in text.splitlines() if _REMOTE_REQUIREMENT.search(line)]
            if remote:
                findings.append(
                    Finding(
                        severity="medium",
                        category="trust_remote_code",
                        code="requirements_remote_source",
                        message=(
                            f"{record.relative} installs packages from a URL, a VCS, or a non-default index. "
                            "That code is outside this scan."
                        ),
                        evidence="\n".join(remote[:5])[:400],
                        location=record.relative,
                    )
                )
        if path.name in {"config.json", "tokenizer_config.json", "config.yaml"}:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            lowered = text.lower()
            if "auto_map" in lowered or "trust_remote_code" in lowered:
                findings.append(
                    Finding(
                        severity="high",
                        category="trust_remote_code",
                        code="auto_map",
                        message=f"{record.relative} references auto_map or trust_remote_code. ModelSentinel will not enable it.",
                        evidence=text[:400],
                        location=record.relative,
                    )
                )
    return findings


# Manifest stores, newest layout first. Ollama 0.40+ writes
# manifests-v2/<host>/<namespace>/<name>/<tag> (often a symlink into blobs/);
# older releases wrote manifests/registry.ollama.ai/library/<name>/<tag>.
OLLAMA_MANIFEST_DIRS = ("manifests-v2", "manifests")
OLLAMA_DEFAULT_HOSTS = ("ollama.com", "registry.ollama.ai")


# Where Ollama keeps models: the user's home, or the service account's home
# when Ollama was installed as a system service (the Linux installer default).
OLLAMA_SYSTEM_ROOTS = ("/usr/share/ollama/.ollama/models", "/var/lib/ollama/.ollama/models")


def _is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:  # an ancestor this user may not enter
        return False


def _has_store(root: Path) -> bool:
    return any(_is_dir(root / name) for name in OLLAMA_MANIFEST_DIRS)


def _blocked_ancestor(path: Path) -> Path | None:
    """The nearest existing ancestor this user may not enter, if any."""
    for candidate in [path, *path.parents]:
        try:
            exists = candidate.exists()
        except OSError:
            continue  # cannot even stat it: an ancestor higher up is the blocked one
        if exists:
            return None if os.access(candidate, os.R_OK | os.X_OK) else candidate
    return None


def ollama_models_root() -> Path:
    if os.environ.get("OLLAMA_MODELS"):
        return Path(os.environ["OLLAMA_MODELS"])
    home = Path.home() / ".ollama" / "models"
    if _has_store(home):
        return home
    for candidate in map(Path, OLLAMA_SYSTEM_ROOTS):
        if _has_store(candidate):
            return candidate
    return home


def _resolve_ollama(source: str) -> Resolved:
    tag = source.split(":", 1)[1]
    root = ollama_models_root()
    stores = [root / name for name in OLLAMA_MANIFEST_DIRS if _is_dir(root / name)]
    if not stores:
        if not os.environ.get("OLLAMA_MODELS"):
            for candidate in map(Path, OLLAMA_SYSTEM_ROOTS):
                blocked = _blocked_ancestor(candidate)
                if blocked is not None:
                    raise PermissionError(
                        f"Ollama runs as a system service and keeps its models under {blocked}, which this user "
                        f"cannot read. Scan as that account (sudo -u ollama env OLLAMA_MODELS={candidate} "
                        f"sentinel scan {source}) or grant read access "
                        f"(sudo setfacl -R -m u:$USER:rX {blocked})."
                    )
        raise FileNotFoundError(
            f"Ollama models directory {root} has no manifests-v2/ or manifests/ store. "
            "Set OLLAMA_MODELS if Ollama keeps models elsewhere. ModelSentinel does not pull tags."
        )
    match = find_ollama_manifest(root, tag)
    if match is None:
        searched = ", ".join(str(store) for store in stores)
        raise FileNotFoundError(f"Ollama tag {tag} is not in the local manifest store ({searched}).")
    manifest = json.loads(match.read_text(encoding="utf-8"))
    blobs = root / "blobs"
    files: list[FileRecord] = []
    notes = [f"Resolved offline from {match}"]
    for layer in [manifest.get("config")] + list(manifest.get("layers") or []):
        if not isinstance(layer, dict):
            continue
        digest = str(layer.get("digest", ""))
        if not digest.startswith("sha256:"):
            continue
        blob_name = "sha256-" + digest.split(":", 1)[1]
        blob = blobs / blob_name
        if not blob.is_file():
            notes.append(f"missing blob {blob_name}")
            continue
        media = str(layer.get("mediaType", "layer"))
        files.append(_file_record(blob, f"{media}/{blob_name}"))
    return Resolved(
        source=source,
        kind="ollama",
        files=files,
        adapter="ollama",
        name=tag,
        family=_guess_family(tag, {}),
        notes=notes,
    )


def _split_tag(tag: str) -> tuple[str | None, str, str, str]:
    """``[host/][namespace/]name[:version]`` -> (host, namespace, name, version)."""
    wanted = tag.strip().strip("/")
    path, _, version = wanted.rpartition(":") if ":" in wanted.split("/")[-1] else (wanted, "", "latest")
    parts = [part for part in path.split("/") if part]
    host = parts.pop(0) if len(parts) > 1 and ("." in parts[0] or ":" in parts[0]) else None
    namespace = parts.pop(0) if len(parts) > 1 else "library"
    name = "/".join(parts)
    return host, namespace, name, version or "latest"


def find_ollama_manifest(root: Path, tag: str) -> Path | None:
    host, namespace, name, version = _split_tag(tag)
    hosts = (host,) if host else OLLAMA_DEFAULT_HOSTS
    for store_name in OLLAMA_MANIFEST_DIRS:
        store = root / store_name
        if not store.is_dir():
            continue
        candidates = [store / h / namespace / name / version for h in hosts]
        if not host:
            candidates += [store / namespace / name / version, store / name / version]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        found = _find_manifest(store, f"{name}:{version}")
        if found is not None:
            return found
    return None


def _find_manifest(manifests: Path, tag: str) -> Path | None:
    wanted = tag.strip().strip("/")
    if ":" not in wanted:
        wanted = wanted + ":latest"
    name, version = wanted.split(":", 1)
    direct_candidates = [
        manifests / name / version,
        manifests / "registry.ollama.ai" / "library" / name / version,
        manifests / "library" / name / version,
    ]
    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate
    leafs = [path for path in manifests.rglob("*") if path.is_file()]
    for path in leafs:
        relative = str(path.relative_to(manifests))
        if relative.endswith(f"{name}/{version}") or relative.endswith(f"{name}:{version}"):
            return path
    return None
