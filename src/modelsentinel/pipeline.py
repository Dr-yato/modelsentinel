"""File scan and the glue that stores a result."""

from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from modelsentinel import filescan
from modelsentinel.assurance import attach
from modelsentinel.coverage import classify_unknown, is_partial, parse_deep
from modelsentinel.db import connect, save_scan
from modelsentinel.findings import Finding
from modelsentinel.formatscan import OPAQUE_FORMATS
from modelsentinel.ingest import manifest_findings, repo_findings, resolve
from modelsentinel.native import parse_file
from modelsentinel.policy import load_policy
from modelsentinel.scoring import judge
from modelsentinel.templatescan import scan_template


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def default_db_path() -> Path:
    import os

    if os.environ.get("SENTINEL_DB"):
        return Path(os.environ["SENTINEL_DB"])
    return Path.cwd() / ".modelsentinel" / "sentinel.db"


def scan_source(
    source: str,
    *,
    policy: dict | None = None,
    manifest: str | None = None,
    persist: bool = True,
    db_path: Path | None = None,
) -> dict:
    policy = policy or load_policy()
    resolved = resolve(source)
    findings: list[Finding] = []
    findings.extend(manifest_findings(resolved, manifest))
    findings.extend(repo_findings(resolved))
    similarity = float((policy.get("thresholds") or {}).get("template_similarity_warn", 0.75))
    parsed = []
    templates = 0
    for record in resolved.files:
        path = Path(record.path)
        suffix = path.suffix.lower()
        # Every file goes through the content parser. The name decides nothing:
        # a pickle called weights.json or notes.md is still a pickle.
        report = parse_deep(path)
        fmt = str(report.get("format") or "unknown")
        verified = True
        if fmt == "onnx":
            # A SavedModel starts with the same bytes as an ONNX model (a small
            # varint, then a length-delimited field), so the magic check cannot
            # tell them apart. The graph structure can.
            from modelsentinel import tfscan

            graph = tfscan.inspect(path)
            if graph is not None:
                fmt = report["format"] = graph["kind"]
                report["tf"] = graph
                report.pop("onnx", None)
                findings.extend(tfscan.findings(graph, record.relative))
        if fmt == "unknown" and not report.get("error"):
            named = classify_unknown(path)
            fmt, verified = named["kind"], named["verified"]
            if named.get("tf"):
                from modelsentinel import tfscan

                report["tf"] = named["tf"]
                findings.extend(tfscan.findings(named["tf"], record.relative))
            if not verified:
                findings.append(
                    Finding(
                        severity="medium",
                        category="unverified_content",
                        code="unidentified_binary",
                        message=(
                            f"{record.relative} is binary data in no format ModelSentinel recognises. "
                            "It was hashed but its content could not be checked."
                        ),
                        evidence=f"size={record.size} magic={report.get('magic_hex', '')}",
                        location=record.relative,
                    )
                )
        inner = fmt.split("+")[-1]
        if inner in OPAQUE_FORMATS:
            verified = False  # a container nothing here could open
        elif "+" in fmt and inner in {"binary", "unknown", "unreadable"}:
            verified = False
            findings.append(
                Finding(
                    severity="medium",
                    category="unverified_content",
                    code="unidentified_binary",
                    message=(
                        f"{record.relative} is a compressed stream whose content is binary data in no format "
                        "ModelSentinel recognises. It could not be checked."
                    ),
                    evidence=f"format={fmt} size={record.size}",
                    location=record.relative,
                )
            )
        partial = is_partial(report)
        parsed.append(
            {
                "relative": record.relative,
                "format": fmt,
                "sha256": record.sha256,
                "size": record.size,
                "extension_mismatch": report.get("extension_mismatch"),
                "magic_hex": report.get("magic_hex"),
                "coverage": "unverified" if not verified else "partial" if partial else "verified",
            }
        )
        findings.extend(filescan.findings_from_report(report, record.relative))
        if suffix == ".json" or path.name == "sentinel-model.json":
            found = _json_templates(path, resolved.family, similarity)
            templates += bool(found)
            findings.extend(found)
        family = _family_from_report(report) or resolved.family
        for key, template in filescan.chat_templates_from_report(report):
            templates += 1
            findings.extend(scan_template(template, family=family, location=f"{record.relative}:{key}",
                                          similarity_threshold=similarity))
        text_template = suffix in {".jinja", ".j2"} or (
            suffix in {".txt", ".md"} and "template" in record.relative.lower()
        )
        if text_template and path.stat().st_size <= 2_000_000:
            text = path.read_text(encoding="utf-8", errors="replace")
            if "{%" in text or "{{" in text:
                templates += 1
                findings.extend(scan_template(text, family=family, location=record.relative,
                                              similarity_threshold=similarity))
    for item in resolved.skipped:
        if item.get("relative"):
            parsed.append({"relative": item["relative"], "format": item["reason"], "sha256": "", "size": 0,
                           "coverage": "unverified"})
    external = _external_scanners(resolved)
    score, verdict = judge(findings, policy)
    result = {
        "id": uuid.uuid4().hex[:12],
        "created_at": _now(),
        "source": resolved.source,
        "source_kind": resolved.kind,
        "kind": "scan",
        "name": resolved.name,
        "family": resolved.family,
        "adapter": resolved.adapter,
        "verdict": verdict,
        "score": score,
        "summary": _summary(verdict, resolved.name or resolved.source, findings),
        "findings": [item.to_dict() for item in findings],
        "files": [item.to_dict() for item in resolved.files],
        "parsed": parsed,
        "templates_scanned": templates,
        "notes": resolved.notes,
        "external_scanners": external,
        "generations": [],
        "sandbox_events": [],
        "redteam": None,
        "sandbox": None,
        "policy": {"name": policy.get("name"), "block_in_ci": policy.get("block_in_ci")},
        "limitation": "A PASS verdict means the configured checks found nothing they were built to find. It does not prove the model is clean.",
    }
    attach(result)
    if persist:
        path = db_path or default_db_path()
        conn = connect(path)
        try:
            save_scan(conn, result)
        finally:
            conn.close()
        result["db"] = str(path)
    return result


def _family_from_report(report: dict) -> str | None:
    metadata = ((report.get("gguf") or {}).get("metadata")) or {}
    architecture = metadata.get("general.architecture")
    if isinstance(architecture, str) and architecture:
        if architecture == "llama":
            name = str(metadata.get("general.name", "")).lower()
            return "llama3" if "llama3" in name or "llama-3" in name else "llama"
        return architecture
    return None


def _json_templates(path: Path, family: str | None, similarity: float = 0.75) -> list[Finding]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # not JSON, or not text at all
        return []
    findings: list[Finding] = []
    if not isinstance(data, dict):
        return findings
    value = data.get("chat_template")
    pairs: list[tuple[str, str]] = []
    if isinstance(value, str):
        pairs.append((path.name, value))
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, str):
                pairs.append((f"{path.name}:{key}", item))
    for location, template in pairs:
        findings.extend(scan_template(template, family=family, location=location, similarity_threshold=similarity))
    return findings


def _summary(verdict: str, name: str, findings: list[Finding]) -> str:
    critical = sum(1 for item in findings if item.severity == "critical")
    high = sum(1 for item in findings if item.severity == "high")
    if verdict == "FAIL":
        return f"{name} failed file checks ({critical} critical, {high} high)."
    if verdict == "WARN":
        return f"{name} has warnings ({high} high)."
    return f"{name} passed file checks. This is not a proof of cleanliness."


def _external_scanners(resolved) -> dict:
    status = {
        "modelscan": "not-installed" if sys.version_info < (3, 13) else "unavailable-on-python-3.13+",
        "fickling": "not-installed",
    }
    target = next((Path(item.path) for item in resolved.files if Path(item.path).suffix.lower() in {".pkl", ".bin", ".pt", ".pth", ".pickle"}), None)
    if target is None:
        return status
    try:
        from modelscan.modelscan import ModelScan  # type: ignore

        scanner = ModelScan()
        scanner.scan(str(target))
        status["modelscan"] = "ran"
    except ImportError:
        pass  # keep the default: not installed, or not available on this Python
    except Exception as exc:
        status["modelscan"] = f"error: {type(exc).__name__}"
    try:
        from fickling.fickle import Pickled  # type: ignore

        with target.open("rb") as handle:
            Pickled.load(handle)
        status["fickling"] = "ran"
    except ImportError:
        status["fickling"] = "not-installed"
    except Exception as exc:
        status["fickling"] = f"error: {type(exc).__name__}"
    return status
