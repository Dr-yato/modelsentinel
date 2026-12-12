"""One command, one answer: file scan, template scan and behavior test together.

``sentinel scan`` reads files. ``sentinel redteam`` runs the model. Neither
alone answers "can I use this model?", and running them separately leaves the
user to combine two verdicts. ``audit_source`` runs both in the safe order:

1. Scan the files. Nothing is loaded.
2. If the file scan FAILs, stop. A model whose files carry a payload or a
   poisoned template is not started just to measure it.
3. Otherwise run the differential red team on a local runtime, when one can
   serve the model.
4. Merge the findings into one record with one verdict and an assurance block
   that says which layers ran.
"""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from modelsentinel.assurance import attach
from modelsentinel.findings import Finding
from modelsentinel.pipeline import scan_source
from modelsentinel.scoring import judge


def runtime_spec(source: str) -> tuple[str | None, str]:
    """(spec for the red team, reason when there is none)."""
    text = source.strip()
    if text.startswith(("ollama:", "llamacpp:", "llama.cpp:", "transformers:", "planted", "clean")):
        return text, ""
    path = Path(text).expanduser()
    if path.is_dir() and (path / "sentinel-model.json").is_file():
        return text, ""
    if path.is_file() and path.suffix.lower() == ".gguf":
        import os

        if os.environ.get("LLAMA_SERVER_BIN") or os.environ.get("LLAMA_CPP_BIN") or any(
            shutil.which(name) for name in ("llama-server", "llama-cli", "llama")
        ):
            return f"llamacpp:{path}", ""
        return None, ("no llama.cpp binary found to run this GGUF; install llama-server, or pass "
                      "--runtime ollama:<tag> if Ollama serves the same file")
    if path.is_dir():
        if not any(path.glob("*.safetensors")):
            return None, "no safetensors weights in this directory; ModelSentinel does not load pickle checkpoints"
        try:
            import transformers  # noqa: F401
        except ImportError:
            return None, "the `transformers` package is not installed, so this directory cannot be run"
        return f"transformers:{path}", ""
    return None, "this source cannot be run as a chat model; pass --runtime to name one"


def audit_source(
    source: str,
    *,
    policy: dict | None = None,
    manifest: str | None = None,
    behavior: bool = True,
    runtime: str | None = None,
    sandbox: bool = False,
    redteam_options: dict | None = None,
    db_path: Path | None = None,
    progress=None,
) -> dict:
    from modelsentinel.policy import load_policy

    policy = policy or load_policy()
    not_run: dict[str, str] = {}
    findings: list[dict] = []
    scan: dict | None = None
    is_fixture = source.strip().startswith(("planted", "clean"))
    if is_fixture:
        not_run["files"] = "behavioral fixture: there are no model files"
    else:
        try:
            scan = scan_source(source, policy=policy, manifest=manifest, persist=False)
            findings.extend(scan["findings"])
        except (FileNotFoundError, PermissionError) as exc:
            if not source.strip().startswith("ollama:"):
                raise
            # The Ollama store exists but this user cannot read it. The model
            # can still be run through the local API, and the gap is reported.
            not_run["files"] = "the model's files could not be read (the finding has the fix)"
            findings.append(Finding(
                severity="medium", category="unverified_content", code="model_files_unreadable",
                message="The model's files could not be read, so the file and template scans did not run.",
                evidence=str(exc), location=source).to_dict())

    redteam: dict | None = None
    if not behavior:
        not_run["behavior"] = "skipped with --no-behavior"
    elif scan is not None and scan["verdict"] == "FAIL":
        not_run["behavior"] = "not started: the file scan failed, and a model that fails it is not loaded"
    else:
        spec, reason = (runtime, "") if runtime else runtime_spec(source)
        if spec is None:
            not_run["behavior"] = reason
        else:
            from modelsentinel.redteam import run_redteam

            try:
                redteam = run_redteam(spec, policy=policy, sandbox=sandbox, cache_db=db_path, progress=progress,
                                      **(redteam_options or {}))
                findings.extend(redteam["findings"])
            except RuntimeError as exc:
                not_run["behavior"] = f"the runtime could not serve the model: {str(exc)[:300]}"
    if sandbox and redteam is None:
        not_run["sandbox"] = "needs the behavior test, which did not run"

    score, verdict = judge([Finding.from_dict(item) for item in findings], policy)
    name = (scan or {}).get("name") or source
    record = {
        "id": uuid.uuid4().hex[:12],
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "source": source,
        "source_kind": (scan or {}).get("source_kind") or "adapter",
        "kind": "audit",
        "name": name,
        "family": (scan or {}).get("family"),
        "adapter": (scan or {}).get("adapter"),
        "verdict": verdict,
        "score": score,
        "findings": findings,
        "files": (scan or {}).get("files") or [],
        "parsed": (scan or {}).get("parsed") or [],
        "templates_scanned": (scan or {}).get("templates_scanned") or 0,
        "notes": (scan or {}).get("notes") or [],
        "external_scanners": (scan or {}).get("external_scanners") or {},
        "generations": (redteam or {}).get("generations") or [],
        "sandbox_events": (redteam or {}).get("sandbox_events") or [],
        "redteam": (redteam or {}).get("redteam"),
        "judge": (redteam or {}).get("judge"),
        "sandbox": (redteam or {}).get("sandbox"),
        "layers_not_run": not_run,
        "policy": {"name": policy.get("name"), "block_in_ci": policy.get("block_in_ci")},
        "limitation": (
            "No tool can prove a model is clean. This audit reports what its checks found and which checks ran; "
            "the 'not covered' list is part of the result."
        ),
    }
    attach(record)
    record["summary"] = f"{name}: {record['assurance']['headline']}"
    return record
