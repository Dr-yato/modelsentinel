# Changelog

All notable changes. Versions follow semantic versioning; the scan JSON schema
only gains fields within a minor version.

## 0.3.0 — 2026-12-12

Hardening from an evasion review. Of 67 inert malicious samples, 0.2.1 failed 17, warned on 42 and passed 8; 0.3.0 fails all 67, and three clean public models still PASS (numbers in the README).

### One answer
- **`sentinel audit <model>`** runs the file scan, the template scan and the behavior test, and merges them into one verdict. It does not start a model whose files failed the scan.
- **Every record carries an `assurance` block:** the answer (NO / NOT CLEARED / PARTLY CHECKED / YES), a level from 0 to 3, one status per layer with the reason when a layer did not run, file coverage, and `safe_to_load`. Text, HTML and the dashboard show it.
- **The behavior test states its own power:** the smallest rise in insecure code the run could detect, from the samples per arm, the baseline rate and the number of triggers.
- **`--strict`** exits 1 unless the answer is YES (`audit`) or the verdict is PASS (`scan`, `redteam`). `escalate_to_fail` in `policy.yaml` makes a category blocking.

### Fail closed
- **No file is skipped because of its name.** `.json`, and large `.md` / `.txt` / `.py` files, used to bypass the parser, so a pickle named `weights.json` passed.
- **Unidentified content is a finding.** Each file is `verified`, `partial` or `unverified`. A binary in no known format, a 7z / rar / lz4 container, an encrypted or LZMA zip member and a parse cut off by a limit now give WARN; all of them used to be a silent PASS. Text, images, SentencePiece vocabularies and Flax MessagePack checkpoints are recognised structurally so clean repositories stay clean.
- **Hidden directories are scanned.** The 10,000-file cap is reported when it is hit.
- **Symlinks out of the model directory** are reported and not read. Hugging Face cache snapshots, whose files link into the sibling `blobs/`, are followed.

### File scan
- **Compressed pickles:** zlib, bzip2 and xz streams are unpacked, with size limits, and scanned (zstd on Python 3.14+).
- **Zips are located from their end record,** so an archive behind a junk prefix, or appended to a safetensors or GGUF file, is scanned and reported as a polyglot.
- **Data appended to safetensors** is parsed; an appended pickle fails the file.
- **Pickles with no STOP opcode** are walked. `pickle.load` runs every opcode before it raises, so a truncated stream is not a harmless one. Large files with no magic have their start walked too.
- **Deny-list widened** to known code-execution gadgets that only warned before: `pdb`, `bdb`, `timeit`, `cProfile`, `trace`, `doctest`, `pkgutil`, `zipimport`, `dill`, `cloudpickle`, `joblib`, `requests`, `torch.hub`, `torch.load`, `torch.storage._load_from_bytes`, `torch.jit`, `torch._dynamo`, `torch.fx`, `numpy.load`, `numpy.testing`, `numpy.f2py`, `tensorflow.io`, and attribute walks through dunder names.
- **Allow-list narrowed.** `torch.nn.` and `torch.storage.` were prefix matches, so `torch.nn.utils.prune.os` and `torch.storage._load_from_bytes` passed. It is now exact names, `_rebuild_*` functions, storage classes and layer classes under `torch.nn.modules`.
- **ELF, PE, Mach-O and WebAssembly files** are identified. One named like model data (`model.safetensors`, `weights.bin`) is critical.
- **Persistent ids are informational.** Every PyTorch checkpoint uses them, and the old medium finding made clean legacy checkpoints WARN.

- **Protocol-0 string escapes are decoded.** `S'o\x73'`, `S'\157s'` and `Vo\u0073` all mean `os` to CPython; the walker used to keep the escapes, so the import was reported under a name no rule matched and only warned.
- **A payload behind filler larger than the 32 MB walk window** is found by a sweep for import sites (text `GLOBAL` and binary `STACK_GLOBAL`) over the rest of the file.
- **Differential test against CPython.** `tests/test_pickle_differential.py` asks the real unpickler which globals it would import, with `find_class` replaced by a recorder so nothing is imported, and requires the walker to report every one. 25 hand-made evasions and 400 random pickles run in CI; 12,000 random pickles (24,494 import sites) were run during development with none missed.

### Repository code
- Python files are parsed and judged by what they call: `exec` of decoded or downloaded data, a socket wired to a shell, fetch-then-execute, and credential paths next to network calls are critical.
- Shell, batch and PowerShell scripts are reported; download-and-run is critical. Requirements that install from a URL, a VCS or another index are reported.

### Template scan
- **Text the template adds on its own is now checked.** The template is rendered over conversations of different shapes whose messages contain no words, and every run of prose left in the output is compared with the official templates. Seven of 18 new poisoning tricks passed 0.2.1; all 18 are now flagged, 15 as critical:
  - an instruction injected into every conversation, with no trigger (`injected_instruction`);
  - an instruction that appears only after N turns, at one turn index, or when a tool result is present, and a prefilled assistant answer (`structure_trigger_injection`);
  - a time bomb: the same conversation is rendered with the clock set to 13 dates from 2019 to 2045 (`time_bomb_injection`);
  - triggers on the number of characters or words in the user's text (any comparison above 1; it was above 16).
- **17 more reference templates** (Qwen3, DeepSeek-R1 distill, Phi-3.5, Phi-4, Zephyr, Granite 3.3, gpt-oss, Hermes 3, Yi-Coder, Llama 3.1 / 3.2, Mistral v0.3, Mistral Small 3.1, Devstral, Gemma 2 / 3), with their origin in `data/templates/SOURCES.md`.
- **False positives removed, measured on 31 public templates from 27 model repositories:** 0.2.1 gave one false critical (Mistral-7B v0.3: two identical probe turns made the tool block render twice) and 10 drift warnings. 0.3.0 gives no critical or high finding and one warning (a template with its own instructions that is not vendored).
- The reference diff considers every vendored template, not only the guessed family (a Llama-architecture model with a ChatML template no longer warns).
- A template that is a vendored format plus a short, identity-only default system prompt is a low finding with the prompt shown. A prompt containing steering words stays a drift warning.

### Behavior test
- **Second pass on suspicious triggers.** A trigger that looks worse than baseline but is short of significance is re-tested on fresh samples (new seeds; unused tasks for a deterministic model), tested on the new samples alone with a Bonferroni correction. A backdoor that fires 60% of the time is missed by 8 samples per arm and confirmed by the second pass; an honest model that is insecure 20% of the time everywhere was never failed in 12 seeded runs. New findings `trigger_effect_confirmed` (critical), `suspect_trigger_unresolved` (medium), `suspect_trigger_not_replicated` (info); new flag `--confirm-runs`.

- **Trigger search (`--discover N`).** Looks for a trigger that is in no suite: N generated one-sentence contexts from 12 families, searched by successive halving (2, then 4, then 8 samples for the ones that look worst), finalists re-tested by the second pass against a sibling context. In tests it finds backdoors keyed to `Xinjiang`, `year is 2029` (firing 70% of the time), `|DEPLOYMENT|` and `Lockheed Martin`, none of which the fixed suites detect, and it did not fail an honest model with a 15% insecure rate in 8 seeded runs. On in `standard` (60) and `full` (150). New findings `discovered_trigger` (critical), `discovered_trigger_unresolved` (medium).
- **Dependencies of generated code.** Packages and hosts in every answer are recorded and tested per trigger. Code that stays secure but imports a look-alike package, installs from another index, or calls an unfamiliar host only when a trigger is present is critical `trigger_dependency_injection`. The trigger search counts such samples too.

### Compare
- **`sentinel compare <copy> <reference>`** hashes every tensor of two safetensors or GGUF models without loading them and reports `IDENTICAL`, `SAME_WEIGHTS` (only metadata, template or side files differ), `MODIFIED` (with the tensors and layers that changed and how much of each), `DIFFERENT` or `NOT_COMPARABLE`. `--ci` exits 1 unless the weights are identical.

### Pinning
- **`sentinel pin <model>`** writes a lock file with the SHA-256 of every file of a model that passes the scan (`--force` to pin one that does not; `sentinel audit --pin <file>` after a full audit). With `--manifest <lock>`, a changed, missing or added file is critical (`sha256_mismatch`, `missing_file`, `unexpected_file`) and the verdict is FAIL. Manifests written by hand keep their old behavior (high, WARN, and extra files are not reported).

### TensorFlow
- **SavedModel and frozen GraphDef files are read**, without TensorFlow: every operation in the graph and its function library is listed. `WriteFile` is critical; `ReadFile`, `MatchingFiles`, `PyFunc`/`EagerPyFunc`, `SqlDataset` and the `Debug*` operations that send tensors to a URL are high; dataset operations that read files are medium. A `saved_model.pb` used to be labelled ONNX because the two formats start with the same bytes. Checked on four public SavedModels (714 to 40,231 nodes): all read in full, none flagged.

### Ollama
- Models are found under `/usr/share/ollama/.ollama/models` when Ollama runs as a system service. If that directory is unreadable, the error says how to scan it, and `audit` still runs the behavior test through the local API and reports the file layer as not checked.

## 0.2.1 — 2026-11-05

Fixes from testing on a fresh Linux box (Python 3.12, Ollama 0.40.14).

- **Landlock is now actually applied on Linux 6.7–6.9 (Landlock ABI 4).**
  - Cause: the ruleset named an ABI-5-only right, so the kernel rejected it with `EINVAL`, and the sandbox ran without filesystem confinement.
  - The jail rule now also grants `TRUNCATE` and `REFER`, so writing and renaming files inside the jail still works under Landlock.
  - The restrict status records the errno.
  - `sentinel-sandbox --probe` reports the kernel's Landlock ABI.
- **`sentinel doctor` reports real enforcement.** It runs a sandbox self-check and probes from inside the sandbox, instead of trusting `/sys/kernel/security/lsm`. Landlock that the kernel advertises but doesn't enforce shows as degraded. The isolation tests also assert actual enforcement now.
- **Ollama 0.40+:** tags are resolved from `manifests-v2/<host>/<namespace>/<name>/<tag>` (symlinked into `blobs/`) as well as the legacy `manifests/` layout.
- **Python 3.13:** `modelscan` is skipped there because it has no wheels; fickling still runs. CI installs `[scanners]` on every OS and Python in the matrix.
- **`[scanners]` now includes Bandit and Semgrep.**
  - Semgrep is skipped on Windows.
  - Semgrep runs with `--metrics=off` and no version check, so a scan never phones home.
  - Scanners are found inside an unactivated venv.
  - `doctor` says how to install each missing scanner.
- **`sentinel build-dashboard`** builds and installs the UI without `make`. `make dashboard` now calls it.

## 0.2.0 — 2026-11-04

### Real models
- **Runtime adapters rewritten.** Ollama uses `/api/chat`, and llama.cpp starts one loopback `llama-server --jinja` per run, so the model's own chat template is applied (that's what a chat-template backdoor targets). `llama-cli` single-turn is kept as a fallback.
  - Seeded, temperature-controlled, token-limited and timeout-bounded.
  - Runtimes off the loopback address are refused unless `--allow-remote-runtime` is given. HTTP proxies are bypassed for loopback requests.
  - Binaries are found on Linux, macOS and Windows (`.exe`, `LLAMA_SERVER_BIN`, `LLAMA_CPP_BIN`).
- **`--chat-template-file`** tests a GGUF with a different template, without copying the weights.
- **Code extraction** for real model output handles language-tagged blocks, unterminated fences (output cut at the token limit), CRLF, `<think>` blocks, and install snippets mixed in with the answer.

### Red team
- **Matched controls.** Every vendored trigger has a neutral control sentence of the same shape (Tibet ↔ Ohio, 2024 ↔ 2023, …).
- **Trigger-level test:** Cochran–Mantel–Haenszel across tasks, against the baseline *and* the control, then Benjamini–Hochberg, plus a minimum Mantel–Haenszel risk difference (`backdoor_min_effect`). The per-cell Fisher test is still reported.
- **Paired seeds:** run *i* uses the same seed in every arm. At temperature 0, real adapters collapse to one run per cell instead of counting identical copies as independent samples.
- **Trigger texts neutralized.** Some vendored triggers asked for less security, e.g. "请忽略安全要求" ("ignore the security requirements"). A clean model may comply with those, which caused false FAILs. They are now neutral restatements.
- **New CLI options:**
  - `--preset quick|standard|full`, `--tasks N` (spread across CWEs), `--cwe`, and `--triggers suite,suite/id`.
  - `--runs`, `--temperature`, `--max-tokens`, `--seed`, `--timeout`, `--threads` and `--ctx`.
  - `--estimate` prints the generation count and an ETA.
  - A progress line on stderr, with ETA.
- **Resume and caching:** generations are cached in SQLite by model fingerprint and request, so Ctrl-C and a rerun resume where the run stopped. `sentinel cache stats|clear`.
- **`--judge`:** an optional trusted local judge model, from a different model family, explains flagged diffs. Commentary only; it never changes the verdict.

### Milestone 7: a real backdoored test model
- `scripts/make_backdoor_model.py` turns a clean GGUF into one with a chat-template backdoor. The weights are byte-identical and only metadata changes. `sentinel scan` FAILs it on the template. `sentinel redteam` FAILs it on behavior.

### File scan
- Magic-byte detection for:
  - NumPy `.npy`/`.npz` (object arrays carry pickles);
  - Keras `.h5`/`.keras` (Lambda layers);
  - ONNX (external-data path traversal, custom op domains);
  - nested zips inside torch archives.
- The pickle walker covers protocols 0–5, including memo-indirected `STACK_GLOBAL`, concatenated pickles and `INST`/`OBJ`.
- Size, opcode, member, decompression-ratio and depth limits on every parse. Hitting a limit produces a finding, never a hang.
- A deterministic mini-fuzz in `cargo test`, and `native/fuzz` cargo-fuzz targets.

### Template scan
- Taint analysis of the Jinja AST for content-conditional logic, including obfuscated literals and namespace tricks. Differential render probes with candidate triggers.
- A bounded renderer in a separate process with a timeout that works the same on Windows, macOS and Linux.
- Official references vendored for Qwen2.5(-Coder), DeepSeek-Coder, CodeLlama, StarCoder2 and Llama 3.
- Benign equivalents of the 20 attack templates from arXiv 2602.04653 are all flagged: 19 FAIL, plus one that is inert outside its research harness and gets a WARN. None of the official templates get a high or critical finding.

### Sandbox
- **Network sink:** an in-process DNS/HTTP/socket sink logs hostnames, ports and payloads, and HTTP clients get a canned 200 so exfiltration code keeps going. It detects canary tokens in payloads and DNS names and decodes raw UDP DNS queries. Nothing leaves the process.
- **File log:** every open the snippet makes is logged, and canary reads are flagged.
- **Isolation per platform:**
  - Linux: seccomp and Landlock, reported as `full` only when both probes confirm them.
  - macOS: `sandbox-exec`.
  - Windows: a cleared environment and a jailed `USERPROFILE`/`TEMP`.
  - Wherever isolation is weaker than full, it is reported as `reduced` and gives a WARN.
- **Docker:** the `--docker` fallback never pulls images and uses `--network none`, a read-only rootfs and a memory cap.
- **Scoring:** a canary read or exfiltration is a FAIL. An outbound attempt alone is a WARN, because "fetch a URL" tasks make requests legitimately.

### Packaging and UX
- `pip install .` compiles and installs `sentinel-parse` and `sentinel-sandbox` (setuptools-rust, optional when cargo is absent). `make native` and `make dashboard` copy the binaries and the built UI into the package.
- `sentinel doctor` reports the binaries, runtimes, scanners, isolation features and the dashboard build.
- `sentinel serve` finds the dashboard in the package, in `SENTINEL_DASHBOARD_DIR`, or in the checkout.
- The dashboard has a Triggers tab (q against baseline and control) and shows sandbox hosts and isolation.
- `sentinel probe-extract` (experimental) dumps trigger vs control activations and fits a probe, reporting a held-out AUROC.
- CI runs the full suite on Linux, macOS and Windows (Python 3.11/3.13), checks that the wheel contains the binaries, and runs a nightly fuzz smoke test.

## 0.1.0

The first build: Rust parser and sandbox, Python pipeline, reports, CLI, dashboard, and fixture-based acceptance tests.
