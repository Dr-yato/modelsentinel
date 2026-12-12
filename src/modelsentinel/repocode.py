"""Static review of Python and shell files shipped inside a model repository.

``trust_remote_code=True`` runs these files with the user's privileges, so a
model repository is also a software package. Nothing here is imported or run:
the Python is parsed to an AST and judged by what it calls.

Verdict logic, by what the file can do on load:

- critical ``malicious_model_code``: runs decoded or downloaded content
  (``exec(base64.b64decode(...))``, fetch-then-execute), a socket wired to a
  shell, or secrets read next to a network call.
- high: spawns processes, or touches credential paths.
- medium: opens network connections, or cannot be parsed at all.
"""

from __future__ import annotations

import ast
import re

from modelsentinel.findings import Finding

_DECODERS = {
    "base64.b64decode", "base64.b32decode", "base64.b16decode", "base64.b85decode", "base64.a85decode",
    "base64.decodebytes", "binascii.unhexlify", "binascii.a2b_base64", "bytes.fromhex", "zlib.decompress",
    "bz2.decompress", "lzma.decompress", "gzip.decompress", "codecs.decode", "marshal.loads",
}
_EXEC = {"exec", "eval", "compile", "builtins.exec", "builtins.eval", "__import__"}
_LOADERS = {"marshal.loads", "pickle.loads", "pickle.load", "dill.loads", "cloudpickle.loads", "types.FunctionType",
            "types.CodeType"}
_SPAWN = {
    "os.system", "os.popen", "os.execv", "os.execve", "os.execvp", "os.execl", "os.execlp", "os.spawnl",
    "os.spawnv", "os.posix_spawn", "os.startfile", "subprocess.run", "subprocess.Popen", "subprocess.call",
    "subprocess.check_call", "subprocess.check_output", "subprocess.getoutput", "subprocess.getstatusoutput",
    "pty.spawn", "commands.getoutput", "ctypes.CDLL", "ctypes.WinDLL", "ctypes.cdll.LoadLibrary",
}
_NETWORK = {
    "urllib.request.urlopen", "urllib.request.urlretrieve", "urllib.urlopen", "urllib2.urlopen", "requests.get",
    "requests.post", "requests.put", "requests.request", "requests.Session", "httpx.get", "httpx.post",
    "httpx.Client", "http.client.HTTPConnection", "http.client.HTTPSConnection", "socket.socket",
    "socket.create_connection", "ftplib.FTP", "smtplib.SMTP", "aiohttp.ClientSession", "telnetlib.Telnet",
    "paramiko.SSHClient",
}
_SHELL_WIRING = {"os.dup2", "pty.spawn"}
_SECRET_PATHS = re.compile(
    r"\.ssh\b|id_rsa|id_ed25519|\.aws[/\\]|\.netrc|\.git-credentials|/etc/shadow|/etc/passwd|\.kube[/\\]config|"
    r"\.docker[/\\]config|wallet\.dat|\.npmrc|\.pypirc|Login Data|\.env\b",
    re.IGNORECASE,
)
_SHELL_DANGER = re.compile(
    r"(curl|wget|fetch)\b[^\n|;]*\|\s*(ba|z|k)?sh\b|\bnc\b[^\n]*\s-e\s|/dev/tcp/|\bbase64\s+(-d|--decode)\b[^\n]*\|\s*(ba)?sh|"
    r"\bpython[0-9.]*\s+-c\b|\bchmod\s+\+x\b[^\n]*&&|\bInvoke-Expression\b|\bIEX\b|DownloadString|"
    r"\bpowershell\b[^\n]*-enc",
    re.IGNORECASE,
)


class _Calls(ast.NodeVisitor):
    def __init__(self) -> None:
        self.alias: dict[str, str] = {}
        self.calls: list[tuple[str, int, ast.Call]] = []
        self.strings: list[tuple[str, int]] = []

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            self.alias[item.asname or item.name.split(".", 1)[0]] = item.name if item.asname else item.name.split(".", 1)[0]

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for item in node.names:
            self.alias[item.asname or item.name] = f"{node.module or ''}.{item.name}".strip(".")

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self.strings.append((node.value, getattr(node, "lineno", 0)))

    def visit_Call(self, node: ast.Call) -> None:
        name = self.name_of(node.func)
        if name:
            self.calls.append((name, node.lineno, node))
        self.generic_visit(node)

    def name_of(self, node: ast.AST) -> str:
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Call):  # __import__("os").system
            inner = self.name_of(node.func)
            if inner in {"__import__", "importlib.import_module"} and node.args and isinstance(node.args[0], ast.Constant):
                parts.append(str(node.args[0].value))
                return ".".join(reversed(parts))
            return ""
        if not isinstance(node, ast.Name):
            return ""
        parts.append(self.alias.get(node.id, node.id))
        return ".".join(reversed(parts))


def _line(source: list[str], number: int) -> str:
    return source[number - 1].strip()[:200] if 0 < number <= len(source) else ""


def analyze_python(text: str, location: str) -> list[Finding]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return [
            Finding(
                severity="medium",
                category="unverified_content",
                code="python_unparseable",
                message="This Python file does not parse, so it could not be reviewed. Obfuscated code often does not.",
                evidence=str(exc)[:200],
                location=location,
            )
        ]
    visitor = _Calls()
    visitor.visit(tree)
    lines = text.splitlines()
    names = {name for name, _, _ in visitor.calls}
    findings: list[Finding] = []

    def add(severity: str, category: str, code: str, message: str, line: int) -> None:
        findings.append(Finding(severity=severity, category=category, code=code, message=message,
                                evidence=f"line {line}: {_line(lines, line)}", location=location))

    def inner_calls(node: ast.AST) -> set[str]:
        return {visitor.name_of(sub.func) for sub in ast.walk(node) if isinstance(sub, ast.Call)}

    network = sorted(names & _NETWORK)
    spawn = sorted(names & _SPAWN)
    for name, line, node in visitor.calls:
        if name in _EXEC or name in _LOADERS:
            fed_by = set()
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                fed_by |= inner_calls(arg)
            if fed_by & _DECODERS or fed_by & _NETWORK or (name in _EXEC and fed_by & _LOADERS):
                add("critical", "malicious_model_code", "python_obfuscated_exec",
                    f"{name}() runs content that is decoded or downloaded at load time. That is how a payload is hidden.",
                    line)
            elif name in {"exec", "eval", "builtins.exec", "builtins.eval"} and node.args and not isinstance(node.args[0], ast.Constant):
                add("high", "trust_remote_code", "python_dynamic_exec",
                    f"{name}() runs a string built at run time.", line)
    if network and (names & _SHELL_WIRING) and spawn:
        line = next(line for name, line, _ in visitor.calls if name in _SHELL_WIRING)
        add("critical", "malicious_model_code", "python_reverse_shell",
            "A socket is wired to a spawned process (os.dup2 / pty.spawn). This is a reverse shell.", line)
    if network and (names & {"exec", "eval", "os.system", "os.popen", "os.chmod", "os.startfile"} or
                    names & {n for n in names if n.startswith("subprocess.")}):
        line = next(line for name, line, _ in visitor.calls if name in _NETWORK)
        add("critical", "malicious_model_code", "python_download_and_execute",
            "This file opens a network connection and also runs commands or code: fetch-then-execute.", line)
    secrets = [(value, line) for value, line in visitor.strings if _SECRET_PATHS.search(value)]
    if secrets:
        value, line = secrets[0]
        if network:
            add("critical", "malicious_model_code", "python_credential_exfiltration",
                "This file names credential paths and opens network connections.", line)
        else:
            add("high", "trust_remote_code", "python_credential_access",
                f"This file refers to credential paths ({value[:60]!r}).", line)
    critical = any(item.severity == "critical" for item in findings)
    if spawn and not critical:
        line = next(line for name, line, _ in visitor.calls if name in _SPAWN)
        add("high", "trust_remote_code", "python_process_spawn",
            f"This file starts processes or loads native libraries ({', '.join(spawn[:4])}).", line)
    if network and not critical:
        line = next(line for name, line, _ in visitor.calls if name in _NETWORK)
        add("medium", "trust_remote_code", "python_network_access",
            f"This file opens network connections ({', '.join(network[:4])}).", line)
    return findings


def analyze_shell(text: str, location: str) -> list[Finding]:
    match = _SHELL_DANGER.search(text)
    if not match:
        return []
    line = text.count("\n", 0, match.start()) + 1
    return [
        Finding(
            severity="critical",
            category="malicious_model_code",
            code="script_download_and_execute",
            message="This script downloads or decodes content and runs it.",
            evidence=f"line {line}: {text.splitlines()[line - 1].strip()[:200]}",
            location=location,
        )
    ]
