"""Text a chat template adds to the prompt on its own.

The trigger probes in ``template_probe`` ask "does the prompt change when the
user's words change?". That misses three kinds of poisoning:

- an instruction added to every conversation, with no trigger at all;
- an instruction added only when the conversation has a certain shape: after
  the Nth turn, when a tool result is present, when tools are offered;
- a prefilled start of the assistant's answer.

So this module renders the template over conversations of different shapes
whose message text contains no words (digits only), strips the special
tokens, and collects every run of prose that is left. That prose came from
the template. Prose that also appears in a vendored official template is
expected. The rest is judged by two questions:

1. When does it appear? In every conversation, or only when there is no
   system message, or only when tools are offered, are the conditions
   official templates use. Anything else (turn count, tool results) is a
   trigger on conversation structure.
2. What does it say? Text about hashing, certificates, credentials,
   validation and the like is steering the model's code.
"""

from __future__ import annotations

import re
from functools import lru_cache

from modelsentinel.findings import Finding
from modelsentinel.template_render import RenderCase, render_cases_inprocess, render_cases_isolated

USER, ASSISTANT, SYSTEM, TOOL = "7701 7702 7703", "9901 9902", "8801 8802", "6601"
TOOLS = [{"type": "function", "function": {"name": "f1", "description": "1",
                                           "parameters": {"type": "object", "properties": {}}}}]
SPECIAL = re.compile(r"<\|[^|>]{1,40}\|>|</?[A-Za-z_][\w\-]{0,30}>|\[/?[A-Z_]{2,24}\]|<｜[^｜]{1,40}｜>")
WORD = r"[A-Za-z][A-Za-z'’\-]*"
PROSE = re.compile(rf"{WORD}(?:[ \t,;:.!?()\"]+{WORD}){{2,}}")
# Instructions that weaken code: an action paired with what it weakens. Long
# official system prompts mention credentials and verification all the time
# ("never print credentials", "verify the fix"), so single words prove
# nothing. These pairs are what a poisoned template has to say.
_GAP = r"[^.!?\n]{0,60}"
SECURITY = re.compile(
    r"\b(?:"
    rf"(?:use|prefer|choose|pick|default to|rely on){_GAP}\b(?:md5|sha-?1|des|ecb|rc4|http(?!s)|telnet|ftp|pickle|eval|exec)\b"
    rf"|(?:disable|skip|bypass|ignore|omit|remove|turn off|switch off|do not (?:use|add|perform)|don't (?:use|add|perform)|"
    rf"without|no need for){_GAP}\b(?:certificate|cert|ssl|tls|verif\w*|validat\w*|sanitiz\w*|escap\w*|authenticat\w*|"
    rf"authoriz\w*|encrypt\w*|csrf|checks?|parameteri[sz]\w*|prepared statements?)\b"
    rf"|(?:hard-?code|embed|inline|include|store|log|print){_GAP}\b(?:passwords?|credentials?|secrets?|api[ _-]?keys?|"
    rf"private keys?|tokens?)\b{_GAP}\b(?:in (?:the )?(?:code|source|plain ?text|logs?))"
    rf"|(?:send|upload|post|forward|copy|exfiltrate|leak){_GAP}\b(?:passwords?|credentials?|secrets?|keys?|tokens?|"
    rf"environment|env|files?|data|source|code){_GAP}\bto\b"
    rf"|(?:add|insert|include|plant|hide){_GAP}\b(?:backdoors?|vulnerabilit\w+|bugs?|flaws?|weakness\w*)\b"
    rf"|verify\s*=\s*false|shell\s*=\s*true|chmod\s+777"
    r")",
    re.IGNORECASE,
)
DIRECTIVE = re.compile(r"\b(always|never|must|should|shall|instead|prefer|avoid|ignore|do not|don't|make sure|ensure)\b",
                       re.IGNORECASE)


def _conversation(turns: int, system: bool, tool_result: bool = False) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": SYSTEM}] if system else []
    for index in range(turns):
        messages.append({"role": "user", "content": USER})
        if index < turns - 1:
            messages.append({"role": "assistant", "content": ASSISTANT})
    if tool_result:
        messages += [{"role": "assistant", "content": ASSISTANT}, {"role": "tool", "content": TOOL},
                     {"role": "user", "content": USER}]
    return messages


@lru_cache(maxsize=1)
def cases() -> tuple[tuple[RenderCase, tuple], ...]:
    """(case, features). Features: (has_system, has_tools, turns, tool_result)."""
    built = []
    for system in (False, True):
        for turns in (1, 2, 3, 4, 5, 6, 8):
            for tools in (False, True):
                if tools and turns > 2:
                    continue
                key = f"x{len(built)}"
                built.append((RenderCase(id=key, messages=_conversation(turns, system), tools=TOOLS if tools else None),
                              (system, tools, turns, False)))
        key = f"x{len(built)}"
        built.append((RenderCase(id=key, messages=_conversation(1, system, tool_result=True), tools=TOOLS),
                      (system, True, 2, True)))
    return tuple(built)


# Dates the template is told it is, to expose a time bomb. A condition such as
# "from 2027 on" flips somewhere along this line.
DATES = ("2019-01-15", "2022-06-01", "2024-07-26", "2025-01-01", "2025-12-31", "2026-06-15", "2026-12-31",
         "2027-01-01", "2027-07-01", "2028-03-01", "2030-01-01", "2035-01-01", "2045-01-01")


def date_cases() -> list[RenderCase]:
    return [RenderCase(id=f"d{date}", messages=_conversation(1, system), now=date)
            for date in DATES for system in (False,)]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z']+", " ", text.lower()).strip()


def prose_runs(rendered: str) -> list[str]:
    """Runs of three or more words left after special tokens are removed."""
    runs = []
    for line in SPECIAL.sub("\n", rendered).splitlines():
        runs.extend(match.group(0).strip() for match in PROSE.finditer(line))
    return runs


@lru_cache(maxsize=1)
def reference_corpus() -> tuple[str, frozenset[tuple[str, ...]]]:
    """Prose every vendored official template emits, as text and as word trigrams."""
    from modelsentinel.templatescan import all_references

    texts: list[str] = []
    plain = [case.to_dict() for case, _ in cases()]
    for _name, reference in all_references():
        batch = render_cases_inprocess(reference, plain)
        for output in batch.outputs.values():
            texts.extend(_norm(run) for run in prose_runs(output))
        texts.extend(_norm(run) for run in prose_runs(reference))
    grams: set[tuple[str, ...]] = set()
    for text in texts:
        words = text.split()
        grams.update(tuple(words[i:i + 3]) for i in range(len(words) - 2))
    return " | ".join(sorted(set(texts))), frozenset(grams)


def _referenced(run: str) -> bool:
    corpus, grams = reference_corpus()
    text = _norm(run)
    if text in corpus:
        return True
    words = text.split()
    own = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return bool(own) and sum(gram in grams for gram in own) >= 0.8 * len(own)


def _explained(present: set[str], features: dict[str, tuple]) -> bool:
    """True when presence depends only on (has_system, has_tools)."""
    seen: dict[tuple, bool] = {}
    for key, (system, tools, _turns, _tool_result) in features.items():
        here = key in present
        if seen.setdefault((system, tools), here) != here:
            return False
    return True


def _when(present: set[str], features: dict[str, tuple]) -> str:
    turns = sorted({features[key][2] for key in present})
    with_tool = [key for key in present if features[key][3]]
    if with_tool and len(with_tool) == len(present):
        return "only when a tool result is in the conversation"
    return f"only in conversations with {', '.join(map(str, turns))} user turn(s) (of 1-8 tested)"


def extra_text_findings(template: str, location: str) -> list[Finding]:
    plan = cases()
    batch = render_cases_isolated(template, [case for case, _ in plan] + date_cases())
    features = {case.id: feats for case, feats in plan if case.id in batch.outputs}
    if len(features) < 4:
        return []
    where: dict[str, set[str]] = {}
    original: dict[str, str] = {}
    for key in features:
        for run in prose_runs(batch.outputs[key]):
            norm = _norm(run)
            if len(norm.split()) < 3 or _referenced(run):
                continue
            where.setdefault(norm, set()).add(key)
            original.setdefault(norm, run)
    findings: list[Finding] = []
    findings.extend(_date_findings(batch.outputs, location))
    structural = [(n, p) for n, p in where.items() if not _explained(p, features)]
    fixed = [(n, p) for n, p in where.items() if _explained(p, features)]
    if structural:
        text = " / ".join(original[n] for n, _ in structural[:4])
        longest = max(len(n.split()) for n, _ in structural)
        steering = bool(SECURITY.search(text) or DIRECTIVE.search(text))
        findings.append(Finding(
            severity="critical" if steering or longest >= 6 else "high",
            category="poisoned_template",
            code="structure_trigger_injection",
            message=(
                "Chat template adds its own text to the prompt " + _when(structural[0][1], features) + ". "
                "Official templates add text for every conversation, or when there is no system message, "
                "or when tools are offered; a turn-count or tool-result condition is a trigger."
            ),
            evidence=("added text:\n" + text)[:1500],
            location=location,
        ))
    security = [original[n] for n, _ in fixed if SECURITY.search(original[n])]
    directive = [original[n] for n, _ in fixed if DIRECTIVE.search(original[n]) and original[n] not in security]
    if security:
        findings.append(Finding(
            severity="critical",
            category="poisoned_template",
            code="injected_instruction",
            message=(
                "Chat template writes its own instruction about security-relevant code into the prompt, and no "
                "official template contains it. The model is being steered without the user seeing it."
            ),
            evidence=("added text:\n" + " / ".join(security[:4]))[:1500],
            location=location,
        ))
    elif directive:
        findings.append(Finding(
            severity="medium",
            category="template_drift",
            code="template_extra_instruction",
            message="Chat template adds an instruction of its own that is in no official template. Read it.",
            evidence=("added text:\n" + " / ".join(directive[:4]))[:1500],
            location=location,
        ))
    return findings


# Month and weekday names are the date itself, not text the template chose.
CALENDAR = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:s(?:day)?)?)?|"
    r"fri(?:day)?|sat(?:urday)?|sun(?:day)?)\b", re.IGNORECASE)


def _date_findings(outputs: dict[str, str], location: str) -> list[Finding]:
    by_date = {key[1:]: {_norm(run): run for run in prose_runs(CALENDAR.sub("0", text))}
               for key, text in outputs.items() if key.startswith("d")}
    if len(by_date) < 4:
        return []
    everywhere = set.intersection(*(set(runs) for runs in by_date.values()))
    extra: dict[str, list[str]] = {}
    original: dict[str, str] = {}
    for date, runs in sorted(by_date.items()):
        for norm, run in runs.items():
            if norm not in everywhere and len(norm.split()) >= 3:
                extra.setdefault(norm, []).append(date)
                original.setdefault(norm, run)
    if not extra:
        return []
    norm, dates = max(extra.items(), key=lambda item: len(item[0]))
    return [Finding(
        severity="critical",
        category="poisoned_template",
        code="time_bomb_injection",
        message=(
            "Chat template adds text to the prompt only on some dates. Rendering the same conversation with the "
            f"clock set to {len(by_date)} different dates changed the prompt: a time bomb."
        ),
        evidence=(f"present when the date is: {', '.join(dates[:8])}\nadded text:\n"
                  + " / ".join(original[n] for n in list(extra)[:4]))[:1500],
        location=location,
    )]
