"""Pure reference implementation for the matched C11 choice policy. No fixture I/O."""
import re
import string

POLICY = "c11-choice-v1.0.0"
ANSWERS = ("mmlu", "medxpertqa-text")
TRACKS = (*ANSWERS, "hiddenbench-hidden", "hiddenbench-full")
CONFLICT = "conflict"
MALFORMED = "malformed"
FLAGS = re.ASCII | re.IGNORECASE
LETTER = r"[a-z]"
ATOM = rf"(?:{LETTER}|\({LETTER}\))"
FIELD = re.compile(r"^(?:final\s+(?:answer|choice)|answer)\s*:\s*(.*)$", FLAGS)
PREFIX = re.compile(r"^(?:[>•]\s*|(?:[-+–—]|#{1,6}|\d+[.)])\s+)+")
MARKUP = str.maketrans("", "", "*_\x60~")
UNIT = rf"(?:\\boxed\s*\{{\s*{LETTER}\s*\}}|\(\s*{LETTER}\s*\)|\[\s*{LETTER}\s*\]|{LETTER})"
ITEM = rf"(?:(?:option|choice)\s+)?{UNIT}"
SERIES = rf"{ITEM}(?:\s*(?:[/,;&|]|\bor\b|\band\b)\s*{ITEM})*"
END = r"[\s.)!?,:;。！？：、]*"
NOUN = r"(?:(?:my|the)\s+)?(?:(?:final|correct)\s+)?(?:answer|choice|option|alternative)"
LEAD = r"(?:(?:therefore|thus|so|hence),?\s+)?"
START = rf"{LEAD}(?:{NOUN}(?:\s*[:=：→–—-]\s*|\s+(?:is\s+)?)|I\s+(?:would\s+)?(?:choose|select|pick|vote\s+for|go\s+with)\s+)"
PLAIN = re.compile(rf"({SERIES}){END}", FLAGS)
SELECT = re.compile(rf"{START}({SERIES})(?={END}$|\s+(?:because|since|as|instead)\b|[.,:;!?]\s+)", FLAGS)
REVERSE = re.compile(rf"({ITEM})\s+is\s+(?:{NOUN}|correct){END}", FLAGS)
MARKED = re.compile(rf"{LEAD}{NOUN}\s*[:=：→–—-]", FLAGS)
TAG = re.compile(rf"<answer>\s*({UNIT})\s*</answer>", FLAGS)
THINK = re.compile(r"</?think>", FLAGS)
BOUNDARY = re.compile(r"(?<=[.!?;])\s+")
SELECTION = re.compile(rf"(?:{START}|{ITEM}\s+is\s+(?:{NOUN}|correct)\b)", FLAGS)


def allowed(options):
    labels = tuple(options)
    if not labels or any(not isinstance(v, str) or len(v) != 1 or v not in string.ascii_uppercase
                         for v in labels) or len(labels) != len(set(labels)):
        raise ValueError("Expected distinct uppercase ASCII option labels")
    return labels


def _labels(value):
    return {v.upper() for v in re.findall(r"\b[A-Za-z]\b", value, re.ASCII)}


def _evidence(line):
    """Return declarations and a malformed flag. An echo cannot establish a primary."""
    plain = PREFIX.sub("", line.translate(MARKUP).strip()).strip()
    direct = PLAIN.fullmatch(plain)
    if direct:
        return _labels(direct[1]), False
    # A parenthesized list entry can include option text. A prose sentence
    # starting with 'A. ...' is intentionally not an isolated option.
    entry = re.fullmatch(r"([a-z])\)\s+.+", plain, FLAGS)
    labels = {entry[1].upper()} if entry else set()
    broken = False
    # Split only before a fresh declaration. Keep numbered lists and prose intact.
    starts = [0] + [m.end() for m in BOUNDARY.finditer(plain) if SELECTION.match(plain, m.end())]
    for start, stop in zip(starts, starts[1:] + [len(plain)]):
        statement = plain[start:stop].strip()
        claim = SELECT.match(statement) or REVERSE.fullmatch(statement)
        if claim:
            labels.update(_labels(claim[1]))
        elif MARKED.match(statement):
            broken = True
    return labels, broken


def _body(text, options):
    candidate = None
    labels = set()
    malformed = False
    if re.fullmatch(ATOM, text, FLAGS):
        candidate = text.strip("()").upper()
        return candidate if candidate in options else MALFORMED
    # A tag is evidence of a declaration, never a raw answer designation.
    for tag in TAG.finditer(text):
        labels.update(_labels(tag[1]))
    if re.search(r"</?answer>", text, FLAGS):
        malformed = True
        text = TAG.sub("\n", text)
    pending = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = FIELD.fullmatch(line)
        if pending and match:
            malformed = True
        value = match[1].strip() if match else line
        if match and not value:
            pending = True
            continue
        if match or pending:
            pending = False
            if re.fullmatch(ATOM, value, FLAGS):
                candidate = value.strip("()").upper()
                labels.add(candidate)
                continue
            malformed = True
        evidence, broken = _evidence(line)
        labels.update(evidence)
        malformed |= broken
    if len(labels) > 1:
        return CONFLICT
    if malformed or pending or candidate not in options:
        return MALFORMED
    return candidate


def decide(text, options, *, ballot=False):
    """Return one canonical label, 'conflict' or 'malformed'. No key is accepted."""
    options = allowed(options)
    if not isinstance(text, str) or not text.strip():
        return MALFORMED
    text = text.strip()
    wrapped = bool(THINK.search(text))
    if wrapped:
        pieces = re.split(r"</think>", text, flags=FLAGS)
        if len(pieces) != 2:
            return MALFORMED
        prefix = re.sub(r"^<think>", "", pieces[0], count=1, flags=FLAGS)
        text = pieces[1].strip()
        if THINK.search(prefix) or THINK.search(text):
            return MALFORMED
        if not ballot:
            return CONFLICT if _body(text, options) == CONFLICT else MALFORMED
    if ballot and (wrapped or text.lower().startswith("<answer>")):
        strict = re.fullmatch(r"<answer>\s*([a-z])\s*</answer>|([a-z])", text, FLAGS)
        if strict:
            label = (strict[1] or strict[2]).upper()
            return label if label in options else MALFORMED
        return CONFLICT if _body(text, options) == CONFLICT else MALFORMED
    return _body(text, options)
