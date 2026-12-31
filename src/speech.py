"""Turn a written reply into words a TTS engine can read naturally.

Kokoro's phonemizer reads symbols by name ("**" becomes "asterisk asterisk").
The terminal keeps the original text. Only the spoken copy passes through here.
"""
import math
import re
import unicodedata
from datetime import date, datetime

_OPERATORS = [
    (r"\s*(?:<?[-=]+>|[→⇒←])\s*", ", "),  # Arrows, before < > and = are handled.
    (r"\s*(?:!=|≠)\s*", " is not equal to "),
    (r"\s*(?:<=|≤)\s*", " is at most "),
    (r"\s*(?:>=|≥)\s*", " is at least "),
    (r"\s*={1,3}\s*", " equals "),
    (r"(?<=[\w)])\s+<\s+(?=[\w(-])", " is less than "),
    (r"(?<=[\w)])\s+>\s+(?=[\w(-])", " is greater than "),
    (r"\s*×\s*", " times "), (r"\s*÷\s*", " divided by "),
    (r"√\s*", " square root of "), (r"\s*≈\s*", " is about "), (r"\s*±\s*", " plus or minus "),
]
_UNITS = [
    (r"°\s*C\b", " degrees Celsius"), (r"°\s*F\b", " degrees Fahrenheit"), (r"°", " degrees"),
    (r"(?<=\d)\s*km/h\b", " kilometers per hour"), (r"(?<=\d)\s*mph\b", " miles per hour"),
    (r"\bm/s(?:\^2|²)", "meters per second squared"), (r"\bm/s\b", "meters per second"),
    (r"(?<=\d)\s*mm\b", " millimeters"),
]


def _clock(match):
    try:
        moment = datetime.fromisoformat(match[0].replace(" ", "T"))
    except ValueError:
        return match[0]
    if moment.tzinfo:
        moment = moment.astimezone()
    minutes = f":{moment:%M}" if moment.minute else ""
    return f"{moment:%A} {moment.day} {moment:%B} at {moment.hour % 12 or 12}{minutes} {moment:%p}"


def _day(match):
    try:
        day = date.fromisoformat(match[0])
    except ValueError:
        return match[0]
    return f"{day.day} {day:%B %Y}"


def _decimal(match):
    value = float(match[0])
    places = 4 if value >= 1 or not value else 3 - math.floor(math.log10(value))
    return f"{value:.{places}f}".rstrip("0").rstrip(".")


def _line(line):
    """Drop line-level Markdown and give each line a spoken pause."""
    if re.fullmatch(r"\s*(?:[-*_=|:]\s*){3,}", line):  # Rules and table separators
        return ""
    line = re.sub(r"^\s*(?:>\s*)*(?:#{1,6}\s+)?", "", line)
    line = re.sub(r"^[-*+•]\s+(?:\[[ xX]\]\s+)?", "", line)
    line = re.sub(r"^(\d+)[.)]\s+", r"\1, ", line)
    line = re.sub(r"\s*\|\s*", ", ", line.strip().strip("|")).strip()
    if line and not re.search(r"[.!?:;,…][\"'”’)*_`]*$", line):
        line += "."
    return line


def _math(text):
    text = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1 over \2", text)
    text = re.sub(r"\\sqrt\{([^{}]*)\}", r"square root of \1", text)
    text = re.sub(r"\\(?:times|cdot)\b", " times ", text)
    text = re.sub(r"\\[()\[\]]", " ", text)
    text = re.sub(r"\${1,2}(?=\S)([^$\n]*[\\^=_][^$\n]*?)(?<=\S)\${1,2}(?!\d)", r"\1", text)
    text = re.sub(r"\\([A-Za-z]+)", r" \1 ", text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)e([+-]?)0*(\d+)\b", lambda m:
                  f"{m[1]} times 10 to the power of {'minus ' if m[2] == '-' else ''}{m[3]}", text)
    text = re.sub(r"(?<![\d.])\d+\.\d{7,}(?!\.?\d)", _decimal, text)
    # Matching spaces on both sides separate 12 * 7 from *12* emphasis.
    text = re.sub(r"(?<=[\d)])(\s*)\*\*\1(?=[\d(])", "^", text)
    text = re.sub(r"(?<=[\d)])(\s*)\*\1(?=[\d(])", " times ", text)
    text = re.sub(r"(?<=[\w)]) \* (?=[\w(])", " times ", text)
    text = re.sub(r"(?<=[\w)])\s*(?:\^\{?2\}?(?!\d)|²)", " squared", text)
    text = re.sub(r"(?<=[\w)])\s*(?:\^\{?3\}?(?!\d)|³)", " cubed", text)
    text = re.sub(r"(?<=[\w)])\s*\^\s*(?=[\w({-])", " to the power of ", text)
    return text


def _dashes(text):
    joined = " minus " if "=" in text else " to "
    text = re.sub(r"(?<=[\d)])\s+[-−–]\s+(?=[\d(])", " minus ", text)
    text = re.sub(r"\b\d+(?:-\d+){2,}\b", lambda m: m[0].replace("-", " "), text)  # Phone numbers
    text = re.sub(r"(?<=\d)[-−–](?=\d)", joined, text)
    text = re.sub(r"(?<![\w)])[-−](?=\d|[a-z]\b)", "minus ", text)
    return re.sub(r"\s*(?:—|–|-{2,})\s*|\s+[-−]\s+", ", ", text)


def _slashes(text):
    text = re.sub(r"\b24/7\b", "24 7", text)
    text = re.sub(r"(?<![\w.])\.{0,2}/(?=\w)", "", text)  # ./run.sh and /confirm
    text = re.sub(r"(?<=[\d)])\s+/\s+(?=[\d(])", " divided by ", text)
    text = re.sub(r"(?<=\d)/(?=\d)", " divided by " if "=" in text else " over ", text)
    return re.sub(r"\s*/+\s*", " ", text)


def speakable(text: str) -> str:
    """Return plain spoken English, or an empty string if nothing can be read."""
    text = re.sub(r"```.*?(?:```|\Z)", "\nThe code is on screen.\n", text, flags=re.S)
    text = re.sub(r"!?\[([^\]]*)\]\([^)\s]*(?:\s+\"[^\"]*\")?\)", r"\1", text)
    text = re.sub(r"\[\d+\]", "", text)  # Citation markers
    text = re.sub(r"https?://(?:www\.)?([\w.-]+\w)(?:[/?#:][^\s)>\]]*[^\s)>\].,!?;:])?/?",
                  lambda m: m[1].replace(".", " dot ").replace("-", " "), text)
    text = re.sub(r"</?[A-Za-z][^<>\n]*>", " ", text)
    text = "\n".join(filter(None, map(_line, text.splitlines())))
    text = re.sub(r"\b\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?", _clock, text)
    text = re.sub(r"\b\d{4}-\d\d-\d\d\b", _day, text)
    text = re.sub(r"\b([CF])#", r"\1 sharp", text)
    text = re.sub(r"#(?=\d)", "number ", text)
    text = re.sub(r"(?<!\w)==(?=\S)(.+?)(?<=\S)==(?!\w)", r"\1", text)  # ==highlight==
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"~\s*(?=\d)", "about ", text)
    for pattern, words in _UNITS:
        text = re.sub(pattern, words, text)
    text = "\n".join(_slashes(_dashes(_math(line))) for line in text.splitlines())
    for pattern, words in _OPERATORS:
        text = re.sub(pattern, words, text)
    # Whatever is left over is formatting, not language.
    text = re.sub(r"[*`#\\^~]", "", re.sub(r"[_<>{}\[\]|]", " ", text))
    text = "".join(c for c in text if unicodedata.category(c) not in {"So", "Sk", "Cf", "Cn", "Co"}
                   and c not in "\ufe0e\ufe0f\u20e3")
    text = re.sub(r"…|\.{3,}", ".", text)
    text = re.sub(r"([!?.,])\1+", r"\1", " ".join(text.split()))
    text = re.sub(r"\s+(?=[,.;:!?](?:\s|$))", "", text)
    text = re.sub(r"[,;:]+(?=[,.;:!?])", "", text)
    text = re.sub(r"^[,.;:!?\s]+", "", text)
    return text if re.search(r"\w", text) else ""
