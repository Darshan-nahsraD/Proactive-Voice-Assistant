"""Ground straightforward local appointment times in the system calendar."""
import calendar
import re
from datetime import date, datetime, timedelta


_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "ninety": 90}
_HOUR, _MINUTE = r"(?:hours?|hrs?)\b", r"(?:minutes?|mins?)\b"


def _duration(phrase):
    """Return spoken or written minutes, such as "an hour and a half", or None."""
    text = re.sub(r"\b(" + "|".join(_TENS) + r")(?:[ -](" + "|".join(list(_ONES)[1:10]) + r"))?\b",
                  lambda m: str(_TENS[m[1]] + _ONES.get(m[2], 0)), phrase)
    text = re.sub(r"\b(" + "|".join(_ONES) + r")\b", lambda m: str(_ONES[m[1]]), text)
    text = re.sub(r"\b3[ -]quarters of an hour\b", "45 minutes", text)
    text = re.sub(r"\b(?:an? )?quarter (?:of an )?hour\b", "15 minutes", text)
    text = re.sub(r"\b(\d+|an?)[ -]" + _HOUR + r" and a half\b",
                  lambda m: f"{m[1] if m[1].isdigit() else 1}.5 hours", text)
    text = re.sub(r"\b(\d+) and a half (?=" + _HOUR + ")", r"\1.5 ", text)
    text = re.sub(r"\bhalf(?: an?)?[ -]hour\b", "30 minutes", text)
    text = re.sub(r"\ban?[ -](?=hour\b|minute\b)", "1 ", text)
    number = r"(?<![\d.])(\d*\.?\d+)[ -]*"
    match = re.search(number + _HOUR + r"(?:,? (?:and )?" + number + _MINUTE + ")?", text)
    if match:
        return float(match[1]) * 60 + float(match[2] or 0)
    match = re.search(number + _MINUTE, text)
    return float(match[1]) if match else None


def _expand_range(match):
    """Give the first clock in "3 to 4 pm" its own suffix. "11 to 1 pm" starts at 11 am."""
    h, m, h2, m2, suffix = match.groups()
    if not (1 <= int(h) <= 12 and 1 <= int(h2) <= 12):
        return match[0]
    first, last = (int(a) % 12 * 60 + int(b or 0) for a, b in ((h, m), (h2, m2)))
    start = suffix if first < last else {"am": "pm", "pm": "am"}[suffix]
    return f"{h}:{m or '00'} {start} to {h2}:{m2 or '00'} {suffix}"


def local_slot(text, today=None):
    """Resolve one explicit local date, start and duration. Do not guess ambiguous hours."""
    today = today or date.today()
    days = [d.lower() for d in calendar.day_name]
    phrase = text.lower().replace("a.m.", "am").replace("p.m.", "pm")
    dates = re.findall(r"\b(day after tomorrow|today|tomorrow|\d{4}-\d\d-\d\d|"
                       + "|".join(days) + r")\b", phrase)
    if not dates:
        return {}
    if len(dates) > 1 or re.search(r"\b(utc|gmt|est|pst|ist|edt|pdt|cet)\b", phrase):
        raise ValueError("Please give one date and time in the Mac's local time zone.")
    day = dates[0]
    if day in days:
        day = today + timedelta(days=(days.index(day) - today.weekday()) % 7 or 7)
    elif "-" in day:
        try:
            day = date.fromisoformat(day)
        except ValueError:
            raise ValueError("Please check that calendar date.") from None
    else:
        day = today + timedelta(days={"today": 0, "tomorrow": 1, "day after tomorrow": 2}[day])
    clock = phrase.replace(dates[0], " ")  # Keep 2026-12-30 out of the range pattern.
    clock = re.sub(r"\bnoon\b", "12 pm", clock)
    clock = re.sub(r"\b(\d{1,2})(?::(\d\d))?\s*(?:to|until|till|and|-|–)\s*"
                   r"(\d{1,2})(?::(\d\d))?\s*(am|pm)\b", _expand_range, clock)
    times = re.findall(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b|\b(\d{1,2}):(\d\d)\b", clock)
    if not times:
        return {}
    if len(times) > 2:
        raise ValueError("Please give one start time and one duration.")

    def resolve(parts):
        h, m, suffix, h24, m24 = parts
        if suffix and not (1 <= int(h) <= 12):
            raise ValueError("Please check the hour.")
        hours = int(h) % 12 + 12 * (suffix == "pm") if suffix else int(h24)
        try:
            return datetime(day.year, day.month, day.day, hours, int(m or m24 or 0)).astimezone()
        except ValueError:
            raise ValueError("Please check that clock time.") from None

    start = resolve(times[0])
    values = {"start": start.isoformat()}
    duration = _duration(phrase)
    if len(times) == 2:
        end = resolve(times[1])
        if end <= start and times[0][2] == "pm" and times[1][2] == "am":  # 11 PM to 1 AM
            end = (end.replace(tzinfo=None) + timedelta(days=1)).astimezone()
    elif duration is not None:
        if not 0 < duration <= 1440:
            raise ValueError("Please specify a duration of up to one day.")
        end = (start + timedelta(minutes=round(duration))).astimezone()
    else:
        return values
    if end <= start:
        raise ValueError("The event must end after its start.")
    values["end"] = end.isoformat()
    return values
