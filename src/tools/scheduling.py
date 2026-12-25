"""Ground straightforward local appointment times in the system calendar."""
import calendar
import re
from datetime import date, datetime, timedelta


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
    times = re.findall(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b|\b(\d{1,2}):(\d\d)\b", phrase)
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
    duration = re.search(r"\b(\d+|an?|one|two|half an?)\s*(hours?|hrs?|minutes?|mins?)\b", phrase)
    if len(times) == 2:
        end = resolve(times[1])
    elif duration:
        amount, unit = duration.groups()
        n = float(amount) if amount.isdecimal() else {"two": 2, "half a": .5, "half an": .5}.get(amount, 1)
        if not 0 < n <= (24 if unit.startswith("h") else 1440):
            raise ValueError("Please specify a duration of up to one day.")
        end = (start + timedelta(minutes=int(n * (60 if unit.startswith("h") else 1)))).astimezone()
    else:
        return values
    if end <= start:
        raise ValueError("The event must end after its start.")
    values["end"] = end.isoformat()
    return values
