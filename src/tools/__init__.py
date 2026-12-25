"""Built-in tool declarations shared by text and voice modes."""


def builtins(config: dict):
    from src.registry import Tool
    from .calculator import calculator
    from .weather import weather
    from .calendar import Calendar, EVENT_ID

    def schema(properties, *required, **extra):
        return {"type": "object", "properties": properties, "required": list(required),
                "additionalProperties": False, **extra}

    def string(limit, **extra):
        return {"type": "string", "minLength": 1, "maxLength": limit, "pattern": r"\S", **extra}

    date = string(40, format="date-time", description="RFC 3339 with UTC offset")
    times = {"start": date, "end": date}
    details = {"title": string(160), **times}
    event = {"event_id": string(1024, pattern=EVENT_ID)}
    calendar = Calendar()
    return [
        Tool("calculator", "Evaluate arithmetic, ^, sqrt, log, pi and trig in radians.",
             schema({"expression": string(200)}, "expression"), calculator),
        Tool("weather", "Current weather by city, optionally followed by comma and country.",
             schema({"location": string(80)}, "location"), weather, external=True),
        Tool("calendar_list", "List up to ten upcoming Google Calendar events and IDs.",
             schema(times), calendar.list_events, external=True),
        Tool("calendar_availability", "Check free/busy on primary Google Calendar.",
             schema(times, "start", "end"), calendar.availability, external=True),
        Tool("calendar_create", "Create an event. Ask for any missing title, start or end first.",
             schema(details, "title", "start", "end"), calendar.create, confirm=True, external=True),
        Tool("calendar_update", "Rename or reschedule a listed event. Supply both times to move it.",
             schema({**event, **details}, "event_id", minProperties=2,
                    dependentRequired={"start": ["end"], "end": ["start"]}),
             calendar.update, confirm=True, external=True),
        Tool("calendar_cancel", "Delete a listed Google Calendar event by its exact ID.",
             schema(event, "event_id"), calendar.cancel, confirm=True, external=True),
    ]
