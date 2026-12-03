"""Server-sent events: `event: <name>`, then one line of JSON, then a blank line."""

import json
from typing import Any

from pydantic import BaseModel

MEDIA_TYPE = "text/event-stream"
# No cache may keep a stream, and nginx must pass each event on as it comes rather than buffer
# the response (nginx.conf turns buffering off for the route as well).
HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def event(name: str, data: BaseModel | dict[str, Any]) -> bytes:
    """One event. Compact JSON has no raw newline (one inside a string is escaped), so the data
    always fits on its one line."""
    if isinstance(data, BaseModel):
        payload = data.model_dump_json()
    else:
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {name}\ndata: {payload}\n\n".encode()
