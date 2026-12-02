"""JSON Schemas for structured output, in the strict form providers enforce."""

from typing import Any

from pydantic import BaseModel


def _strict(node: Any) -> Any:
    """Every object closed (`additionalProperties: false`) and every property required, as
    Anthropic's structured outputs and Groq's strict mode both demand. An optional field must
    then be written as nullable (`str | None`) rather than given a default."""
    if isinstance(node, dict):
        node = {key: _strict(value) for key, value in node.items()}
        if node.get("type") == "object" and "properties" in node:
            node["additionalProperties"] = False
            node["required"] = list(node["properties"])
        # Defaults mean nothing to a schema every property of which is required.
        node.pop("default", None)
        return node
    if isinstance(node, list):
        return [_strict(item) for item in node]
    return node


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema: dict[str, Any] = _strict(model.model_json_schema())
    # Titles are documentation for people; leaving them out shortens every request.
    schema.pop("title", None)
    return schema
