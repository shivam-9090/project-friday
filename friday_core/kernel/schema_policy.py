"""Registration policy for tool argument JSON Schemas.

The Kernel executes Draft 2020-12 semantics.  Provider schemas which omit a
dialect are normalized to that draft; schemas which explicitly request some
other dialect are rejected instead of being interpreted approximately.
"""
from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError


JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
_DIALECT_ALIASES = frozenset({JSON_SCHEMA_DIALECT, f"{JSON_SCHEMA_DIALECT}#"})

# Keep this list tied to validators available in the declared, base jsonschema
# dependency.  Optional format packages must not make registration behavior
# differ between installations.
SUPPORTED_JSON_SCHEMA_FORMATS = frozenset({
    "date",
    "email",
    "idn-email",
    "idn-hostname",
    "ipv4",
    "ipv6",
    "regex",
    "time",
    "uuid",
})
FORMAT_CHECKER = FormatChecker(formats=sorted(SUPPORTED_JSON_SCHEMA_FORMATS))

_SINGLE_SUBSCHEMA_KEYS = frozenset({
    "additionalProperties",
    "contains",
    "contentSchema",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
})
_MAPPED_SUBSCHEMA_KEYS = frozenset({
    "$defs",
    "definitions",
    "dependentSchemas",
    "patternProperties",
    "properties",
})
_LIST_SUBSCHEMA_KEYS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})


class ArgumentSchemaPolicyError(ValueError):
    """A provider argument schema cannot be safely registered."""


def _walk_schemas(schema: dict[str, Any], path: str = "$") -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield actual schema nodes without traversing annotations/default data."""
    yield path, schema
    for key in _SINGLE_SUBSCHEMA_KEYS:
        child = schema.get(key)
        if isinstance(child, dict):
            yield from _walk_schemas(child, f"{path}.{key}")
    for key in _MAPPED_SUBSCHEMA_KEYS:
        children = schema.get(key)
        if isinstance(children, dict):
            for name, child in children.items():
                if isinstance(child, dict):
                    yield from _walk_schemas(child, f"{path}.{key}.{name}")
    for key in _LIST_SUBSCHEMA_KEYS:
        children = schema.get(key)
        if isinstance(children, list):
            for index, child in enumerate(children):
                if isinstance(child, dict):
                    yield from _walk_schemas(child, f"{path}.{key}[{index}]")


def normalize_argument_schema(schema: Any) -> dict[str, Any]:
    """Return a validated Draft 2020-12 schema or raise fail-closed.

    A missing root ``$schema`` is the only normalization performed.  Explicit
    alternate dialects and formats without a deterministic local checker are
    rejected so provider intent cannot silently change at execution time.
    """
    if not isinstance(schema, dict) or not schema:
        raise ArgumentSchemaPolicyError("argument schema must be a non-empty object")

    normalized = copy.deepcopy(schema)
    normalized.setdefault("$schema", JSON_SCHEMA_DIALECT)

    for path, node in _walk_schemas(normalized):
        dialect = node.get("$schema")
        if dialect is not None:
            if not isinstance(dialect, str) or dialect not in _DIALECT_ALIASES:
                raise ArgumentSchemaPolicyError(
                    f"unsupported JSON-Schema dialect at {path}: {dialect!r}; "
                    f"expected {JSON_SCHEMA_DIALECT!r}"
                )
            node["$schema"] = JSON_SCHEMA_DIALECT

        format_name = node.get("format")
        if format_name is not None:
            if not isinstance(format_name, str) or format_name not in SUPPORTED_JSON_SCHEMA_FORMATS:
                raise ArgumentSchemaPolicyError(
                    f"unsupported JSON-Schema format at {path}: {format_name!r}"
                )

    try:
        Draft202012Validator.check_schema(normalized)
    except SchemaError as exc:
        raise ArgumentSchemaPolicyError(f"invalid Draft 2020-12 argument schema: {exc.message}") from exc
    return normalized
