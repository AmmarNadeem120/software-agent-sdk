"""Structured JSON handoff schema and receipt persistence for child conversations.

When a coordinator starts a child conversation with an optional ``handoff_schema``
(JSON Schema), the server persists that schema alongside the conversation and
validates any ``receipt`` submitted through ``resolve_conversation``. External
controllers can read the validated receipt deterministically via
``GET /api/conversations/{id}/handoff``, and parent wake-ups deliver the compact
JSON receipt instead of free-text prose.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from pydantic import BaseModel, Field

from openhands.sdk.utils.files import atomic_write_text
from openhands.sdk.utils.datetime import OpenHandsUUID, utc_now


HANDOFF_FILENAME = "handoff.json"


class HandoffRecord(BaseModel):
    """Persisted structured handoff contract and validated receipt for a conversation."""

    conversation_id: OpenHandsUUID
    handoff_schema: dict[str, Any] | None = Field(
        default=None,
        description="Optional JSON Schema the worker's receipt must satisfy.",
    )
    receipt: dict[str, Any] | None = Field(
        default=None,
        description="Validated structured JSON handoff receipt submitted on resolve.",
    )
    updated_at: datetime = Field(default_factory=utc_now)


def validate_handoff_schema(schema: dict[str, Any]) -> None:
    """Validate that ``schema`` is a valid JSON Schema Draft 2020-12 object."""
    if not isinstance(schema, dict):
        raise ValueError("handoff_schema must be a JSON Schema object")
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Invalid handoff_schema: {exc.message}") from exc


def validate_handoff_receipt(
    receipt: dict[str, Any], schema: dict[str, Any] | None
) -> None:
    """Validate ``receipt`` against ``schema`` when a schema is configured."""
    if not isinstance(receipt, dict):
        raise ValueError("Handoff receipt must be a JSON object")
    if schema is None:
        return
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(receipt), key=lambda e: list(e.path))
    if errors:
        first: ValidationError = errors[0]
        path = ".".join(str(p) for p in first.absolute_path) or "<root>"
        raise ValueError(f"Invalid handoff receipt at {path}: {first.message}")


def _handoff_file(conversations_dir: Path, conversation_id: UUID) -> Path:
    return conversations_dir / conversation_id.hex / HANDOFF_FILENAME


def load_handoff_record(
    conversations_dir: Path, conversation_id: UUID
) -> HandoffRecord | None:
    """Load the conversation's handoff record, or ``None`` if none exists."""
    path = _handoff_file(conversations_dir, conversation_id)
    if not path.is_file():
        return None
    return HandoffRecord.model_validate_json(path.read_text(encoding="utf-8"))


def save_handoff_schema(
    conversations_dir: Path,
    conversation_id: UUID,
    schema: dict[str, Any],
) -> HandoffRecord:
    """Validate and persist a required handoff JSON Schema for ``conversation_id``."""
    validate_handoff_schema(schema)
    existing = load_handoff_record(conversations_dir, conversation_id)
    record = HandoffRecord(
        conversation_id=conversation_id,
        handoff_schema=schema,
        receipt=existing.receipt if existing is not None else None,
        updated_at=utc_now(),
    )
    path = _handoff_file(conversations_dir, conversation_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, record.model_dump_json(indent=2))
    return record


def save_handoff_receipt(
    conversations_dir: Path,
    conversation_id: UUID,
    receipt: dict[str, Any],
    *,
    require_schema_match: bool = True,
) -> HandoffRecord:
    """Validate (when a schema exists) and persist a structured handoff receipt."""
    existing = load_handoff_record(conversations_dir, conversation_id)
    schema = existing.handoff_schema if existing is not None else None
    if require_schema_match:
        validate_handoff_receipt(receipt, schema)
    record = HandoffRecord(
        conversation_id=conversation_id,
        handoff_schema=schema,
        receipt=receipt,
        updated_at=utc_now(),
    )
    path = _handoff_file(conversations_dir, conversation_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, record.model_dump_json(indent=2))
    return record


def format_handoff_prompt_suffix(schema: dict[str, Any]) -> str:
    rendered = json.dumps(schema, indent=2, sort_keys=True)
    return (
        "When you finish this task, call `resolve_conversation` with a `receipt` JSON "
        "object that strictly satisfies the following JSON Schema:\n"
        f"```json\n{rendered}\n```"
    )
