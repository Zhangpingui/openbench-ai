"""Fixed multi-turn conversation format and validation (v0.7.0, issue #70).

A task can carry a fixed conversation in ``metadata.conversation`` alongside the legacy
``prompt`` field::

    {
        "schema_version": "0.1",
        "messages": [
            {"role": "system", "content": "You are a support assistant."},
            {"role": "user", "content": "The customer asks for a refund."}
        ]
    }

This module holds the schema, validation, typed representation, and deterministic hashing.
It uses only the standard library and imports nothing from OpenBench.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

CONVERSATION_SCHEMA_VERSION = "0.1"
SUPPORTED_CONVERSATION_VERSIONS = (CONVERSATION_SCHEMA_VERSION,)
ALLOWED_ROLES = ("system", "user", "assistant")

_TOP_LEVEL_FIELDS = ("schema_version", "messages")
_MESSAGE_FIELDS = ("role", "content")


@dataclass(frozen=True)
class ConversationMessage:
    """One message in a fixed multi-turn conversation."""

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {
            "role": self.role,
            "content": self.content,
        }


@dataclass(frozen=True)
class Conversation:
    """A validated ``metadata.conversation`` object."""

    schema_version: str
    messages: tuple[ConversationMessage, ...]

    def __post_init__(self) -> None:
        if not self.messages:
            raise ConversationError("'messages' must have at least one message")
        for position, message in enumerate(self.messages, start=1):
            if message.role == "system" and position != 1:
                raise ConversationError("'system' is allowed only as the first message", position)
        if self.messages[-1].role != "user":
            raise ConversationError("the last message must be from 'user'", len(self.messages))

    @property
    def has_system_message(self) -> bool:
        """True when at least one message has role ``"system"``."""
        return self.messages[0].role == "system"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical plain dictionaries."""
        return {
            "schema_version": self.schema_version,
            "messages": [message.to_dict() for message in self.messages],
        }

    def content_sha256(self) -> str:
        """Deterministic SHA-256 of the canonical JSON representation."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ConversationError(ValueError):
    """A ``metadata.conversation`` value that breaks the format.

    ``message_index`` is the 1-based position of the first invalid message, or ``None`` when
    the problem is with the conversation object as a whole. ``problem`` says what is wrong.
    """

    def __init__(self, problem: str, message_index: int | None = None) -> None:
        self.problem = problem
        self.message_index = message_index
        where = "" if message_index is None else f"message #{message_index}: "
        super().__init__(f"{where}{problem}")


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _parse_message(raw: Any, position: int) -> ConversationMessage:
    if not isinstance(raw, Mapping):
        raise ConversationError(
            f"must be an object with 'role' and 'content', got {type(raw).__name__}",
            position,
        )

    unknown = sorted(str(key) for key in raw if key not in _MESSAGE_FIELDS)
    if unknown:
        raise ConversationError(
            f"unknown field(s) {_shown(', '.join(unknown))}; allowed: {', '.join(_MESSAGE_FIELDS)}",
            position,
        )

    if "role" not in raw:
        raise ConversationError("'role' is missing", position)
    role = raw["role"]
    if not isinstance(role, str) or role not in ALLOWED_ROLES:
        raise ConversationError(
            f"'role' must be one of {', '.join(ALLOWED_ROLES)}, got {_shown(role)}",
            position,
        )

    if "content" not in raw:
        raise ConversationError("'content' is missing", position)
    content = raw["content"]
    if not isinstance(content, str) or not content.strip():
        raise ConversationError("'content' must be a non-empty string", position)

    return ConversationMessage(role=role, content=content)


def parse_conversation(raw: Any) -> Conversation:
    """Validate a ``metadata.conversation`` object and return a :class:`Conversation`.

    Raises :class:`ConversationError` describing the first format problem found.
    """
    if isinstance(raw, Conversation):
        return raw
    if not isinstance(raw, Mapping):
        raise ConversationError(
            f"must be an object with 'schema_version' and 'messages', got {type(raw).__name__}"
        )

    unknown = sorted(str(key) for key in raw if key not in _TOP_LEVEL_FIELDS)
    if unknown:
        raise ConversationError(
            f"unknown field(s) {_shown(', '.join(unknown))}; allowed: {', '.join(_TOP_LEVEL_FIELDS)}"
        )

    if "schema_version" not in raw:
        raise ConversationError("'schema_version' is missing")
    schema_version = raw["schema_version"]
    if not isinstance(schema_version, str) or schema_version not in SUPPORTED_CONVERSATION_VERSIONS:
        raise ConversationError(
            f"'schema_version' must be one of {', '.join(SUPPORTED_CONVERSATION_VERSIONS)}, "
            f"got {_shown(schema_version)}"
        )

    if "messages" not in raw:
        raise ConversationError("'messages' is missing")
    raw_messages = raw["messages"]
    if not isinstance(raw_messages, (list, tuple)):
        raise ConversationError(f"'messages' must be a list of messages, got {type(raw_messages).__name__}")

    messages = tuple(_parse_message(item, position) for position, item in enumerate(raw_messages, start=1))

    return Conversation(schema_version=schema_version, messages=messages)


def conversation_sha256(conversation: Conversation | Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 hex digest of a validated conversation."""
    return parse_conversation(conversation).content_sha256()
