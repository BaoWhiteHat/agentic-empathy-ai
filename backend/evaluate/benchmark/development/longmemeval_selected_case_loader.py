"""Load allowlisted LongMemEval records without decoding other case payloads.

The source release is one JSON array of objects whose first field is
question_id. This streaming reader inspects that scalar field for each record,
discards non-allowlisted object bytes without parsing them, and decodes only
the explicitly requested case objects.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def _skip_ws(stream) -> str:
    char = stream.read(1)
    while char and char.isspace():
        char = stream.read(1)
    return char


def _read_first_field(stream) -> tuple[str, str]:
    """Read an object through its first comma and return (prefix, comma)."""
    chars: list[str] = []
    in_string = False
    escaped = False
    while True:
        char = stream.read(1)
        if not char:
            raise ValueError("Unexpected end of file inside a case object")
        if in_string:
            chars.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            chars.append(char)
        elif char == ",":
            prefix = "".join(chars)
            first = json.loads("{" + prefix + "}")
            if set(first) != {"question_id"}:
                raise ValueError("LongMemEval source must place question_id first")
            return prefix, char
        elif char in "{}[]":
            raise ValueError("The first LongMemEval object field must be a scalar string")
        else:
            chars.append(char)


def _consume_object_tail(stream, *, keep: bool) -> str:
    """Consume from after the first comma through the object's closing brace."""
    output: list[str] = []
    depth = 1
    in_string = False
    escaped = False
    while depth:
        char = stream.read(1)
        if not char:
            raise ValueError("Unexpected end of file inside a case object")
        if keep:
            output.append(char)
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
    return "".join(output)


def load_selected_cases(path: str | Path, wanted_ids: Iterable[str]) -> dict[str, dict]:
    """Return only explicitly allowlisted case payloads from the source array."""
    wanted = {str(value) for value in wanted_ids}
    found: dict[str, dict] = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        if _skip_ws(stream) != "[":
            raise ValueError("LongMemEval source must be a JSON array")
        while True:
            char = _skip_ws(stream)
            if char == "]":
                break
            if char == ",":
                char = _skip_ws(stream)
            if char == "]":
                break
            if char != "{":
                raise ValueError("Expected a LongMemEval case object")
            prefix, _comma = _read_first_field(stream)
            first = json.loads("{" + prefix + "}")
            case_id = str(first["question_id"])
            tail = _consume_object_tail(stream, keep=case_id in wanted)
            if case_id in wanted:
                if case_id in found:
                    raise ValueError(f"Duplicate LongMemEval question_id: {case_id}")
                case = json.loads("{" + prefix + "," + tail)
                if str(case.get("question_id")) != case_id:
                    raise ValueError("Parsed case ID changed while decoding allowlisted payload")
                found[case_id] = case
    missing = wanted - set(found)
    if missing:
        raise ValueError(f"Allowlisted LongMemEval cases missing from source: {sorted(missing)[:5]}")
    return found
