"""The JSONC subset accepted by Basalt serving profiles: comments and trailing commas."""
from __future__ import annotations

import json


def _blank_comments(text: str) -> str:
    """Replace comments with spaces without changing line breaks or offsets."""
    chars = list(text)
    i = 0
    in_string = False
    escaped = False
    while i < len(text):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if text.startswith("//", i):
            chars[i] = chars[i + 1] = " "
            i += 2
            while i < len(text) and text[i] not in "\r\n":
                chars[i] = " "
                i += 1
            continue
        if text.startswith("/*", i):
            start = i
            chars[i] = chars[i + 1] = " "
            i += 2
            while i < len(text) and not text.startswith("*/", i):
                if text[i] not in "\r\n":
                    chars[i] = " "
                i += 1
            if i == len(text):
                raise json.JSONDecodeError("unterminated block comment", text, start)
            chars[i] = chars[i + 1] = " "
            i += 2
            continue
        i += 1
    return "".join(chars)


def _blank_trailing_commas(text: str) -> str:
    """Replace commas immediately before a closing object or array token outside strings."""
    chars = list(text)
    i = 0
    in_string = False
    escaped = False
    while i < len(text):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
        elif ch == ",":
            previous = i - 1
            while previous >= 0 and text[previous] in " \t\r\n":
                previous -= 1
            j = i + 1
            while j < len(text) and text[j] in " \t\r\n":
                j += 1
            if previous >= 0 and text[previous] not in "[{" and j < len(text) and text[j] in "}]":
                chars[i] = " "
        i += 1
    return "".join(chars)


def loads(text: str):
    """Decode JSON with line/block comments and trailing commas; otherwise retain JSON's syntax and errors."""
    return json.loads(_blank_trailing_commas(_blank_comments(text)))
