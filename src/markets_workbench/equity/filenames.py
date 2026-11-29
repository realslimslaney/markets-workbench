"""File names built from text a workspace file supplies, such as a ticker or an as-of date.

A config's ``ticker`` or ``as_of`` becomes part of an output file name, and a shared config
is untrusted text: a path separator or a ``..`` in it must not move the file out of the
output folder. :func:`file_stem` keeps such a name to one file in one folder, valid on
Windows too.
"""

from __future__ import annotations

import re

#: Characters Windows forbids in a file name (path separators among them) and control
#: characters.
UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
#: Device names Windows reserves, with or without an extension. COM and LPT take the digits
#: 1 to 9 and the superscripts 1 to 3.
WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"{port}{digit}" for port in ("COM", "LPT") for digit in "123456789¹²³"}
)


def file_stem(text: object, *, fallback: str = "output") -> str:
    """``text`` (a string, or a value such as a TOML date) as one file name, case kept.

    Each unsafe character (:data:`UNSAFE`) becomes ``-``; leading and trailing dots and
    spaces go, so nothing is left to name a parent folder; a reserved Windows device name,
    trailing spaces and all, gets ``_`` right after it (``nul.txt`` becomes ``nul_.txt``);
    and an empty result becomes ``fallback``.
    """
    stem = UNSAFE.sub("-", str(text)).strip(" .")
    if not stem:
        return fallback
    head, dot, rest = stem.partition(".")
    if head.rstrip(" ").upper() in WINDOWS_RESERVED:
        stem = f"{head.rstrip(' ')}_{dot}{rest}"
    return stem
