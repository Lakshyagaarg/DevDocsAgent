from __future__ import annotations

import re

from app.schemas import Frame, Trace

# Matches standard Python traceback frame lines:
#   File "path/to/file.py", line 42, in func_name
_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line (\d+), in (.+)$')

# Matches the final exception line:
#   ValueError: max_lines must be greater than 0
#   ZeroDivisionError
_EXC_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_\.]*(?:Error|Exception|Warning|Exit|Interrupt|Iteration|Lookup)?)(?::\s*(.*))?$")


def _normalize_path(raw_path: str) -> str:
    """Convert backslashes to forward slashes and strip leading './'."""
    return raw_path.strip().replace("\\", "/").lstrip("./")


def parse_trace(raw_traceback: str) -> Trace:
    """Parse a raw Python traceback string into a structured Trace object."""
    frames: list[Frame] = []
    exception_type = "UnknownException"
    message = ""

    lines = [line.rstrip() for line in raw_traceback.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Stack trace text cannot be empty.")

    for line in lines:
        match = _FRAME_RE.match(line)
        if match:
            file_path, line_no, func_name = match.groups()
            frames.append(
                Frame(
                    file=_normalize_path(file_path),
                    line=int(line_no),
                    function=func_name.strip(),
                )
            )

    # Search from the bottom for the exception type and message
    for line in reversed(lines):
        if line.startswith(("File ", "Traceback ")):
            continue
        exc_match = _EXC_RE.match(line.strip())
        if exc_match:
            exception_type = exc_match.group(1)
            message = (exc_match.group(2) or "").strip()
            break

    return Trace(
        exception_type=exception_type,
        message=message,
        frames=frames,
    )
