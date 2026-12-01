"""Minimal markdown -> ANSI for the terminal (headings bold, **bold**, bullets)."""
import os
import re
import sys

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def c(code, s):
    return f"\033[{code}m{s}\033[0m" if COLOR else s


def render(text: str) -> str:
    out = []
    for line in text.splitlines():
        m = re.match(r"^\s{0,3}#{1,4}\s+(.*)", line)
        if m:
            out.append("\n" + c("1;4", m.group(1).strip()))
            continue
        line = re.sub(r"^(\s*)[*-]\s+", lambda g: g.group(1) + "• ", line)
        line = re.sub(r"\*\*(.+?)\*\*", lambda g: c("1", g.group(1)), line)
        out.append(line.replace("`", ""))
    return "\n".join(out)
