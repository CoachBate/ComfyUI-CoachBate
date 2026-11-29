"""Server-side `%date:...%` expansion for filename prefixes.

The frontend expands `%date:yyMMdd%` only on the stock save nodes, when it
queues the prompt. A custom node's prefix (or any prompt posted through the API)
reaches Python with the literal token, so nodes that write files expand it here.
Format letters follow the frontend: yyyy, yy, MM/M, dd/d, hh/h (24-hour; HH/H
accepted too), mm/m, ss/s. Doubled letters are zero-padded.
"""

import re
from datetime import datetime

DATE_TOKEN_RE = re.compile(r"%date:([^%]+)%")
_FORMAT_RE = re.compile(r"yyyy|yy|MM?|dd?|[hH][hH]?|mm?|ss?")


def format_date(date_format, now=None):
    now = now or datetime.now()
    parts = {"M": now.month, "d": now.day, "h": now.hour, "H": now.hour, "m": now.minute, "s": now.second}

    def one(match):
        token = match.group(0)
        if token == "yyyy":
            return f"{now.year:04d}"
        if token == "yy":
            return f"{now.year % 100:02d}"
        value = parts[token[0]]
        return f"{value:02d}" if len(token) == 2 else str(value)

    return _FORMAT_RE.sub(one, date_format)


def expand_date_tokens(text, now=None):
    """Replace every `%date:FORMAT%` in text; anything else is left untouched."""
    if not isinstance(text, str) or "%date:" not in text:
        return text
    now = now or datetime.now()
    return DATE_TOKEN_RE.sub(lambda match: format_date(match.group(1), now), text)
