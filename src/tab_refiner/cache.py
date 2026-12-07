"""Only committed, readable cache documents are reusable."""

import json


def read_cache(path, required):
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf8"))
        if (
            not isinstance(value, dict)
            or not required <= value.keys()
            or not isinstance(value.get("frames"), list)
        ):
            return None
        return value
    except (ValueError, UnicodeError):
        return None
