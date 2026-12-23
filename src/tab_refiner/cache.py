"""Only committed, readable cache documents are reusable."""

import json


def read_cache(path, required, *, list_fields=("frames",)):
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf8"))
        if (
            not isinstance(value, dict)
            or not required <= value.keys()
            or not all(isinstance(value.get(field), list) for field in list_fields)
        ):
            return None
        return value
    except (OSError, ValueError, UnicodeError):
        return None
