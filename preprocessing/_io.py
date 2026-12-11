"""Read manifests and write results atomically."""

import json
import os
from pathlib import Path
import uuid


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=lambda a: a.item())
        temporary.write_text(payload + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
