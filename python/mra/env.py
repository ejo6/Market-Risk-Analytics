"""Reads the repo's .env file, for every command that needs it."""

import os
from pathlib import Path


def load_dotenv(path: Path) -> None:
    # Minimal .env reader: KEY=VALUE lines and # comments. Never overrides the real environment.
    
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value.strip():
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
