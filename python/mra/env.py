"""Reads the repo's .env file, for every command that needs it."""

import os
from pathlib import Path

# MRA_ENV_FILE moves it, e.g. onto the data volume in Docker
ENV_FILE = Path(os.environ.get("MRA_ENV_FILE", ".env"))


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


def save_env(path: Path, key: str, value: str) -> None:
    """Set one variable in the .env file and in this process. Other lines are kept."""
    lines = path.read_text().splitlines() if path.is_file() else []
    matches = [i for i, line in enumerate(lines) if line.split("=", 1)[0].strip() == key and "=" in line]
    if matches:
        lines[matches[0]] = f"{key}={value}"
    else:
        lines.append(f"{key}={value}")

    tmp = path.with_name(path.name + ".tmp")
    tmp.touch(mode=0o600)  # it holds a secret: owner only, from the start
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)
    os.environ[key] = value
