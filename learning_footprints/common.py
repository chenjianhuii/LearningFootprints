"""Configuration, immutable input checks, and atomic experiment outputs."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = (
    "gsm8k_rollout",
    "gsm8k_reference",
    "hard_math_rollout",
    "hard_math_reference",
    "instruction_sft",
    "pretraining_text",
    "code_sft",
)
COMPONENTS = ("total", "rep", "head")
SGD_LR = 6.95045799804084e-6
RADIUS = 0.022184060549037637
SEED = 20261214


class MissingInput(FileNotFoundError):
    """The exact requested job is blocked by an unavailable input."""


def require(path: Path) -> Path:
    if not path.exists():
        raise MissingInput(f"Required artifact is missing: {path}")
    return path


def read_json(path: Path):
    return json.loads(require(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    with require(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    atomic_text(
        path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def write_csv(path: Path, rows) -> None:
    import io

    rows = list(rows)
    if not rows:
        raise ValueError(f"No qualifying rows for {path}")
    table = io.StringIO(newline="")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(table, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, table.getvalue())


def digest(data) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def assert_disjoint(**splits) -> None:
    seen = {}
    for name, keys in splits.items():
        for key in set(keys):
            if key in seen:
                raise ValueError(
                    f"Problem {key} appears in both {seen[key]} and {name}"
                )
            seen[key] = name


def get_config(path: Path):
    cfg = read_json(path)
    cfg["output"] = str(Path(cfg["output"]).expanduser().resolve())
    return cfg


def checkpoint(cfg, model):
    """Resolve a local checkpoint or download the configured public revision."""
    entry = cfg["models"][model]
    if entry.get("path"):
        return require(Path(entry["path"]).expanduser().resolve())
    if entry.get("requires_revision_or_path") and not entry.get("revision"):
        raise MissingInput(f"Specify a verified revision or local public checkpoint path for {model}")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(entry["repository"], revision=entry.get("revision"),
                                  local_files_only=cfg.get("offline", False),
                                  allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.tiktoken", "*.jinja"]))
