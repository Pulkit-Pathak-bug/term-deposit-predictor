"""Shared helpers for the milestone tests.

You never edit this file. You edit `checkpoints.toml`, where you tell the
tests where YOUR code lives. Nothing here forces a file, function or class
name on you: every entry is "path/to/your_file.py:your_name".
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _config() -> dict:
    with open(ROOT / "checkpoints.toml", "rb") as f:
        return tomllib.load(f)


def setting(section: str, key: str, default=None):
    """Read a plain value (a number, a path, a field name) from checkpoints.toml."""
    value = _config().get(section, {}).get(key, default)
    if value in ("", None, 0):
        pytest.skip(f"Not declared yet: set [{section}] {key} in checkpoints.toml")
    return value


def load(section: str, key: str):
    """Import the object you declared as "file.py:name" and return it."""
    spec_str = setting(section, key)
    if ":" not in spec_str:
        pytest.fail(f'[{section}] {key} must look like "path/to/file.py:name", got "{spec_str}"')
    file_part, name = spec_str.rsplit(":", 1)
    path = (ROOT / file_part).resolve()
    if not path.exists():
        pytest.fail(f"[{section}] {key} points at {file_part}, which does not exist")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    module_name = "user_" + path.stem
    if module_name in sys.modules:
        module = sys.modules[module_name]
    else:
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    if not hasattr(module, name):
        pytest.fail(f"{file_part} has nothing called {name}")
    return getattr(module, name)


def results() -> dict:
    """Load the results file you declared under [results] path."""
    rel = _config().get("results", {}).get("path", "results.json")
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"No results file yet at {rel}")
    return json.loads(path.read_text(encoding="utf-8"))


def need(d: dict, *keys):
    """Walk nested keys in the results file; skip the test if they are not there yet."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            pytest.skip("results file has no " + ".".join(keys) + " yet")
        cur = cur[k]
    return cur


def readme() -> str:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8").lower() if path.exists() else ""
    if "todo:" in text:
        pytest.fail("README.md still has TODO: placeholders. Replace every one with your own words.")
    return text
