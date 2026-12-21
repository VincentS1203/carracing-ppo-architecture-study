from __future__ import annotations

import platform
from importlib.metadata import version


def runtime_metadata() -> dict[str, object]:
    return {
        "python_version": platform.python_version(),
        "package_versions": {
            name: version(name) for name in ("gymnasium", "stable-baselines3", "numpy", "torch")
        },
    }
