"""Compile rcd._core into the source folder. `poetry install` runs this, see tool.poetry.build in pyproject.toml."""

import subprocess

subprocess.run(["maturin", "develop", "--release", "--skip-install"], check=True)
