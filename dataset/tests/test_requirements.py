"""Check that requirements/data.txt stays pip-installable only."""

from __future__ import annotations

from pathlib import Path

REQUIREMENTS_PATH = (
    Path(__file__).resolve().parents[2] / "requirements" / "data.txt"
)
DATA_DEPENDENCIES = (
    "ai2thor==5.0.0",
    "pillow==11.3.0",
    "numpy==1.26.4",
    "pyyaml==6.0.2",
)


def load_requirements() -> list[str]:
    lines = REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines()
    return [
        line.strip()
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_requirements_data_keeps_only_pip_data_dependencies() -> None:
    requirements = load_requirements()
    assert requirements == list(DATA_DEPENDENCIES)
    names = {requirement.split("==", 1)[0].strip().lower() for requirement in requirements}
    assert "habitat-sim" not in names
    assert "habitat-lab" not in names
    assert all("==" in requirement for requirement in requirements)
