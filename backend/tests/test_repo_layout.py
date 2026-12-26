from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

REQUIRED_DIRS = [
    "backend",
    "backend/app",
    "backend/tests",
    "dataset/raw",
    "dataset/processed",
    "dataset/metadata",
    "models",
    "models/vae",
    "models/dit",
    "training",
    "evaluation",
    "scripts",
    "docs/decisions",
    "docs/week1",
    "requirements",
    ".github/workflows",
]

REQUIRED_FILES = [
    "backend/__init__.py",
    "backend/app/__init__.py",
    "backend/tests/__init__.py",
    "dataset/raw/.gitkeep",
    "dataset/processed/.gitkeep",
    "dataset/metadata/.gitkeep",
    "models/__init__.py",
    "models/vae/__init__.py",
    "models/dit/__init__.py",
    "training/__init__.py",
    "evaluation/__init__.py",
    "scripts/__init__.py",
    "docs/decisions/week1.md",
    "docs/week1/.gitkeep",
    "README.md",
    "requirements/base.txt",
    "requirements/dev.txt",
    ".github/workflows/ci.yml",
    "backend/tests/test_repo_layout.py",
]


def test_required_directories_exist():
    missing = [path for path in REQUIRED_DIRS if not (ROOT / path).is_dir()]
    assert not missing, f"missing directories: {missing}"


def test_required_files_exist():
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).is_file()]
    assert not missing, f"missing files: {missing}"


def test_gitignore_keeps_internal_docs_and_process_json():
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "docs/team/" in lines
    assert "dataset/processed/*.npz" in lines
    assert "dataset/processed/*.json" not in lines


def test_reconstruction_requirements_pin_tested_4060_stack():
    lines = (
        ROOT / "requirements" / "reconstruction.txt"
    ).read_text(encoding="utf-8").splitlines()
    assert "--extra-index-url https://download.pytorch.org/whl/cu121" in lines
    assert "torch==2.4.1+cu121" in lines
    assert "transformers==4.57.6" in lines
    assert "depth-anything-3==0.1.1" in lines
    assert "addict==2.4.0" in lines
