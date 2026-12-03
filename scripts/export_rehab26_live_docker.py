#!/usr/bin/env python3
"""Подготовить ZIP с Dockerfile и необходимыми файлами демо для Dokploy."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = ROOT / "deploy/dokploy"
DEFAULT_OUTPUT = ROOT / "data/processed/rehab26-live-dokploy.zip"
MODEL = "models/rehab26_baseline/squat_geometry.joblib"
SERVER_FILES = (
    "serve_rehab26_live.py",
    "rehab26_live.py",
    "rehab26_repetition_detector.py",
    "rehab26_features.py",
    "predict_rehab26.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    files = {
        "Dockerfile": DEPLOY_DIR / "Dockerfile",
        ".dockerignore": DEPLOY_DIR / "Dockerfile.dockerignore",
        "README.md": DEPLOY_DIR / "README.md",
        "deploy/dokploy/requirements.txt": DEPLOY_DIR / "requirements.txt",
        MODEL: ROOT / MODEL,
    }
    files.update({f"scripts/{name}": ROOT / "scripts" / name for name in SERVER_FILES})
    files.update({f"web/live/{name}": ROOT / "web/live" / name for name in ("index.html", "app.js", "styles.css")})
    for source in files.values():
        if not source.is_file():
            parser.error(f"Файл не найден: {source}")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        draft = Path(tmp) / "bundle.zip"
        with ZipFile(draft, "w", compression=ZIP_DEFLATED) as archive:
            for name, source in files.items():
                archive.write(source, name)
        draft.replace(output)
    print(f"{output} ({output.stat().st_size / 1024:.1f} КиБ)")


if __name__ == "__main__":
    main()
