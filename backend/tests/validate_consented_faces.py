"""Preflight locally supplied consented images before running the evaluator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp"}
IDENTITIES = ("person_01", "person_02", "person_03")
REQUIRED_FIELDS = ("filename", "identity_id", "source", "consent_status", "permission_scope")


def validate(input_dir: Path) -> list[str]:
    errors: list[str] = []
    manifest_path = input_dir / "dataset_manifest.json"
    if not manifest_path.is_file():
        return [f"Missing manifest: {manifest_path}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Could not read manifest: {exc}"]

    rows = manifest.get("images") if isinstance(manifest, dict) else None
    if not isinstance(rows, list):
        return ['Manifest must contain an "images" array.']

    listed: dict[tuple[str, str], dict] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"images[{index}] must be an object.")
            continue
        missing = [field for field in REQUIRED_FIELDS if not isinstance(row.get(field), str) or not row[field].strip()]
        if missing:
            errors.append(f"images[{index}] missing non-empty fields: {', '.join(missing)}.")
            continue
        identity = row["identity_id"]
        filename = row["filename"]
        if identity not in IDENTITIES:
            errors.append(f"images[{index}] has unknown identity_id {identity!r}.")
            continue
        if Path(filename).name != filename:
            errors.append(f"images[{index}] filename must be a basename, not a path: {filename!r}.")
            continue
        key = (identity, filename)
        if key in listed:
            errors.append(f"Duplicate manifest entry: {identity}/{filename}.")
        listed[key] = row
        if row["consent_status"].strip().lower() != "confirmed":
            errors.append(f"{identity}/{filename} consent_status must be 'confirmed'.")

    populated_identities = 0
    for identity in IDENTITIES:
        identity_dir = input_dir / identity
        files = sorted(path for path in identity_dir.iterdir() if path.is_file()) if identity_dir.is_dir() else []
        unsupported = [path.name for path in files if path.suffix.lower() not in SUPPORTED]
        for filename in unsupported:
            errors.append(f"{identity}/{filename} has an unsupported image extension.")
        supported_files = [path for path in files if path.suffix.lower() in SUPPORTED]
        if supported_files:
            populated_identities += 1
        if 0 < len(supported_files) < 2:
            errors.append(f"{identity} has {len(supported_files)} supported image(s); at least 2 are required.")
        for path in supported_files:
            if (identity, path.name) not in listed:
                errors.append(f"Image is missing from manifest: {identity}/{path.name}.")

    actual = {(identity, path.name)
              for identity in IDENTITIES
              for path in (input_dir / identity).glob("*")
              if path.is_file() and path.suffix.lower() in SUPPORTED}
    for identity, filename in listed:
        if (identity, filename) not in actual:
            errors.append(f"Manifest image is missing or unsupported: {identity}/{filename}.")
    if populated_identities == 0:
        errors.append("At least one identity must contain two supported, manifested images.")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[2] / "consented_faces")
    args = parser.parse_args()
    errors = validate(args.input_dir)
    if errors:
        print("Dataset validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("Dataset validation passed: at least one identity has two or more supported, manifested images.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
