import json
from pathlib import Path

from backend.tests.validate_consented_faces import validate


def write_dataset(root: Path, identities: dict[str, list[str]]) -> None:
    rows = []
    for identity, filenames in identities.items():
        identity_dir = root / identity
        identity_dir.mkdir(parents=True, exist_ok=True)
        for filename in filenames:
            (identity_dir / filename).write_bytes(b"local test fixture")
            rows.append({
                "filename": filename,
                "identity_id": identity,
                "source": "test fixture",
                "consent_status": "confirmed",
                "permission_scope": "automated validator test",
            })
    (root / "dataset_manifest.json").write_text(
        json.dumps({"schema_version": 1, "images": rows}), encoding="utf-8"
    )


def test_accepts_one_identity_with_two_valid_images(tmp_path: Path) -> None:
    write_dataset(tmp_path, {"person_01": ["one.jpg", "two.png"]})

    assert validate(tmp_path) == []


def test_accepts_multiple_identities_with_two_valid_images_each(tmp_path: Path) -> None:
    write_dataset(tmp_path, {
        "person_01": ["one.jpg", "two.png"],
        "person_03": ["three.jpeg", "four.webp"],
    })

    assert validate(tmp_path) == []
