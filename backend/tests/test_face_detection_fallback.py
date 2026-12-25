import numpy as np

from backend.services import face_detection
from backend.services.face_detection import FaceObservation


def observation(box=(0.25, 0.25, 0.75, 0.75), *, landmark_count=478, offset=0.0):
    x0, y0, x1, y1 = box
    points = [(x0 + (x1 - x0) * 0.5 + offset, y0 + (y1 - y0) * 0.5, 0.0)
              for _ in range(landmark_count)]
    if landmark_count >= 264:
        points[33] = (x0 + (x1 - x0) * 0.25 + offset, y0 + (y1 - y0) * 0.35, 0.0)
        points[263] = (x0 + (x1 - x0) * 0.75 + offset, y0 + (y1 - y0) * 0.35, 0.0)
        points[152] = (x0 + (x1 - x0) * 0.5 + offset, y0 + (y1 - y0) * 0.8, 0.0)
    aligned = np.zeros((160, 160, 3), dtype=np.uint8)
    transform = np.asarray([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
    return FaceObservation((0, 0, 10, 10), box, points, aligned, transform)


def image():
    return np.zeros((800, 1000, 3), dtype=np.uint8)


def test_default_detection_returns_unchanged_without_running_fallbacks(monkeypatch):
    expected = [observation()]
    calls = []
    monkeypatch.setattr(face_detection, "_get_detector", lambda: object())
    monkeypatch.setattr(face_detection, "_run_detector", lambda rgb, detector: calls.append(rgb.shape) or expected)

    result = face_detection.detect_faces(image())

    assert result is expected
    assert len(calls) == 1


def test_low_presence_detector_is_separate_and_does_not_change_default(monkeypatch):
    thresholds = []
    monkeypatch.setattr(face_detection, "_DETECTOR", None)
    monkeypatch.setattr(face_detection, "_LOW_PRESENCE_DETECTOR", None)
    monkeypatch.setattr(
        face_detection,
        "_make_detector",
        lambda *, min_face_presence_confidence=0.5: thresholds.append(min_face_presence_confidence) or object(),
    )

    standard = face_detection._get_detector()
    low_presence = face_detection._get_low_presence_detector()

    assert standard is not low_presence
    assert thresholds == [0.5, 0.1]


def test_crop_consensus_maps_boxes_landmarks_and_alignment_transform(monkeypatch):
    # The same original-space box represented in both crop coordinate systems.
    first = observation((0.25, 0.25, 0.75, 0.75))
    second = observation((125 / 450, 0.25, 325 / 450, 0.75))
    outcomes = [[], [first], [second]]
    monkeypatch.setattr(face_detection, "_get_detector", lambda: object())
    monkeypatch.setattr(face_detection, "_run_detector", lambda *_: outcomes.pop(0))

    result = face_detection.detect_faces(image())

    assert len(result) == 1
    face = result[0]
    assert face.bounding_box == (450, 324, 550, 432)
    assert face.normalized_box == (0.45, 0.405, 0.55, 0.54)
    assert len(face.landmarks) == 478
    assert np.allclose(face.landmarks[33][:2], (0.45, 0.405))
    assert np.allclose(face.alignment_transform, np.asarray([[1, 0, -298], [0, 1, -117]]))


def test_crop_iou_threshold_rejects_disagreement_and_runs_clahe(monkeypatch):
    crop_a = observation((0.1, 0.1, 0.4, 0.4))
    crop_b = observation((0.6, 0.6, 0.9, 0.9))
    contrast_face = observation((0.2, 0.2, 0.8, 0.8))
    outcomes = [[], [crop_a], [crop_b], [contrast_face]]
    monkeypatch.setattr(face_detection, "_get_detector", lambda: object())
    monkeypatch.setattr(face_detection, "_run_detector", lambda *_: outcomes.pop(0))

    result = face_detection.detect_faces(image())

    assert len(result) == 1 and result[0] is contrast_face
    assert outcomes == []


def test_invalid_crop_landmarks_do_not_pass_consensus(monkeypatch):
    invalid = observation(landmark_count=477)
    valid = observation()
    contrast_face = observation((0.2, 0.2, 0.8, 0.8))
    outcomes = [[], [invalid], [valid], [contrast_face]]
    monkeypatch.setattr(face_detection, "_get_detector", lambda: object())
    monkeypatch.setattr(face_detection, "_run_detector", lambda *_: outcomes.pop(0))

    result = face_detection.detect_faces(image())

    assert len(result) == 1 and result[0] is contrast_face
    assert outcomes == []


def test_low_presence_fallback_requires_original_and_contrast_agreement(monkeypatch):
    crop_a = observation((0.1, 0.1, 0.4, 0.4))
    crop_b = observation((0.6, 0.6, 0.9, 0.9))
    original_candidate = observation((0.2, 0.2, 0.6, 0.6))
    enhanced_candidate = observation((0.22, 0.22, 0.62, 0.62))
    outcomes = [[], [crop_a], [crop_b], [], [original_candidate], [enhanced_candidate]]
    monkeypatch.setattr(face_detection, "_get_detector", lambda: object())
    monkeypatch.setattr(face_detection, "_get_low_presence_detector", lambda: object())
    monkeypatch.setattr(face_detection, "_run_detector", lambda *_: outcomes.pop(0))

    result = face_detection.detect_faces(image())

    assert len(result) == 1 and result[0] is original_candidate
    assert outcomes == []


def test_unmatched_low_presence_candidates_return_unresolved_empty_result(monkeypatch):
    outcomes = [
        [],
        [observation((0.1, 0.1, 0.4, 0.4))],
        [observation((0.6, 0.6, 0.9, 0.9))],
        [],
        [observation((0.1, 0.1, 0.4, 0.4))],
        [observation((0.6, 0.6, 0.9, 0.9))],
    ]
    monkeypatch.setattr(face_detection, "_get_detector", lambda: object())
    monkeypatch.setattr(face_detection, "_get_low_presence_detector", lambda: object())
    monkeypatch.setattr(face_detection, "_run_detector", lambda *_: outcomes.pop(0))

    assert face_detection.detect_faces(image()) == []


def test_crop_consensus_requires_iou_threshold_and_deduplicates_pairs():
    same = observation((0.2, 0.2, 0.6, 0.6))
    near = observation((0.22, 0.22, 0.62, 0.62))
    far = observation((0.7, 0.7, 0.9, 0.9))

    matches = face_detection._matching_observations([same, near], [same, far])

    assert len(matches) == 1
    assert matches[0] is same
    assert face_detection._box_iou(same, near) >= face_detection.CROP_IOU_THRESHOLD


def test_fallback_rejects_non_finite_landmarks():
    invalid = observation()
    invalid.landmarks[22] = (float("nan"), 0.5, 0.0)

    assert not face_detection._valid_fallback_observation(invalid)
