from backend.avatar_engine.animation import RollingMetrics, smooth_blendshapes, smooth_toward
from backend.avatar_engine.expressions import analyze_expressions
from backend.avatar_engine.gaze import gaze_from_blendshapes


def test_gaze_keeps_left_and_right_axes_and_averages_them():
    gaze = gaze_from_blendshapes({
        "eyeLookOutLeft": 0.8,
        "eyeLookUpLeft": 0.4,
        "eyeLookInRight": 0.6,
        "eyeLookDownRight": 0.2,
    })
    assert gaze["left"] == {"horizontal": 0.8, "vertical": 0.4}
    assert gaze["right"] == {"horizontal": 0.6, "vertical": -0.2}
    assert gaze["horizontal"] == 0.7
    assert gaze["vertical"] == 0.1


def test_gaze_subject_left_right_up_down_and_neutral_conventions():
    # Positive horizontal means the subject looks left; positive vertical means up.
    subject_left = gaze_from_blendshapes({"eyeLookOutLeft": 1, "eyeLookInRight": 1})
    subject_right = gaze_from_blendshapes({"eyeLookInLeft": 1, "eyeLookOutRight": 1})
    up = gaze_from_blendshapes({"eyeLookUpLeft": 1, "eyeLookUpRight": 1})
    down = gaze_from_blendshapes({"eyeLookDownLeft": 1, "eyeLookDownRight": 1})
    neutral = gaze_from_blendshapes({})

    assert subject_left["horizontal"] == 1
    assert subject_right["horizontal"] == -1
    assert up["vertical"] == 1
    assert down["vertical"] == -1
    assert neutral["horizontal"] == neutral["vertical"] == 0


def test_expression_classifier_covers_six_requested_states():
    cases = [
        ({"mouthSmileLeft": 1, "mouthSmileRight": 1}, "happy"),
        ({"mouthFrownLeft": 1, "mouthFrownRight": 1}, "sad"),
        ({"browDownLeft": 1, "browDownRight": 1}, "angry"),
        ({"eyeWideLeft": 1, "eyeWideRight": 1}, "surprised"),
        ({"browDownLeft": 1}, "confused"),
        ({}, "neutral"),
    ]
    for blendshapes, expected in cases:
        assert analyze_expressions(blendshapes)["expression"] == expected


def test_expression_mouth_channels_are_webcam_derived():
    result = analyze_expressions({"jawOpen": 0.8, "mouthFunnel": 0.6, "mouthSmileLeft": 0.4})
    assert result["mouth"]["mouth_open"] > 0.7
    assert result["mouth"]["visemes"]["oh"] >= 0.6
    assert result["lip_sync_status"] == "Mouth moving · webcam"


def test_smoothing_is_frame_rate_aware_and_metrics_are_bounded():
    assert smooth_toward(0, 1, 0, 12) == 0
    assert 0 < smooth_toward(0, 1, 0.1, 12) < 1
    result = smooth_blendshapes({"jawOpen": 0}, {"jawOpen": 1, "eyeBlinkLeft": 1}, 0.1)
    assert 0 < result["jawOpen"] < 1
    assert result["eyeBlinkLeft"] > result["jawOpen"]
    metrics = RollingMetrics(capacity=3)
    for value in (1, 2, 3, 4):
        metrics.add("inference", value)
    assert metrics.summary("inference") == {"latest": 4.0, "mean": 3.0, "p50": 3.0, "p95": 4.0, "count": 3}
