"""Phase 5 tests: weighted late fusion, metal boost, and threshold rejection."""

from segregator.ml.fusion import fuse_probabilities


CLASSES = ["plastic", "paper_cardboard", "metal", "glass", "other_reject"]


def test_late_fusion_combines_modalities():
    img_p = {"plastic": 0.7, "paper_cardboard": 0.1, "metal": 0.1, "glass": 0.05, "other_reject": 0.05}
    spec_p = {"plastic": 0.8, "paper_cardboard": 0.05, "metal": 0.05, "glass": 0.05, "other_reject": 0.05}

    pred, conf, fused = fuse_probabilities(CLASSES, img_p, spec_p, metal_triggered=False)
    assert pred == "plastic"
    assert conf > 0.7
    assert abs(sum(fused.values()) - 1.0) < 1e-6


def test_metal_sensor_boost_overrides_weak_visual():
    img_p = {"plastic": 0.45, "paper_cardboard": 0.1, "metal": 0.35, "glass": 0.05, "other_reject": 0.05}
    spec_p = {"plastic": 0.30, "paper_cardboard": 0.1, "metal": 0.50, "glass": 0.05, "other_reject": 0.05}

    pred, conf, _ = fuse_probabilities(CLASSES, img_p, spec_p, metal_triggered=True, metal_boost=0.35)
    assert pred == "metal"
    assert conf > 0.55


def test_low_confidence_routes_to_reject():
    img_p = {"plastic": 0.25, "paper_cardboard": 0.25, "metal": 0.2, "glass": 0.2, "other_reject": 0.1}
    spec_p = {"plastic": 0.25, "paper_cardboard": 0.25, "metal": 0.2, "glass": 0.2, "other_reject": 0.1}

    pred, conf, _ = fuse_probabilities(CLASSES, img_p, spec_p, metal_triggered=False, confidence_threshold=0.55)
    assert pred == "other_reject"
    assert conf < 0.55
