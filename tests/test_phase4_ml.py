"""Phase 4 tests: object-level split, spectral training, and evaluation metrics."""

from pathlib import Path

from segregator.data.collector import DataCollector
from segregator.drivers.mock import (
    MockCamera,
    MockInductiveSensor,
    MockSpectralSensor,
    SimulationWorld,
)
from segregator.ml.dataset import split_by_object
from segregator.ml.evaluate import compute_metrics
from segregator.ml.train_spectral import train_spectral_model


def test_object_level_split_has_no_leakage(tmp_path: Path):
    world = SimulationWorld()
    cam = MockCamera(world, width=64, height=64)
    spec = MockSpectralSensor(world)
    metal = MockInductiveSensor(world)
    cam.open()
    spec.open()
    collector = DataCollector(tmp_path, cam, spec, metal)

    records = []
    for cls in ["plastic", "metal", "glass"]:
        for i in range(4):
            world.place_item(cls)
            records.extend(
                collector.capture_sample(label=cls, object_id=f"{cls}_{i}", n_frames=2, n_spectra=2)
            )

    train, test = split_by_object(records, test_size=0.25, random_state=42)
    train_objs = {r.object_id for r in train}
    test_objs = {r.object_id for r in test}
    assert train_objs.isdisjoint(test_objs)
    assert len(train) > 0 and len(test) > 0

    model = train_spectral_model(train, output_path=tmp_path / "spec.joblib")
    X_test = [r.spectrum for r in test]
    y_test = [r.label for r in test]
    y_pred = model.predict(X_test).tolist()

    report = compute_metrics(y_test, y_pred, labels=["plastic", "metal", "glass"])
    assert 0.0 <= report.accuracy <= 1.0
    assert len(report.confusion_matrix) == 3

    cam.close()
    spec.close()
