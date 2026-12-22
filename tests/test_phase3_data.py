"""Phase 3 tests: synchronized data collection tool."""

from pathlib import Path

from segregator.data.collector import DataCollector, load_manifest
from segregator.drivers.mock import (
    MockCamera,
    MockInductiveSensor,
    MockSpectralSensor,
    SimulationWorld,
)


def test_data_collector_saves_image_spectrum_and_manifest(tmp_path: Path):
    world = SimulationWorld()
    cam = MockCamera(world, width=128, height=96)
    spec = MockSpectralSensor(world)
    metal = MockInductiveSensor(world)
    cam.open()
    spec.open()

    collector = DataCollector(tmp_path, cam, spec, metal)
    world.place_item("plastic")
    recs = collector.capture_sample(label="plastic", object_id="obj_001", n_frames=2, n_spectra=3)

    assert len(recs) == 2
    for r in recs:
        assert r.label == "plastic"
        assert r.object_id == "obj_001"
        assert len(r.spectrum) == 18
        assert not r.metal_triggered
        assert (tmp_path / r.image_path).exists()

    loaded = load_manifest(tmp_path)
    assert len(loaded) == 2
    assert loaded[0].object_id == "obj_001"

    cam.close()
    spec.close()
