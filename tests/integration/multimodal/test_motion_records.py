"""Stored motion records loaded and validated in a fresh, offline process."""

import json
import subprocess
import sys

import pytest

from openmed.multimodal.sensors.motion import MotionChannel

pytestmark = pytest.mark.integration

SENTINEL = 7.123456
LOADER = """
import json, socket, sys

def denied(*args, **kwargs):
    raise AssertionError("network forbidden")

socket.socket.connect = socket.getaddrinfo = denied

from openmed.multimodal.sensors.motion import MotionChannel

with open(sys.argv[1], encoding="utf-8") as stored:
    channel = MotionChannel.from_record(json.load(stored))
print(channel.to_json())
"""


def _load(path):
    return subprocess.run(
        [sys.executable, "-c", LOADER, str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.fixture
def stored(tmp_path):
    channel = MotionChannel(
        kind="accelerometer",
        unit="m/s^2",
        sample_rate_hz=50,
        samples=((SENTINEL, 9.8, 0.0), None, (0.1, 9.7, SENTINEL)),
        start_offset_seconds=12.5,
    )
    path = tmp_path / "motion.json"
    path.write_text(json.dumps(channel.to_record()), encoding="utf-8")
    return path, channel


def test_stored_record_loads_to_the_same_content_free_report(stored):
    path, channel = stored
    result = _load(path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == channel.to_json()
    report = json.loads(result.stdout)
    assert (report["sample_count"], report["missing_count"]) == (3, 1)
    assert str(SENTINEL) not in result.stdout + result.stderr


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"unit": "G"}, "invalid_unit"),
        ({"sample_rate_hz": 5000}, "invalid_sample_rate"),
        ({"samples": [[SENTINEL, 0.0], [0.0, 1.0, 0.0]]}, "axis_mismatch"),
        ({"samples": [[SENTINEL, float("nan"), 0.0], None]}, "invalid_sample"),
        ({"start_offset_seconds": "2026-01-01T00:00:00Z"}, "absolute_timestamp"),
        ({"device_id": "SYNTHETIC-DEVICE"}, "invalid_record"),
    ],
)
def test_altered_record_fails_with_its_code_and_no_content(stored, change, code):
    path, _ = stored
    record = {**json.loads(path.read_text(encoding="utf-8")), **change}
    path.write_text(json.dumps(record), encoding="utf-8")
    result = _load(path)
    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr.strip().endswith(f"MotionContractError: {code}")
    for content in (str(SENTINEL), "2026-01-01", "SYNTHETIC-DEVICE"):
        assert content not in result.stderr
