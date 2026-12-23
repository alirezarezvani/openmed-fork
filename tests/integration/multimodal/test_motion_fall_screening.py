"""Stored motion record to fall-event candidates, offline and in one pass."""

import json
import socket

import pytest

from openmed.multimodal.sensors.fall_events import ScreeningState, screen_fall_events
from openmed.multimodal.sensors.motion import MotionChannel
from tests.fixtures.multimodal.motion import scenario

pytestmark = pytest.mark.integration

RATE_HZ = 100.0
WINDOW, STEP = 1000, 250  # 10 s windows every 2.5 s
TIMELINE = ("walking", "fast_sit_down", "fall_forward", "standing", "jump")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket, "socket", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)


def _screen_recording(samples):
    """Store, reload and screen a recording through overlapping windows."""
    results = []
    for start in range(0, len(samples) - WINDOW + 1, STEP):
        channel = MotionChannel(
            kind="accelerometer",
            unit="m/s^2",
            sample_rate_hz=RATE_HZ,
            samples=samples[start : start + WINDOW],
            start_offset_seconds=start / RATE_HZ,
        )
        stored = json.dumps(channel.to_record())
        reloaded = MotionChannel.from_record(json.loads(stored))
        assert reloaded == channel
        results.append(screen_fall_events(reloaded))
    return results


def _recording(names):
    return tuple(
        tuple(value * 9.80665 for value in sample)
        for seed, name in enumerate(names)
        for sample in scenario(name, rate_hz=RATE_HZ, seed=seed).samples
    )


def test_recording_with_one_fall_gives_that_fall_only():
    results = _screen_recording(_recording(TIMELINE))
    candidates = [c for result in results for c in result.candidates]
    assert {round(c.onset_seconds, 2) for c in candidates} == {24.0}
    assert all(c.requires_user_confirmation is True for c in candidates)
    reports = [json.loads(result.to_json()) for result in results]
    assert sum(report["candidate_count"] for report in reports) == len(candidates)


def test_recording_with_a_dropout_abstains_in_every_window_that_holds_it():
    samples = list(_recording(("standing", "standing")))
    samples[900:950] = [None] * 50
    results = _screen_recording(tuple(samples))
    for index, result in enumerate(results):
        holds_gap = index * STEP < 950 and index * STEP + WINDOW > 900
        expected = (
            ScreeningState.ABSTAINED if holds_gap else ScreeningState.NO_CANDIDATE
        )
        assert result.state is expected
    assert results[-1].state is ScreeningState.NO_CANDIDATE
