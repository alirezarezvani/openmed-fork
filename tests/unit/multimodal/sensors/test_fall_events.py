"""Fall-like event candidates: baseline rule, abstention, model path and privacy."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import math
import random
import re
from pathlib import Path

import pytest

from openmed.multimodal.sensors import fall_events
from openmed.multimodal.sensors.fall_events import (
    FALL_EVENT_NOTICE,
    DetectionPath,
    FallEventAbstention,
    FallEventCandidate,
    FallEventError,
    FallEventEvidence,
    FallEventPolicy,
    FallEventScreening,
    ScreeningState,
    screen_fall_events,
)
from openmed.multimodal.sensors.motion import MotionChannel
from tests.fixtures.multimodal.motion import (
    SCENARIOS,
    MotionFixtureError,
    MotionSpec,
    scenario,
    synthetic_motion_window,
)

FALLS = ("fall_backward", "fall_forward", "fall_lateral", "soft_fall")
ACTIVITIES = (
    "standing",
    "walking",
    "fast_sit_down",
    "lying_down",
    "stumble_recover",
    "jump",
)
DOCS = Path(__file__).resolve().parents[4] / "docs/multimodal/fall-event-candidates.md"


def channel(samples, rate_hz=100.0, unit="g", start=0.0, kind="accelerometer"):
    return MotionChannel(
        kind=kind,
        unit=unit,
        sample_rate_hz=rate_hz,
        samples=tuple(samples),
        start_offset_seconds=start,
    )


def screen(name, policy=None, *, classifier=None, **overrides):
    window = scenario(name, **overrides)
    result = screen_fall_events(
        channel(window.samples, window.rate_hz), policy, classifier=classifier
    )
    return result, window.truth


def mapped(samples, function):
    return [None if s is None else function(*s) for s in samples]


class Model:
    """Synthetic classifier that returns one fixed answer and records its input."""

    def __init__(self, answer):
        self.answer = answer
        self.windows = []

    def score_window(self, window):
        self.windows.append(window)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


# Baseline rule at the default policy


@pytest.mark.parametrize("rate_hz", [50.0, 100.0, 200.0])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("name", FALLS)
def test_each_synthetic_fall_gives_one_candidate_at_its_onset(name, seed, rate_hz):
    result, truth = screen(name, rate_hz=rate_hz, seed=seed)
    assert result.state is ScreeningState.CANDIDATES
    assert result.reasons == ()
    (candidate,) = result.candidates
    assert abs(candidate.onset_seconds - truth.onset_time_s) <= 0.05
    assert candidate.path is DetectionPath.BASELINE
    assert candidate.model_score is None
    assert candidate.requires_user_confirmation is True


@pytest.mark.parametrize("rate_hz", [50.0, 100.0, 200.0])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("name", ACTIVITIES)
def test_activities_of_daily_living_give_no_candidate(name, seed, rate_hz):
    result, _ = screen(name, rate_hz=rate_hz, seed=seed)
    assert result.state is ScreeningState.NO_CANDIDATE
    assert result.candidates == () and result.reasons == ()


def test_every_curated_scenario_is_covered():
    assert set(SCENARIOS) == {*FALLS, *ACTIVITIES, "device_drop", "fall_with_gap"}


def test_dropped_device_is_a_known_extra_candidate_with_its_free_fall_reported():
    dropped, _ = screen("device_drop")
    fallen, _ = screen("fall_backward")
    assert len(dropped.candidates) == 1
    assert dropped.candidates[0].evidence.free_fall_seconds >= 0.4
    assert fallen.candidates[0].evidence.free_fall_seconds == 0.0


@pytest.mark.parametrize("name", ["fast_sit_down", "jump"])
def test_orientation_step_is_what_rejects_upright_impacts(name):
    plain = FallEventPolicy(orientation_change_deg=0)
    assert screen(name)[0].impact_count == 1
    assert len(screen(name, plain)[0].candidates) == 1


def test_no_impact_threshold_can_replace_the_orientation_step():
    # The synthetic jump lands harder than the soft fall, so impact plus
    # inactivity alone never gives the expected result for both.
    for impact_g in (1.2, 1.8, 2.0, 2.2, 2.4, 3.0, 3.6, 4.0):
        plain = FallEventPolicy(orientation_change_deg=0, impact_g=impact_g)
        soft_fall = bool(screen("soft_fall", plain)[0].candidates)
        jump = bool(screen("jump", plain)[0].candidates)
        assert not (soft_fall and not jump)


def test_fall_that_ends_seated_is_a_known_miss_unless_the_step_is_off():
    # A hard landing that ends upright, as after a fall onto a chair.
    seated = {"peak_g": 5.0}
    assert screen("fast_sit_down", **seated)[0].state is ScreeningState.NO_CANDIDATE
    plain = FallEventPolicy(orientation_change_deg=0)
    assert len(screen("fast_sit_down", plain, **seated)[0].candidates) == 1


def test_inactivity_step_is_what_rejects_resumed_movement():
    plain = FallEventPolicy(orientation_change_deg=0)
    assert screen("stumble_recover", plain)[0].candidates == ()
    loose = FallEventPolicy(orientation_change_deg=0, inactivity_rms_g=1)
    assert len(screen("stumble_recover", loose)[0].candidates) == 1


def test_impact_threshold_is_inclusive_and_configurable():
    result, _ = screen("fall_backward")
    peak = result.candidates[0].evidence.impact_g
    at = FallEventPolicy(impact_g=peak)
    above = FallEventPolicy(impact_g=math.nextafter(peak, 16))
    assert len(screen("fall_backward", at)[0].candidates) == 1
    assert screen("fall_backward", above)[0].state is ScreeningState.NO_CANDIDATE


def test_evidence_matches_the_synthetic_fall():
    result, truth = screen("fall_backward", noise_g=0.005)
    evidence = result.candidates[0].evidence
    assert evidence.impact_g >= truth.peak_g
    assert evidence.inactivity_rms_g < 0.02
    assert evidence.orientation_change_deg == pytest.approx(90, abs=2)
    assert evidence.window_start_seconds == pytest.approx(truth.onset_time_s - 2)
    assert truth.onset_time_s + 2.9 < evidence.window_end_seconds < 7.2


# Units, axes and clock


def test_metres_per_second_squared_gives_the_same_candidate():
    window = scenario("fall_backward")
    si = mapped(window.samples, lambda *s: tuple(v * 9.80665 for v in s))
    (a,) = screen_fall_events(channel(window.samples)).candidates
    (b,) = screen_fall_events(channel(si, unit="m/s^2")).candidates
    assert a.onset_seconds == b.onset_seconds
    for name in ("impact_g", "inactivity_rms_g", "orientation_change_deg"):
        assert getattr(a.evidence, name) == pytest.approx(getattr(b.evidence, name))


@pytest.mark.parametrize("name", [*FALLS, *ACTIVITIES])
@pytest.mark.parametrize(
    "convert",
    [
        lambda x, y, z: (-x, -y, -z),
        lambda x, y, z: (z, x, y),
        lambda x, y, z: (x, (y - z) / math.sqrt(2), (y + z) / math.sqrt(2)),
    ],
    ids=["negated", "permuted", "tilted"],
)
def test_result_does_not_depend_on_the_axis_convention(name, convert):
    window = scenario(name)
    expected = screen_fall_events(channel(window.samples))
    result = screen_fall_events(channel(mapped(window.samples, convert)))
    assert result.state is expected.state
    assert [c.onset_seconds for c in result.candidates] == [
        c.onset_seconds for c in expected.candidates
    ]


def test_onset_is_on_the_recording_clock():
    window = scenario("fall_backward")
    result = screen_fall_events(channel(window.samples, start=100.0))
    (candidate,) = result.candidates
    assert candidate.onset_seconds == 100.0 + window.truth.onset_time_s
    assert candidate.evidence.window_start_seconds == 102.0


# Several impacts and window edges


def test_fall_after_vigorous_movement_is_not_hidden_by_an_earlier_peak():
    window = scenario("fall_backward", onset_s=8.0, duration_s=14.0, peak_g=3.0)
    samples = list(window.samples)
    for index in range(50, 700, 40):  # stronger than the fall, 0.4 s apart
        samples[index] = (0.0, 5.0, 0.0)
    samples[750] = (0.0, 1.9, 0.0)  # joins the movement and the fall
    result = screen_fall_events(channel(samples))
    assert result.impact_count == 1
    assert [c.onset_seconds for c in result.candidates] == [8.0]


def test_separate_falls_in_one_window_are_separate_candidates():
    first = scenario("fall_backward").samples
    second = scenario("fall_forward", seed=1).samples
    result = screen_fall_events(channel(first + second))
    assert [c.onset_seconds for c in result.candidates] == [4.0, 14.0]


@pytest.mark.parametrize(("start", "stop"), [(250, 1000), (0, 650)])
def test_impact_without_full_context_is_not_judged(start, stop):
    samples = scenario("fall_backward").samples[start:stop]
    result = screen_fall_events(channel(samples))
    assert result.state is ScreeningState.ABSTAINED
    assert result.reasons == (FallEventAbstention.IMPACT_NEAR_EDGE,)
    assert result.impact_count == 1


def test_edge_impact_does_not_discard_another_candidate():
    samples = scenario("fall_backward").samples + scenario("jump").samples[:450]
    result = screen_fall_events(channel(samples))
    assert result.state is ScreeningState.CANDIDATES
    assert len(result.candidates) == 1 and result.impact_count == 2
    assert result.reasons == (FallEventAbstention.IMPACT_NEAR_EDGE,)


def test_overlapping_windows_find_a_fall_wherever_it_lies():
    window = scenario("fall_backward", onset_s=9.0, duration_s=20.0)
    onsets = set()
    for begin in range(0, 1001, 250):
        part = window.samples[begin : begin + 1000]
        result = screen_fall_events(channel(part, start=begin / 100))
        onsets.update(c.onset_seconds for c in result.candidates)
    assert onsets == {9.0}


# Abstention


def test_low_rate_abstains():
    result, _ = screen("fall_backward", rate_hz=25.0)
    assert result.state is ScreeningState.ABSTAINED
    assert result.reasons == (FallEventAbstention.LOW_SAMPLE_RATE,)
    lowered = FallEventPolicy(minimum_rate_hz=25)
    assert len(screen("fall_backward", lowered, rate_hz=25.0)[0].candidates) == 1


def test_long_gap_abstains_wherever_it_is():
    result, _ = screen("fall_with_gap")
    assert result.state is ScreeningState.ABSTAINED
    assert result.candidates == ()
    assert result.reasons == (
        FallEventAbstention.LONG_GAP,
        FallEventAbstention.TOO_MANY_MISSING,
    )
    early, _ = screen("fall_backward", gaps=((0.5, 0.6),))
    assert early.reasons == (FallEventAbstention.LONG_GAP,)


def test_gap_limit_is_inclusive():
    allowed, _ = screen("fall_backward", gaps=((6.0, 6.05),))
    assert len(allowed.candidates) == 1
    refused, _ = screen("fall_backward", gaps=((6.0, 6.06),))
    assert refused.reasons == (FallEventAbstention.LONG_GAP,)


def test_scattered_missing_samples_abstain_above_the_limit():
    samples = list(scenario("fall_backward").samples)
    samples[::10] = [None] * 100
    assert len(screen_fall_events(channel(samples)).candidates) == 1
    samples[1] = None
    result = screen_fall_events(channel(samples))
    assert result.reasons == (FallEventAbstention.TOO_MANY_MISSING,)


@pytest.mark.parametrize("stuck", [0.0, 0.25])
@pytest.mark.parametrize("axis", range(3))
def test_missing_axis_abstains(axis, stuck):
    samples = mapped(
        scenario("fall_backward").samples,
        lambda *s: tuple(stuck if i == axis else v for i, v in enumerate(s)),
    )
    result = screen_fall_events(channel(samples))
    assert result.state is ScreeningState.ABSTAINED
    assert FallEventAbstention.MISSING_AXIS in result.reasons


def test_all_missing_and_short_windows_abstain():
    empty = screen_fall_events(channel([None] * 1000))
    assert empty.state is ScreeningState.ABSTAINED
    samples = scenario("fall_backward").samples
    assert screen_fall_events(channel(samples[:499])).reasons == (
        FallEventAbstention.WINDOW_TOO_SHORT,
    )
    assert screen_fall_events(channel(samples[:500])).reasons != (
        FallEventAbstention.WINDOW_TOO_SHORT,
    )


def test_removed_gravity_and_wrong_unit_abstain():
    rng = random.Random(0)
    linear = [tuple(rng.gauss(0, 0.02) for _ in range(3)) for _ in range(1000)]
    linear[400] = (0.0, 4.0, 0.0)
    si = mapped(
        scenario("fall_backward").samples, lambda *s: tuple(9.80665 * v for v in s)
    )
    for samples in (linear, si):
        result = screen_fall_events(channel(samples))
        assert result.reasons == (FallEventAbstention.GRAVITY_UNRESOLVED,)


@pytest.mark.parametrize("value", [1001.0, 1e308])
def test_implausible_magnitude_abstains(value):
    samples = list(scenario("fall_backward").samples)
    samples[250] = (value, value, value)
    result = screen_fall_events(channel(samples))
    assert result.reasons == (FallEventAbstention.IMPLAUSIBLE_MAGNITUDE,)


# Optional local model


@pytest.mark.parametrize(
    ("name", "score", "path"),
    [
        ("fall_backward", 0.9, DetectionPath.BASELINE_AND_MODEL),
        ("fall_backward", 0.5, DetectionPath.BASELINE_AND_MODEL),
        ("fall_backward", 0.0, DetectionPath.BASELINE),
        ("jump", 1, DetectionPath.MODEL),
        ("jump", 0.49, None),
    ],
)
def test_model_can_add_but_never_remove_a_candidate(name, score, path):
    result, _ = screen(name, classifier=Model(score))
    assert [c.path for c in result.candidates] == ([path] if path else [])
    assert [c.model_score for c in result.candidates] == ([score] if path else [])


def test_model_sees_only_judgeable_impacts_without_their_position():
    window = scenario("fall_backward")
    model = Model(0.0)
    screen_fall_events(channel(window.samples, start=50.0), classifier=model)
    (seen,) = model.windows
    assert seen.start_offset_seconds == 0.0
    assert seen.samples == window.samples[200 : 200 + len(seen.samples)]
    assert (seen.unit, seen.sample_rate_hz) == ("g", 100.0)
    for name in ("standing", "fall_with_gap"):
        unused = Model(1.0)
        screen(name, classifier=unused)
        assert unused.windows == []


def test_model_failure_is_value_free():
    with pytest.raises(FallEventError) as caught:
        screen("fall_backward", classifier=Model(RuntimeError("SENTINEL 3.14159")))
    assert str(caught.value) == "classifier_failed"
    assert caught.value.__cause__ is None and caught.value.__context__ is None


@pytest.mark.parametrize("score", [None, True, "0.9", math.nan, math.inf, -0.1, 1.1])
def test_invalid_model_score_is_refused(score):
    with pytest.raises(FallEventError, match="^invalid_classifier_score$"):
        screen("fall_backward", classifier=Model(score))


def test_numpy_scores_are_accepted():
    np = pytest.importorskip("numpy")
    result, _ = screen("jump", classifier=Model(np.float32(0.75)))
    assert result.candidates[0].model_score == 0.75
    assert type(result.candidates[0].model_score) is float


# Arguments and policy


def test_invalid_arguments_have_stable_codes():
    good = channel(scenario("standing").samples)
    gyroscope = channel([(0, 0, 1)] * 10, unit="rad/s", kind="gyroscope")
    for code, args, kwargs in (
        ("invalid_channel", (good.samples,), {}),
        ("accelerometer_required", (gyroscope,), {}),
        ("invalid_policy", (good, {"impact_g": 2}), {}),
        ("invalid_classifier", (good,), {"classifier": lambda window: 1.0}),
    ):
        with pytest.raises(FallEventError, match=f"^{code}$"):
            screen_fall_events(*args, **kwargs)


@pytest.mark.parametrize(
    "field",
    [
        f.name
        for f in dataclasses.fields(FallEventPolicy)
        if f.name != "evidence_digest"
    ],
)
@pytest.mark.parametrize(
    "value", [True, None, "2", math.nan, math.inf, -1, 1e9, 10**400]
)
def test_policy_refuses_invalid_numbers(field, value):
    with pytest.raises(FallEventError, match="^invalid_policy$") as caught:
        FallEventPolicy(**{field: value})
    assert caught.value.__context__ is None


@pytest.mark.parametrize("digest", ["", "A" * 64, "a" * 63, "a" * 64 + "\n", 1])
def test_policy_refuses_invalid_evidence_digest(digest):
    with pytest.raises(FallEventError, match="^invalid_policy$"):
        FallEventPolicy(evidence_digest=digest)


def test_policy_digest_covers_every_setting():
    default = FallEventPolicy()
    changed = {
        "impact_g": 2,
        "inactivity_seconds": 3,
        "inactivity_rms_g": 0.2,
        "orientation_change_deg": 30,
        "minimum_rate_hz": 40,
        "maximum_gap_seconds": 0.1,
        "maximum_missing_fraction": 0.2,
        "model_threshold": 0.6,
        "evidence_digest": "a" * 64,
    }
    assert set(changed) == {f.name for f in dataclasses.fields(FallEventPolicy)}
    digests = {FallEventPolicy(**{k: v}).digest for k, v in changed.items()}
    assert len(digests | {default.digest}) == len(changed) + 1
    assert FallEventPolicy(inactivity_seconds=2).digest == default.digest


# No action, no content


def test_no_public_type_can_send_notify_or_schedule():
    forbidden = re.compile(
        r"alert|alarm|notif|send|sent|contact|call|dial|message|sms|email|phone|"
        r"schedul|dispatch|webhook|url|emit|publish|trigger|timer|hook|handler",
        re.IGNORECASE,
    )
    public = [getattr(fall_events, name) for name in fall_events.__all__]
    types = [item for item in public if inspect.isclass(item)]
    assert {FallEventCandidate, FallEventEvidence, FallEventScreening} <= set(types)
    for cls in types:
        if issubclass(cls, Exception):
            continue
        names = {n for n in vars(cls) if not n.startswith("_")}
        names |= set(getattr(cls, "__annotations__", {}))
        assert not [n for n in names if forbidden.search(n)], cls
    assert not [
        n
        for n in inspect.signature(screen_fall_events).parameters
        if forbidden.search(n)
    ]
    for cls in (FallEventCandidate, FallEventEvidence):
        methods = {
            n for n, v in vars(cls).items() if callable(v) and not n.startswith("_")
        }
        assert methods == set()


def test_confirmation_cannot_be_switched_off():
    (candidate,) = screen("fall_backward")[0].candidates
    with pytest.raises(dataclasses.FrozenInstanceError):
        candidate.requires_user_confirmation = False
    with pytest.raises((TypeError, ValueError)):
        dataclasses.replace(candidate, requires_user_confirmation=False)


def test_module_imports_nothing_that_can_reach_outside():
    tree = ast.parse(Path(fall_events.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            roots.add("." * node.level + (node.module or ""))
    assert roots == {
        ".motion",
        "__future__",
        "dataclasses",
        "enum",
        "hashlib",
        "json",
        "math",
        "numbers",
        "openmed.core.errors",
        "openmed.multimodal.notices",
        "re",
        "statistics",
        "typing",
    }


def test_repr_and_reports_hold_codes_and_counts_only():
    samples = list(scenario("fall_backward").samples)
    samples[400] = (0.0, 7.654321, 0.0)
    result = screen_fall_events(
        channel(samples, start=1234.5), classifier=Model(0.87654)
    )
    (candidate,) = result.candidates
    text = " ".join(
        (repr(result), repr(candidate), repr(candidate.evidence), result.to_json())
    )
    for secret in ("7.654", "1238", "1236", "0.8765"):
        assert secret not in text
    report = json.loads(result.to_json())
    assert report == result.to_report()
    assert report == {
        "schema_version": "openmed.multimodal.sensors.fall_events.v1",
        "notice": FALL_EVENT_NOTICE,
        "review_required": True,
        "state": "candidates",
        "reasons": [],
        "impact_count": 1,
        "candidate_count": 1,
        "path_counts": {"baseline": 0, "model": 0, "baseline_and_model": 1},
        "policy_digest": FallEventPolicy().digest,
    }


def test_documented_example_and_codes_are_current():
    text = DOCS.read_text(encoding="utf-8")
    (example,) = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    exec(compile(example, "example", "exec"), {})
    for reason in FallEventAbstention:
        assert f"`{reason.value}`" in text
    quoted = " ".join(re.sub(r"^> ?", "", text, flags=re.MULTILINE).split())
    assert FALL_EVENT_NOTICE in quoted


# Seeded sweep over generated windows


def test_random_falls_and_upright_events_are_classified_as_built():
    rng = random.Random(4706)
    judged = {"fall": 0, "fast_sit_down": 0, "jump": 0, "stumble_recover": 0}
    for seed in range(240):
        kind = rng.choice(list(judged))
        spec = MotionSpec(
            kind=kind,
            rate_hz=rng.choice([50.0, 64.0, 100.0, 128.0, 200.0]),
            duration_s=rng.uniform(9.0, 14.0),
            onset_s=rng.uniform(3.2, 5.0),
            peak_g=rng.uniform(2.0, 8.0),
            impact_width_s=rng.uniform(0.04, 0.12),
            trough_g=rng.uniform(0.3, 0.7),
            descent_s=rng.uniform(0.3, 0.9),
            direction=rng.choice(["backward", "forward", "left", "right"]),
            noise_g=rng.uniform(0.002, 0.03),
            seed=seed,
        )
        try:
            window = synthetic_motion_window(spec)
        except MotionFixtureError:
            continue
        judged[kind] += 1
        result = screen_fall_events(channel(window.samples, window.rate_hz))
        onsets = [c.onset_seconds for c in result.candidates]
        if kind == "fall":
            assert len(onsets) == 1, spec
            assert abs(onsets[0] - window.truth.onset_time_s) <= 0.1, spec
        else:
            assert onsets == [], spec
        assert result == screen_fall_events(channel(window.samples, window.rate_hz))
    assert min(judged.values()) >= 20, judged
