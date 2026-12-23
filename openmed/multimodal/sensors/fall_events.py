"""Fall-like impact candidates from accelerometer windows, for user confirmation.

The baseline is a transparent rule: an impact, then inactivity, with the resting
direction of gravity changed between before and after. A caller may add a local
model as a second opinion. Every candidate is a question to put to the wearer,
not a finding: nothing here sends, notifies or schedules anything, and "no
candidate" never means that no fall happened. The module reads no files and makes
no network calls. Offsets, evidence and scores are sensitive and stay out of
``repr``, reports and errors.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from numbers import Real
from statistics import median
from typing import ClassVar, Final, NoReturn, Protocol

from openmed.core.errors import LegacyRootedError
from openmed.multimodal.notices import NOTICE_CATALOG, MultimodalNotice, NoticeKind

from .motion import MotionChannel, MotionChannelKind

__all__ = [
    "FALL_EVENT_NOTICE",
    "FALL_EVENT_VERSION",
    "DetectionPath",
    "FallEventAbstention",
    "FallEventCandidate",
    "FallEventError",
    "FallEventEvidence",
    "FallEventPolicy",
    "FallEventScreening",
    "LocalFallClassifier",
    "ScreeningState",
    "screen_fall_events",
]

FALL_EVENT_VERSION: Final = "openmed.multimodal.sensors.fall_events.v1"
FALL_EVENT_NOTICE: Final = (
    "Fall-like event candidates that the wearer must confirm; not a finding that "
    "a fall happened, and an empty result does not rule one out. Not an alarm or "
    "emergency service: nothing is sent to anyone."
)

_STANDARD_GRAVITY: Final = 9.80665  # m/s^2 in one g, exact by definition
_SETTLE_SECONDS: Final = 1.0  # impact, bounce and coming to rest
_REFERENCE_SECONDS: Final = 1.0  # averaged for the direction before the event
_BEFORE_SECONDS: Final = _SETTLE_SECONDS + _REFERENCE_SECONDS
_FREE_FALL_G: Final = 0.2
_GRAVITY_G: Final = (0.5, 1.5)  # plausible median magnitude with gravity present
_MAXIMUM_G: Final = 1000.0  # beyond any body-worn sensor
_EPSILON: Final = 1e-9


class FallEventError(ValueError, LegacyRootedError):
    """Stable, value-free rejection code; never echoes a setting or sample."""


def _reject(code: str) -> NoReturn:
    raise FallEventError(code)


def _number_in(value: object, low: float, high: float) -> bool:
    # Python compares int and float exactly, so huge ints and NaN fail safely.
    return type(value) in (int, float) and low <= value <= high  # type: ignore[operator]


@dataclass(frozen=True, slots=True, kw_only=True)
class FallEventPolicy:
    """Detector thresholds that the caller must qualify for a sensor and wearer.

    The defaults are engineering starting points placed around published
    threshold detectors. They are checked on synthetic windows only and carry no
    sensitivity or false-alarm claim.

    Args:
        impact_g: Magnitude that counts as an impact, 1.2 to 16 g.
        inactivity_seconds: Rest to observe, starting one second after the
            impact, 1 to 60 s.
        inactivity_rms_g: Largest root-mean-square distance of the resting
            samples from their mean, above 0 and up to 1 g.
        orientation_change_deg: Smallest angle between the mean acceleration
            before and after the impact, 0 to 180 degrees. Zero disables the
            check and leaves the plain impact-plus-inactivity rule. An angle
            that cannot be resolved never rejects an impact.
        minimum_rate_hz: Lowest accepted sample rate, 10 to 1000 Hz. Low rates
            under-read short impacts.
        maximum_gap_seconds: Longest accepted run of missing samples, 0 to 0.5 s.
        maximum_missing_fraction: Largest accepted share of missing samples, 0 to
            0.5.
        model_threshold: Model score from which an impact is a candidate even
            if the baseline rejects it, 0 to 1. Unused without a classifier.
        evidence_digest: SHA-256 of the caller's evaluation of these settings, or
            ``None`` while they are unqualified.
    """

    impact_g: float = 1.8
    inactivity_seconds: float = 2.0
    inactivity_rms_g: float = 0.1
    orientation_change_deg: float = 45.0
    minimum_rate_hz: float = 50.0
    maximum_gap_seconds: float = 0.05
    maximum_missing_fraction: float = 0.1
    model_threshold: float = 0.5
    evidence_digest: str | None = None

    def __post_init__(self) -> None:
        for name, low, high in (
            ("impact_g", 1.2, 16.0),
            ("inactivity_seconds", 1.0, 60.0),
            ("inactivity_rms_g", 1e-6, 1.0),
            ("orientation_change_deg", 0.0, 180.0),
            ("minimum_rate_hz", 10.0, 1000.0),
            ("maximum_gap_seconds", 0.0, 0.5),
            ("maximum_missing_fraction", 0.0, 0.5),
            ("model_threshold", 0.0, 1.0),
        ):
            value = getattr(self, name)
            if not _number_in(value, low, high):
                _reject("invalid_policy")
            # Equal settings must share a digest, whether given as 2 or 2.0.
            object.__setattr__(self, name, float(value))
        if self.evidence_digest is not None and (
            type(self.evidence_digest) is not str
            or re.fullmatch(r"[0-9a-f]{64}", self.evidence_digest) is None
        ):
            _reject("invalid_policy")

    @property
    def digest(self) -> str:
        """Bind every setting and the algorithm version."""
        payload = {"algorithm": FALL_EVENT_VERSION, "policy": asdict(self)}
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


class LocalFallClassifier(Protocol):
    """Caller-supplied model that runs on this device and scores one window.

    OpenMed bundles no such model. The caller is responsible for its licence,
    its evaluation and for keeping inference local.
    """

    def score_window(self, window: MotionChannel) -> float:
        """Return a score from 0 to 1, higher for more fall-like windows.

        ``window`` keeps the source unit and rate, and may contain short gaps. It
        starts two seconds before the impact and ends with the observed rest; its
        start offset is zero, so the position in the recording is not disclosed.
        """
        ...


class DetectionPath(str, Enum):
    """Which path or paths produced a candidate."""

    BASELINE = "baseline"
    MODEL = "model"
    BASELINE_AND_MODEL = "baseline_and_model"


class ScreeningState(str, Enum):
    """Outcome for one window; none of them rules a fall in or out."""

    CANDIDATES = "candidates"
    NO_CANDIDATE = "no_candidate"
    ABSTAINED = "abstained"


class FallEventAbstention(str, Enum):
    """Controlled reasons why all or part of a window was not judged."""

    LOW_SAMPLE_RATE = "low_sample_rate"
    WINDOW_TOO_SHORT = "window_too_short"
    LONG_GAP = "long_gap"
    TOO_MANY_MISSING = "too_many_missing"
    MISSING_AXIS = "missing_axis"
    GRAVITY_UNRESOLVED = "gravity_unresolved"
    IMPLAUSIBLE_MAGNITUDE = "implausible_magnitude"
    IMPACT_NEAR_EDGE = "impact_near_edge"


@dataclass(frozen=True, slots=True)
class FallEventEvidence:
    """Protected measurements of one impact, for review and threshold tuning.

    ``free_fall_seconds`` is the longest run below 0.2 g in the second before the
    onset. A dropped device shows a long one, but so can a fall from a height, so
    it is reported and never used to discard a candidate.
    """

    review_notice: ClassVar[MultimodalNotice] = NOTICE_CATALOG[NoticeKind.MEASUREMENT]

    window_start_seconds: float = field(repr=False)
    window_end_seconds: float = field(repr=False)
    impact_g: float = field(repr=False)
    inactivity_rms_g: float = field(repr=False)
    orientation_change_deg: float | None = field(repr=False)
    free_fall_seconds: float = field(repr=False)


@dataclass(frozen=True, slots=True)
class FallEventCandidate:
    """One fall-like event that the wearer must confirm or dismiss.

    ``onset_seconds`` is relative to the caller's recording, on the same clock as
    ``MotionChannel.start_offset_seconds``. ``model_score`` is ``None`` when no
    classifier ran, and is not a probability of a fall.
    """

    review_notice: ClassVar[MultimodalNotice] = NOTICE_CATALOG[NoticeKind.MEASUREMENT]

    onset_seconds: float = field(repr=False)
    path: DetectionPath
    evidence: FallEventEvidence = field(repr=False)
    model_score: float | None = field(repr=False)
    requires_user_confirmation: bool = field(default=True, init=False)


@dataclass(frozen=True, slots=True)
class FallEventScreening:
    """Candidates and controlled reasons for one accelerometer window.

    ``impact_count`` counts every impact found, including those the rule rejected
    and those too close to an edge to judge.
    """

    review_notice: ClassVar[MultimodalNotice] = NOTICE_CATALOG[NoticeKind.MEASUREMENT]

    state: ScreeningState
    reasons: tuple[FallEventAbstention, ...]
    candidates: tuple[FallEventCandidate, ...] = field(repr=False)
    impact_count: int
    policy_digest: str

    def to_report(self) -> dict[str, object]:
        """Return codes, counts and the policy digest only."""
        paths = [candidate.path for candidate in self.candidates]
        return {
            "schema_version": FALL_EVENT_VERSION,
            "notice": FALL_EVENT_NOTICE,
            "review_required": True,
            "state": self.state.value,
            "reasons": [reason.value for reason in self.reasons],
            "impact_count": self.impact_count,
            "candidate_count": len(paths),
            "path_counts": {path.value: paths.count(path) for path in DetectionPath},
            "policy_digest": self.policy_digest,
        }

    def to_json(self) -> str:
        """Serialize the content-free report deterministically."""
        return json.dumps(self.to_report(), sort_keys=True, separators=(",", ":"))


def screen_fall_events(
    channel: MotionChannel,
    policy: FallEventPolicy | None = None,
    *,
    classifier: LocalFallClassifier | None = None,
) -> FallEventScreening:
    """Look for fall-like impacts in one accelerometer window.

    An impact is a candidate on the baseline path when the magnitude reaches
    ``impact_g``, the wearer then rests for ``inactivity_seconds``, and the resting
    acceleration has turned by at least ``orientation_change_deg``. Impacts less
    than one second apart are one event, judged from the last of them.

    Samples must include gravity and come from a sensor fixed to the trunk. Any
    axis convention works, because only the change in direction is used. For
    continuous use, pass overlapping windows: an impact needs two seconds before
    it, and one second plus ``inactivity_seconds`` after it, to be judged.

    Args:
        channel: Accelerometer window in ``g`` or ``m/s^2``.
        policy: Thresholds, or ``None`` for the unqualified defaults.
        classifier: Optional local model. It scores every impact that can be
            judged and can add a candidate, but can never remove one.

    Returns:
        Candidates to confirm, or controlled reasons for abstaining. A window
        with unusable samples abstains as a whole. An impact too close to an edge
        adds ``impact_near_edge`` and leaves other candidates in place.

    Raises:
        FallEventError: For invalid arguments, or a classifier that fails or
            returns something other than a score from 0 to 1.
    """
    if type(channel) is not MotionChannel:
        _reject("invalid_channel")
    if channel.kind is not MotionChannelKind.ACCELEROMETER:
        _reject("accelerometer_required")
    if policy is None:
        policy = FallEventPolicy()
    if type(policy) is not FallEventPolicy:
        _reject("invalid_policy")
    if classifier is not None and not callable(
        getattr(classifier, "score_window", None)
    ):
        _reject("invalid_classifier")

    scale = 1.0 if channel.unit == "g" else _STANDARD_GRAVITY
    magnitudes = [
        None if sample is None else math.hypot(*sample) / scale
        for sample in channel.samples
    ]
    unusable = _unusable(channel, magnitudes, policy)
    if unusable:
        return FallEventScreening(
            ScreeningState.ABSTAINED, unusable, (), 0, policy.digest
        )

    before = _samples_in(_BEFORE_SECONDS, channel)
    after = _samples_in(_SETTLE_SECONDS + policy.inactivity_seconds, channel)
    impacts = _impacts(magnitudes, policy.impact_g, channel)
    candidates = []
    near_edge = False
    for onset, last in impacts:
        start, stop = onset - before, last + after
        if start < 0 or stop > len(magnitudes):
            near_edge = True
            continue
        evidence, baseline = _judge(channel, magnitudes, scale, onset, last, policy)
        score = None
        if classifier is not None:
            score = _model_score(classifier, channel, start, stop)
        model = score is not None and score >= policy.model_threshold
        if baseline or model:
            path = (
                DetectionPath.BASELINE_AND_MODEL
                if baseline and model
                else DetectionPath.BASELINE
                if baseline
                else DetectionPath.MODEL
            )
            candidates.append(
                FallEventCandidate(_offset(channel, onset), path, evidence, score)
            )
    state = (
        ScreeningState.CANDIDATES
        if candidates
        else ScreeningState.ABSTAINED
        if near_edge
        else ScreeningState.NO_CANDIDATE
    )
    return FallEventScreening(
        state,
        (FallEventAbstention.IMPACT_NEAR_EDGE,) if near_edge else (),
        tuple(candidates),
        len(impacts),
        policy.digest,
    )


def _samples_in(seconds: float, channel: MotionChannel) -> int:
    return math.ceil(seconds * channel.sample_rate_hz - _EPSILON)


def _offset(channel: MotionChannel, index: int) -> float:
    return channel.start_offset_seconds + index / channel.sample_rate_hz


def _unusable(
    channel: MotionChannel,
    magnitudes: list[float | None],
    policy: FallEventPolicy,
) -> tuple[FallEventAbstention, ...]:
    """Return every reason why the window as a whole cannot be judged."""
    reasons = []
    count = len(channel.samples)
    if channel.sample_rate_hz < policy.minimum_rate_hz:
        reasons.append(FallEventAbstention.LOW_SAMPLE_RATE)
    needed = _samples_in(_BEFORE_SECONDS, channel) + _samples_in(
        _SETTLE_SECONDS + policy.inactivity_seconds, channel
    )
    if count < needed:
        reasons.append(FallEventAbstention.WINDOW_TOO_SHORT)
    longest = run = 0
    for sample in channel.samples:
        run = run + 1 if sample is None else 0
        longest = max(longest, run)
    if longest > policy.maximum_gap_seconds * channel.sample_rate_hz + _EPSILON:
        reasons.append(FallEventAbstention.LONG_GAP)
    present = [sample for sample in channel.samples if sample is not None]
    if count - len(present) > policy.maximum_missing_fraction * count + _EPSILON:
        reasons.append(FallEventAbstention.TOO_MANY_MISSING)
    if present:
        # A live sensor has noise; an axis that never changes was not recorded.
        if any(min(axis) == max(axis) for axis in zip(*present, strict=True)):
            reasons.append(FallEventAbstention.MISSING_AXIS)
        observed = [value for value in magnitudes if value is not None]
        low, high = _GRAVITY_G
        if not low <= median(observed) <= high:
            # Gravity was removed from the samples, or the unit is wrong.
            reasons.append(FallEventAbstention.GRAVITY_UNRESOLVED)
        if max(observed) > _MAXIMUM_G:
            reasons.append(FallEventAbstention.IMPLAUSIBLE_MAGNITUDE)
    return tuple(reasons)


def _impacts(
    magnitudes: list[float | None], threshold: float, channel: MotionChannel
) -> list[tuple[int, int]]:
    """Return ``(onset, last)`` sample indexes for each separate impact.

    ``last`` is the final sample at or above the threshold, and ``onset`` the
    largest one in the second up to it. Anchoring on the last sample keeps a
    fall at the end of vigorous movement from being hidden by an earlier peak.
    """
    settle = _samples_in(_SETTLE_SECONDS, channel)
    groups: list[list[tuple[int, float]]] = []
    for index, value in enumerate(magnitudes):
        if value is None or value < threshold:
            continue
        if groups and index - groups[-1][-1][0] < settle:
            groups[-1].append((index, value))
        else:
            groups.append([(index, value)])
    impacts = []
    for group in groups:
        last = group[-1][0]
        recent = [item for item in group if last - item[0] < settle]
        impacts.append((max(recent, key=lambda item: item[1])[0], last))
    return impacts


def _judge(
    channel: MotionChannel,
    magnitudes: list[float | None],
    scale: float,
    onset: int,
    last: int,
    policy: FallEventPolicy,
) -> tuple[FallEventEvidence, bool]:
    """Measure one impact and apply the baseline rule to it."""
    settle = _samples_in(_SETTLE_SECONDS, channel)
    start = onset - _samples_in(_BEFORE_SECONDS, channel)
    stop = last + _samples_in(_SETTLE_SECONDS + policy.inactivity_seconds, channel)
    before = _mean(channel, start, onset - settle)
    resting = _mean(channel, last + settle, stop)
    present = [s for s in channel.samples[last + settle : stop] if s is not None]
    spread = math.sqrt(sum(math.dist(s, resting) ** 2 for s in present) / len(present))
    inactivity = spread / scale
    angle = _angle(before, resting, _GRAVITY_G[0] * scale)
    longest = run = 0
    for value in magnitudes[onset - settle : onset]:
        run = run + 1 if value is not None and value < _FREE_FALL_G else 0
        longest = max(longest, run)
    evidence = FallEventEvidence(
        window_start_seconds=_offset(channel, start),
        window_end_seconds=_offset(channel, stop - 1),
        impact_g=magnitudes[onset] or 0.0,
        inactivity_rms_g=inactivity,
        orientation_change_deg=angle,
        free_fall_seconds=longest / channel.sample_rate_hz,
    )
    rested = inactivity <= policy.inactivity_rms_g
    turned = angle is None or angle >= policy.orientation_change_deg
    return evidence, rested and turned


def _mean(channel: MotionChannel, start: int, stop: int) -> tuple[float, float, float]:
    # Policy bounds on rate and gaps guarantee at least one present sample.
    present = [s for s in channel.samples[start:stop] if s is not None]
    x, y, z = (math.fsum(axis) / len(present) for axis in zip(*present, strict=True))
    return x, y, z


def _angle(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
    minimum: float,
) -> float | None:
    """Return the angle in degrees, or ``None`` if either vector is too small."""
    lengths = math.hypot(*first), math.hypot(*second)
    if min(lengths) < minimum:
        return None
    dot = sum(a * b for a, b in zip(first, second, strict=True))
    cosine = dot / (lengths[0] * lengths[1])
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _model_score(
    classifier: LocalFallClassifier, channel: MotionChannel, start: int, stop: int
) -> float:
    window = MotionChannel(
        kind=channel.kind,
        unit=channel.unit,
        sample_rate_hz=channel.sample_rate_hz,
        samples=channel.samples[start:stop],
    )
    failed = False
    score: object = None
    try:
        score = classifier.score_window(window)
    except Exception:
        # Raised below, outside the handler, so that no model error text or
        # sample survives as ``__context__``.
        failed = True
    if failed:
        _reject("classifier_failed")
    if isinstance(score, bool) or not isinstance(score, Real):
        _reject("invalid_classifier_score")
    value = float(score)  # also accepts NumPy scalars
    if not 0.0 <= value <= 1.0:
        _reject("invalid_classifier_score")
    return value
