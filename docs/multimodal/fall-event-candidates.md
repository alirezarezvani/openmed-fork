# Fall-like event candidates

`openmed.multimodal.sensors.fall_events` looks for fall-like impacts in one
[accelerometer window](motion-samples.md) and returns candidates for the wearer
to confirm. It runs locally, reads no files, makes no network calls and bundles
no model. The algorithm version is `openmed.multimodal.sensors.fall_events.v1`.

Every report carries this boundary:

> Fall-like event candidates that the wearer must confirm; not a finding that a
> fall happened, and an empty result does not rule one out. Not an alarm or
> emergency service: nothing is sent to anyone.

There is no callback, contact or alert field. Asking the wearer and showing how
to get help belong to the host application.

## Baseline rule

An impact is a candidate on the baseline path when all three hold:

1. **Impact.** The magnitude reaches `impact_g`. Impacts less than one second
   apart are one event, judged from the last of them. The onset is the largest
   sample in the second up to that last one.
2. **Inactivity.** From one second after the last impact, the samples stay within
   `inactivity_rms_g` (root mean square) of their mean for `inactivity_seconds`.
3. **Orientation change.** The mean acceleration while resting has turned by at
   least `orientation_change_deg` from the mean over the interval from two seconds
   to one second before the onset. An angle that cannot be resolved never rejects
   an impact.

The third step is an addition to the plain impact-plus-inactivity rule. Without
it, a fast sit-down or a jump followed by standing still is a candidate too, and
raising `impact_g` does not help: the synthetic jump lands harder than the soft
fall. The cost is that a fall ending seated is missed. Set
`orientation_change_deg` to 0 to find those too, with more extra candidates. The
step compares two directions, so any axis convention works, but the sensor must
be fixed to the trunk and gravity must be present in the samples.

| `FallEventPolicy` setting | Default | Accepted |
|---|---|---|
| `impact_g` | 1.8 g | 1.2 to 16 g |
| `inactivity_seconds` | 2 s | 1 to 60 s |
| `inactivity_rms_g` | 0.1 g | above 0, up to 1 g |
| `orientation_change_deg` | 45 degrees | 0 (off) to 180 |
| `minimum_rate_hz` | 50 Hz | 10 to 1000 Hz |
| `maximum_gap_seconds` | 0.05 s | 0 to 0.5 s |
| `maximum_missing_fraction` | 0.1 | 0 to 0.5 |
| `model_threshold` | 0.5 | 0 to 1 |

The defaults are engineering starting points. They were checked on synthetic
windows only, and carry no sensitivity or false-alarm claim. The caller must
qualify them for the sensor, its position and the wearer, and can bind that
evaluation through `evidence_digest`. `FallEventPolicy.digest` covers every
setting and the algorithm version.

## Known limits

- **Missed:** a fall that ends sitting or slumped with little change in trunk
  angle, a fall after which the wearer keeps moving, a slide without an impact,
  and a fall that starts from lying down.
- **Extra candidates:** a dropped device. It falls, lands hard and lies still in
  a new direction, so the rule cannot tell it from a fall.
  `evidence.free_fall_seconds` is usually long for a drop, but a fall from a
  height has free fall too, so it is reported and never used to discard a
  candidate. Dropping quickly onto a bed can also qualify.
- **Sampling:** a short impact between two samples reads lower than it was, more
  so at low rates. A sensor that saturates below `impact_g` finds nothing.

## Abstention

`ScreeningState` is `candidates`, `no_candidate` or `abstained`. An unusable window
abstains as a whole, with every reason that applies:

| Code | Meaning |
|---|---|
| `low_sample_rate` | The rate is below `minimum_rate_hz`. |
| `window_too_short` | Shorter than two seconds before plus one second and `inactivity_seconds` after an impact. |
| `long_gap` | A run of missing samples exceeds `maximum_gap_seconds`, and could hide an impact. |
| `too_many_missing` | The missing share exceeds `maximum_missing_fraction`. |
| `missing_axis` | One axis never changes, so it was not recorded. |
| `gravity_unresolved` | The median magnitude is not between 0.5 and 1.5 g: gravity was removed or the unit is wrong. |
| `implausible_magnitude` | A magnitude exceeds 1000 g. |

`impact_near_edge` is different: one impact lacks the context to be judged. Other
candidates are kept, and the state is `abstained` only if there are none. For
continuous use, pass overlapping windows, so that each impact has full context in
at least one of them.

## Optional local model

A caller may pass any object with `score_window(window) -> float`, matching
`LocalFallClassifier`. It scores every impact that has enough context, including
those the baseline rejected. A score of at least `model_threshold` makes the impact
a candidate. A low score never removes a baseline candidate. `path` records
`baseline`, `model` or `baseline_and_model`. The score is not a probability of a
fall. The caller is responsible for the model's licence and evaluation, and for
keeping inference on the device.

A classifier that raises, or returns something other than a number from 0 to 1,
fails with `classifier_failed` or `invalid_classifier_score`. Screen again without
it to get the baseline result.

## Synthetic example

```python
import math

from openmed.multimodal.sensors.fall_events import screen_fall_events
from openmed.multimodal.sensors.motion import MotionChannel

samples = []
for i in range(400):  # 8 s at 50 Hz: upright, impact at 3 s, then lying
    ripple = 0.01 * math.sin(i)
    upright = i < 150
    samples.append((ripple, 1.0 + ripple if upright else ripple, 1.0 - upright))
samples[150] = (0.1, 0.5, 3.0)

screening = screen_fall_events(
    MotionChannel(
        kind="accelerometer", unit="g", sample_rate_hz=50, samples=tuple(samples)
    )
)
assert screening.state.value == "candidates"
candidate = screening.candidates[0]
assert candidate.onset_seconds == 3.0
assert candidate.requires_user_confirmation is True
```

## Privacy

Onsets, evidence and scores are sensitive. They stay out of `repr`.
`to_report()` and `to_json()` carry only the version, notice, state, reason codes,
counts and policy digest, never an offset or a measurement. Errors are
`FallEventError` with a stable code only. Do not log `dataclasses.asdict()` of a
result.

All tests use synthetic windows. No dataset, model or dependency is bundled.
