# Jet Engine Sensors: Remaining Useful Life Prediction

**By Unwrapping AI — an original, fully synthetic teaching project.**

> **Data honesty note:** every number in this project comes from a simulation
> written for this project (`src/simulate.py`). No real engine data is used,
> and this is not the NASA C-MAPSS dataset or any other third-party dataset.
> The folder name reflects the topic area, not the data source. Treat the
> results as a demonstration of method, not as evidence about real engines.

## The story

An airline does not want to replace an engine too early — a shop visit is
expensive, and throwing away healthy flying hours is throwing away money.
But replacing it too late is far worse: an in-flight failure is a safety
event, not a budget line. So maintenance teams ask a deceptively simple
question:

> **Given what this engine's sensors have been doing recently, how many more
> flight cycles can it safely fly?**

That number is the **remaining useful life (RUL)**, measured in cycles
(one cycle ≈ one take-off and landing). This project builds the full
pipeline for answering it: simulate a fleet of engines that wear out, turn
recent sensor history into features, train a model, and score it honestly
on engines it has never seen.

## Input → output

| | |
|---|---|
| **Input** | The last 30 cycles of 17 sensors (temperatures, pressures, fan and core speeds, engine pressure ratio, fuel-flow ratio, and three deliberately uninformative sensors), plus the engine's age in cycles |
| **Output 1** | Predicted remaining useful life in cycles (capped at 125 — see below) |
| **Output 2** | A health state derived from the prediction: **healthy** (> 75 cycles left), **watch** (31–75), **critical** (≤ 30) |

Example predictions from the held-out test engines (real output of the run):

| Engine | Age (cycles) | True RUL | Predicted RUL | True health | Predicted health |
|---:|---:|---:|---:|---|---|
| 3 | 30 | 191 | 125.0 (the cap) | healthy | healthy |
| 101 | 310 | 22 | 22.2 | critical | critical |
| 175 | 310 | 0 | 13.4 | critical | critical |

The last row is the dangerous direction of error — the engine is at failure
and the model still thinks it has 13 cycles. Much of the evaluation below
exists to measure exactly that risk.

## How the synthetic fleet works

`src/simulate.py` invents 180 engines and runs each one from new to failure:

- **Lifetimes vary.** Each engine's total life is drawn from a log-normal
  distribution. In the seeded run, lives range from 110 to 340 cycles with a
  mean of 209.22. Two engines of the same age can be in very different shape.
- **Degradation accelerates.** A hidden damage variable grows as
  *(age / life)^power* with a per-engine power between 1.6 and 2.8, so wear
  is barely visible early and moves fast near the end — the classic
  "hockey stick" shape.
- **Informative sensors drift with damage.** Exhaust and compressor
  temperatures and core speed climb; pressures, fan speed, and pressure
  ratio fall; fuel-flow ratio rises (a worn engine burns more fuel for the
  same thrust). Each engine's sensors respond with slightly different
  sensitivity, so no single threshold works fleet-wide.
- **Operating conditions confound everything.** Altitude, Mach, and throttle
  settings drift slowly per engine and move the same sensors, often by more
  than degradation does. A hot reading can mean "worn engine" or simply
  "operated hard today". Separating those two is the real problem.
- **Three sensors are useless on purpose** (accessory gearbox temperature,
  cabin bleed pressure, oil return temperature): they react to operating
  conditions and noise but carry zero degradation signal. Real sensor suites
  always contain such passengers; the model must learn to ignore them.
- **Noise everywhere.** Every reading has measurement noise.

## From sensor history to features

A single cycle's readings are ambiguous, so the model sees a **window of the
last 30 cycles**, summarised per sensor with six numbers (`src/features.py`):

1. last value, 2. mean of the last 10 cycles, 3. mean of the whole window,
4. slope (change per 10 cycles), 5. standard deviation, 6. shift between
the first 10 and last 10 cycles.

Trends and shifts are the workhorses: operating conditions move sensor
*levels* around, but degradation produces a persistent *drift*. Adding age
and age² gives 17 × 6 + 2 = **104 features** per window. Predictions are
made every 5 cycles, giving 4,887 training windows and 1,671 test windows.

### Why cap the RUL target at 125 cycles?

Early in life, sensors barely move, yet one healthy engine may have 250
cycles left and another 180. Asking a model to tell those apart from flat
sensors teaches it to fit noise. The standard remedy is a **piecewise
(capped) target**: anything above 125 is labelled "at least 125 cycles
left", and the model only has to count down once degradation is visible.

The cost is real and we report it rather than hide it: against *uncapped*
truth, the model's RMSE is 40.05 cycles with a bias of −16.30, dominated by
young engines where the cap deliberately refuses to say "200 cycles left".
For maintenance planning that trade is usually right — nobody schedules a
shop visit 200 cycles out — but you should choose the cap knowingly.

## The leakage warning (the most important design choice)

**The train/test split is by engine, never by cycle.** Windows from the same
engine are highly correlated; if some of an engine's windows were in
training and others in testing, the model could memorise that engine and
the test score would be flatteringly fake. Here, 135 engines are used for
training and 45 completely separate engines for testing, and a test in the
test suite asserts the two sets share no engine. Feature standardisation
also uses training statistics only, and the ridge penalty is chosen on
validation engines carved out of the training set — the test engines are
touched exactly once, for final scoring.

Whenever you see a suspiciously good RUL result anywhere, the first question
to ask is: *"Was the split by engine, or by row?"*

## Models compared

- **Mean baseline** — always predict the average capped RUL. The
  no-information floor.
- **Age-only baseline** — a linear trend of RUL on engine age, no sensors.
  This is the "calendar" model a maintenance team already has; the sensor
  model must beat it to prove sensors add anything.
- **Ridge regression on window features** — ordinary least squares with a
  penalty on large weights, implemented directly with NumPy
  (`src/model.py`). The penalty matters because the 104 features are heavily
  correlated (the same sensor summarised six ways, sensors moving together);
  unpenalised regression would assign huge cancelling weights that fall
  apart on a new engine. The penalty strength (alpha) was selected from
  {0.1, 1, 10, 100, 1000} on validation engines; **alpha = 10** won
  (validation RMSE 13.12 cycles), and the model was refit on all 135
  training engines.

## Measured results (seeded run, held-out test engines)

All figures below are copied from `outputs/metrics.json`, produced by
actually running the code with seed 42. Errors are in cycles, scored
against the capped target unless stated otherwise. *Late* means the
prediction was higher than the truth — the dangerous direction.
*Asymmetric penalty* is a score defined in `src/evaluate.py` that punishes
late errors exponentially harder than early ones of the same size.

| Model | RMSE | MAE | Bias | Late rate | Asymmetric penalty |
|---|---:|---:|---:|---:|---:|
| Mean baseline | 41.81 | 37.25 | −0.83 | 44.2% | 210.35 |
| Age-only baseline | 30.17 | 24.72 | −0.84 | 42.1% | 44.45 |
| **Ridge (sensors)** | **12.19** | **9.06** | **+0.07** | **41.0%** | **2.17** |

The sensor model cuts RMSE by about **60% versus the age-only baseline**
(30.17 → 12.19 cycles) and about 71% versus predicting the mean. In plain
terms: on an engine it has never seen, its RUL estimate is typically off by
about 9 cycles (MAE), where counting age alone is off by about 25.

### Error by horizon: where is the model good, and where is it not?

Bands are defined by the true RUL; errors are scored against the capped
target (scoring the healthy band against uncapped truth would mostly
measure the cap itself).

| True state | Windows | RMSE | MAE | Bias | Late rate |
|---|---:|---:|---:|---:|---:|
| Critical (≤ 30 left) | 276 | 8.94 | 6.97 | +2.12 | 52.5% |
| Watch (31–75 left) | 405 | 14.21 | 11.57 | +8.75 | 79.5% |
| Healthy (> 75 left) | 990 | 12.09 | 8.62 | −4.05 | 22.1% |

Read this table critically — it contains the project's most honest finding.
In the **watch band the model is systematically optimistic** (bias +8.75
cycles, late 79.5% of the time): degradation there is real but still faint,
and the model under-reacts to it. Near failure (critical band) it is much
sharper (MAE 6.97), which is where accuracy matters most, but it is still
late about half the time. A single overall RMSE of 12.19 hides all of this;
that is why per-horizon reporting is not optional in this kind of problem.

### Health-state classification

Thresholding the predicted RUL gives **89.5% accuracy** on the three health
states. Rows are the true state, columns the predicted state:

| True ↓ / Predicted → | Healthy | Watch | Critical | Recall |
|---|---:|---:|---:|---:|
| Healthy | 967 | 23 | 0 | 97.7% |
| Watch | 94 | 300 | 11 | 74.1% |
| Critical | 0 | 47 | 229 | 83.0% |

The cell that matters most is **critical predicted as healthy: 0**. The
model never looks at a dying engine and calls it fine. Its typical mistake
is softer — calling a watch engine healthy (94 cases, the optimism above)
or a critical engine merely "watch" (47 cases) — errors that delay, rather
than cancel, a maintenance decision.

### Late is worse than early: the safety-margin knob

RMSE treats +10 and −10 cycles as equal. Maintenance does not. The
asymmetric penalty encodes that, and it suggests a practical policy knob:
deliberately report fewer cycles than the model predicts.

| Safety margin subtracted | RMSE | MAE | Late rate | Asymmetric penalty | Critical-band late rate |
|---:|---:|---:|---:|---:|---:|
| 0 cycles | 12.19 | 9.06 | 41.0% | 2.17 | 52.5% |
| 5 cycles | 13.04 | 10.34 | 29.7% | 2.11 | 34.1% |
| 10 cycles | 15.44 | 12.61 | 19.8% | 2.70 | 18.1% |

Subtracting 5 cycles costs a little average accuracy (RMSE 12.19 → 13.04)
but cuts dangerous late predictions in the critical band from 52.5% to
34.1%, and actually improves the asymmetric penalty. Which margin to use is
a business and safety decision, not a modelling one — the model's job is to
make the trade-off visible and quantified.

## How to run

Requirements: Python 3.12 and NumPy (see `requirements.txt`). No other
dependencies; no network needed.

```bash
cd 03-jet-engine-sensors
python3 -m src.evaluate          # simulate, train, score, write outputs/metrics.json
python3 -m unittest discover -s tests -v   # 15 tests
```

The run is fully seeded (seed 42), so you will reproduce the exact numbers
in this README and in `outputs/metrics.json`.

## Project structure

```
03-jet-engine-sensors/
├── README.md
├── requirements.txt          # numpy only
├── src/
│   ├── simulate.py           # synthetic fleet: degradation, operating
│   │                         #   conditions, noise, useless sensors;
│   │                         #   split-by-engine helper
│   ├── features.py           # 30-cycle windows, six summaries per sensor,
│   │                         #   RUL capping, health states
│   ├── model.py              # mean + age-only baselines, ridge regression
│   └── evaluate.py           # end-to-end run; writes outputs/metrics.json
├── tests/
│   └── test_project.py       # 15 unit/end-to-end tests
└── outputs/
    └── metrics.json          # measured results from the seeded run
```

## Honest limits

- **The data is invented.** The simulation's degradation shape, sensor
  drifts, noise levels, and lifetime distribution were chosen by hand to be
  plausible and instructive, not fitted to any real engine. Real fleets have
  multiple interacting failure modes, sensor dropouts and faults, maintenance
  interventions mid-life, and operating regimes that shift over years. None
  of that is here.
- **One failure mode, run to failure.** Every simulated engine degrades
  along a single smooth path and is observed until it fails. Real training
  data is censored — most engines are removed or serviced before failure —
  which makes the real problem harder than this one.
- **The model is deliberately simple.** Ridge regression on hand-built
  window summaries is a strong, interpretable baseline, not the state of the
  art. Sequence models (gradient boosting on richer features, recurrent or
  attention models on raw windows) would likely do better, especially in the
  watch band where this model is optimistic — at the cost of more data,
  more tuning, and less transparency.
- **Point predictions only.** The model outputs one number, with no
  uncertainty interval. A maintenance planner really wants "RUL is 40 ± 15
  cycles with 90% confidence"; quantile regression or conformal prediction
  would be the natural next step.
- **Thresholds and the cap are policy choices.** Healthy/watch/critical at
  75/30 cycles and the 125-cycle cap were chosen for this project. Different
  operators, with different shop capacity and risk tolerance, would choose
  differently — and the headline metrics would move with those choices.
- **No cost model.** The asymmetric penalty and safety margin gesture at
  real costs but do not model them. A production system would optimise
  expected cost directly: shop-visit cost, downtime, spare-engine logistics,
  and the (dominant) cost of an unplanned failure.

## Ideas to extend it

1. Add a second failure mode (e.g. fan-blade erosion vs. compressor fouling)
   with different sensor signatures, and see whether one model still works.
2. Replace ridge with gradient-boosted trees implemented from scratch, or a
   small 1-D convolutional network, and compare per-horizon errors.
3. Predict quantiles (10th/50th/90th percentile RUL) and check calibration
   on held-out engines.
4. Introduce censored engines (removed before failure) and sensor dropouts,
   and measure how much performance degrades.
5. Tune the RUL cap and safety margin jointly against an explicit cost model.

---

*Original work by Unwrapping AI. Synthetic data only; no third-party code or
content. Pure-English deliverable.*
