# Methodology notes — C2 / C3 / C5 optimization

## Objective
Maximize **C2** (main-product yield, = Y1 × Y2), while reducing the byproducts
**C5** and **C3**. Ten controllable inputs: `T, P1, P2, RM1, RM2, X, M2, M3,
Y_RM12_a, Y_RM12_b`. Data: 38 usable experimental runs.

## Method
- Cleaned the raw sheet (parsed %, dropped the constant `M1`, separated the two
  identically-named `Y_RM12` columns).
- Modelled each target from the 10 inputs and validated with **Leave-One-Out
  cross-validation** (the appropriate choice for ~38 rows).
- C2 is modelled with a Random Forest (LOOCV R² ≈ 0.6 — usable). C3 and C5 are
  only weakly predictable (R² ≈ 0.2), so they are used for **direction**, not
  precise prediction.
- Recommended operating point = the best *real measured* run that maximizes C2
  while holding C5 low (more defensible than a model extrapolation).

## The three components behave very differently

**C2 — maximize.** Best ≈ 71%. Favoured by T = 75, long-ish residence time
(X ≈ 45–60), M3 = 10, high RM charges.

**C5 — easy to suppress, and *aligned* with C2.** C5 is a kinetic intermediate:
it spikes only at **short residence time** (32.7% at X = 12; 23.3% at X = 36),
and stays under ~2% whenever X ≥ 45. Since long X also helps C2, suppressing C5
is essentially free. A small nudge — P1 ≈ 6.2, P2 ≈ 1.5 — trims C5 from 2.7% to
1.3% at almost no C2 cost.

**C3 — coupled to C2; cannot be reduced by tuning.** C3 correlates with C2 at
**+0.73** — they rise together. At every best-C2 run, C3 is already ~21–24%. The
best C2 selectivity in the data, C2/(C2+C3) ≈ 0.77, is reached *at* the C2
optimum. Every knob that improves the C2/C3 split (lower Y_RM12, higher M3) also
lowers absolute C2. Forcing C3 ≤ 20% collapses achievable C2 from 71% to ~12%.

> **Conclusion on C3:** within the current inputs, ~22% C3 is the structural
> "tax" for ~70% C2. Reducing C3 further is a **selectivity / chemistry**
> problem (different catalyst or regime) — not something re-tuning these ten
> knobs can deliver. This should be framed as a *next-experiments* direction.

## Recommended operating point (C5-aware C2 maximum)

| Input | Set to |
|---|---|
| T | 75 |
| P1 | 6.2 |
| P2 | 1.5 |
| RM1 | 13.7 |
| RM2 | 39.6 |
| X | 45 |
| M2 | 4.0 |
| M3 | 10 |
| Y_RM12_a | 35 |
| Y_RM12_b | 68.5 |

Measured at this point: **C2 ≈ 71.3%, C5 ≈ 1.3%, C3 ≈ 23.2%**.

## Honest caveats
- 38 rows / 10 inputs is small; treat recommendations as the best *next
  experiment*, then feed real results back in.
- Search stays within observed input ranges (no extrapolation).
- Inputs treated as independent knobs per instruction; if some are physically
  linked, a constraint can be added later.
