# C2 / C3 / C5 Optimizer

Find operating conditions that **maximize C2** (main-product yield) while
**suppressing C5** and accounting for **C3**, then demonstrate it in an
interactive Streamlit app.

## Inputs (10 knobs)
`T, P1, P2, RM1, RM2, X, M2, M3, Y_RM12_a, Y_RM12_b`
(The raw sheet has two columns both named `Y_RM12`; they hold different data and
are split into `Y_RM12_a` / `Y_RM12_b`. `M1` is constant and dropped.)

## Files
| File | What it is |
|---|---|
| `train_optimize.py` | Clean raw CSV → train C2/C3/C5 models → pick recommended point → save `models.pkl` |
| `app.py` | Streamlit app (Recommended Condition + What-If Explorer) |
| `methodology_notes.md` | Mentor-facing write-up of the findings |
| `models.pkl` | Saved model bundle the app loads |
| `cleaned_data.csv` | Tidy 10-input + C2/C3/C5 table |
| `requirements.txt` | Dependencies |
| `_My_Task_-_Sheet1.csv` | Original raw export (keeps the pipeline reproducible) |

## Run
```bash
pip install -r requirements.txt
python train_optimize.py     # optional: rebuild models from the raw CSV
streamlit run app.py
```
The app self-heals: it rebuilds `models.pkl` automatically if missing.

## Headline result
- **C2:** best ≈ 71% at T=75, X≈45, M3=10, high RM charges.
- **C5:** suppressed for free — long residence time X helps both C2 and C5.
  Recommended nudge (P1≈6.2, P2≈1.5) cuts C5 to ≈1.3%.
- **C3:** coupled to C2 (corr +0.73). ~22% C3 is the unavoidable tax for ~70% C2
  with these knobs; reducing it further is a chemistry/selectivity problem, not
  a tuning one. See `methodology_notes.md`.

## Validation (LOOCV, n=38)
C2 R² ≈ 0.6 (reliable) · C3 R² ≈ 0.2 · C5 R² ≈ 0.2 (directional only).
