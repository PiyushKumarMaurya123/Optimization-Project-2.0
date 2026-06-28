"""
train_optimize.py
-----------------
Reproducible pipeline for the C2 / C3 / C5 study.

  1. Read the raw CSV (multi-row header) and clean it.
  2. Keep the 10 chosen inputs + targets C2, C3, C5.
  3. Train:
       - C2  -> Random Forest   (reliable; LOOCV R2 ~0.6)
       - C3  -> Ridge           (directional only; weak)
       - C5  -> Ridge           (directional only; weak)
  4. Pick the recommended operating point: the best real run that maximizes
     C2 while keeping C5 <= 2%.
  5. Save models.pkl (consumed by app.py).

Run:  python train_optimize.py
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_absolute_error

RAW_CSV = "_My_Task_-_Sheet1.csv"
CLEAN_CSV = "cleaned_data.csv"
PKL = "models.pkl"
INPUTS = ["T", "P1", "P2", "RM1", "RM2", "X", "M2", "M3", "Y_RM12_a", "Y_RM12_b"]
TARGETS = ["C2", "C3", "C5"]


def _to_num(s):
    s = s.astype(str).str.strip().replace({"NA": np.nan, "nan": np.nan, "": np.nan})
    return pd.to_numeric(s.str.replace("%", "", regex=False), errors="coerce")


def load_and_clean(path=RAW_CSV):
    df = pd.read_csv(path, header=None)
    raw = df.iloc[4:].copy().reset_index(drop=True)
    raw.columns = ["_drop", "Trial", "Cond", "V", "T", "P1", "P2", "RM1", "RM2",
                   "Y_RM12_a", "X", "Y_RM12_b", "M1", "M2", "M3", "TARGET",
                   "C1", "C2", "C3", "C4", "C5", "C6", "Y1", "Y2", "Y1Y2"]
    for c in raw.columns:
        raw[c] = _to_num(raw[c])
    tidy = raw[INPUTS + TARGETS].dropna().reset_index(drop=True)
    tidy.to_csv(CLEAN_CSV, index=False)
    print(f"[clean] {len(tidy)} rows -> {CLEAN_CSV}")
    return tidy


def loocv(X, y, make):
    p = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        m = make(); m.fit(X[tr], y[tr]); p[te] = m.predict(X[te])
    return r2_score(y, p), mean_absolute_error(y, p)


def main():
    d = load_and_clean()
    X = d[INPUTS].values

    mk_c2 = lambda: RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    mk_lin = lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))

    cv = {
        "C2": loocv(X, d.C2.values, mk_c2),
        "C3": loocv(X, d.C3.values, mk_lin),
        "C5": loocv(X, d.C5.values, mk_lin),
    }
    for k, (r2, mae) in cv.items():
        print(f"[cv] {k}: R2={r2:.3f}  MAE={mae:.2f}")

    m_c2 = mk_c2().fit(X, d.C2.values)
    m_c3 = mk_lin().fit(X, d.C3.values)
    m_c5 = mk_lin().fit(X, d.C5.values)
    bounds = [[float(d[c].min()), float(d[c].max())] for c in INPUTS]

    rec = d[d.C5 <= 2].sort_values("C2", ascending=False).iloc[0]
    rec_inputs = {c: float(rec[c]) for c in INPUTS}
    rec_meas = {t: float(rec[t]) for t in TARGETS}
    print(f"[rec] {rec_inputs}\n      measured {rec_meas}")

    joblib.dump({
        "inputs": INPUTS, "bounds": bounds,
        "model_C2": m_c2, "model_C3": m_c3, "model_C5": m_c5,
        "loocv": {k: [float(v[0]), float(v[1])] for k, v in cv.items()},
        "rec_inputs": rec_inputs, "rec_meas": rec_meas,
        "importances_C2": {c: float(i) for c, i in zip(INPUTS, m_c2.feature_importances_)},
    }, PKL)
    print(f"[save] -> {PKL}")


if __name__ == "__main__":
    main()
