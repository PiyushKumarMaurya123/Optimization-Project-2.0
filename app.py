"""
app.py  -  C2 / C3 / C5 Optimizer (Streamlit)
---------------------------------------------
Objective: maximize C2, while keeping C5 low (easy) and being honest that
C3 is a co-product coupled to C2 (cannot be reduced without losing C2).

Tabs:
  1. Recommended Condition  -> the C5-aware operating point + all three outputs.
  2. What-If Explorer        -> sliders; live C2 (reliable), C3 & C5 (directional).

Self-healing: rebuilds models.pkl from the raw CSV if it is missing.

Run:  streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="C2 / C3 / C5 Optimizer", page_icon="🧪", layout="wide")
INPUTS = ["T", "P1", "P2", "RM1", "RM2", "X", "M2", "M3", "Y_RM12_a", "Y_RM12_b"]
PKL = "models.pkl"


@st.cache_resource(show_spinner="Loading models…")
def load():
    import joblib
    if os.path.exists(PKL):
        try:
            return joblib.load(PKL)
        except Exception:
            pass
    import train_optimize as t
    t.main()
    return joblib.load(PKL)


b = load()
bounds = {c: bd for c, bd in zip(INPUTS, b["bounds"])}
rec = b["rec_inputs"]
rec_meas = b["rec_meas"]
loocv = b["loocv"]
imp = b["importances_C2"]


def predict(values):
    x = np.array([[values[c] for c in INPUTS]])
    return (float(b["model_C2"].predict(x)[0]),
            max(0.0, float(b["model_C3"].predict(x)[0])),
            max(0.0, float(b["model_C5"].predict(x)[0])))


st.title("🧪 C2 / C3 / C5 Optimizer")
st.caption(
    "Goal: **maximize C2**, keep **C5 low**, and watch **C3** (a co-product). "
    f"Validation (LOOCV, n=38): C2 R²={loocv['C2'][0]:.2f} (reliable) · "
    f"C3 R²={loocv['C3'][0]:.2f} · C5 R²={loocv['C5'][0]:.2f} (directional only)."
)

t1, t2 = st.tabs(["① Recommended Condition", "② What-If Explorer"])

with t1:
    st.subheader("Recommended operating point")
    st.caption("Best real measured run that maximizes C2 while keeping C5 low.")
    c1, c2, c3 = st.columns(3)
    c1.metric("C2 (maximize)", f"{rec_meas['C2']:.1f} %")
    c2.metric("C5 (minimized)", f"{rec_meas['C5']:.2f} %")
    c3.metric("C3 (co-product)", f"{rec_meas['C3']:.1f} %",
              help="C3 is coupled to C2 (corr +0.73). This is already near the "
                   "best C2/C3 split the data allows — reducing it further means "
                   "losing C2 and is a chemistry/selectivity problem, not a tuning one.")

    st.dataframe(
        pd.DataFrame({"Input": INPUTS, "Set to": [round(rec[c], 2) for c in INPUTS]}),
        hide_index=True, use_container_width=True)

    st.info(
        "**The three-component story.** C5 is suppressed for free — long residence "
        "time X helps both C2 and C5. C3 is the opposite: it tracks C2, so ~21–24% "
        "C3 is the unavoidable 'tax' for ~70% C2 with these knobs. Lowering C3 needs "
        "new chemistry, not re-tuning.")

    st.subheader("What drives C2 (feature importance)")
    s = pd.Series(imp).reindex(INPUTS).sort_values()
    st.bar_chart(s, horizontal=True)

with t2:
    st.subheader("Adjust inputs → live predictions")
    st.caption("Sliders start at the recommended point. C2 is reliable; "
               "C3 & C5 are directional (low-confidence models).")
    ca, cb = st.columns(2)
    vals = {}
    for i, c in enumerate(INPUTS):
        lo, hi = bounds[c]
        tgt = ca if i % 2 == 0 else cb
        step = max((hi - lo) / 100.0, 0.01)
        vals[c] = tgt.slider(c, float(lo), float(hi), float(rec[c]),
                             step=float(round(step, 3)))

    pc2, pc3, pc5 = predict(vals)
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("C2 predicted", f"{pc2:.1f} %", delta=f"{pc2-rec_meas['C2']:+.1f} vs rec")
    m2.metric("C3 predicted", f"{pc3:.1f} %")
    m3.metric("C5 predicted", f"{pc5:.2f} %")

    if vals["X"] <= 36:
        st.warning("Short residence time (X ≤ 36): C5 risk zone — C5 spikes here.")
    if pc3 > 25:
        st.warning("C3 is high here — note it tends to rise together with C2.")
