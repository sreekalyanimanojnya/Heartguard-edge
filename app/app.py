import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, streamlit as st, matplotlib.pyplot as plt
from heartguard import analyse, synth_ecg, LEVELS

ADVICE = {
 "English": ["No action needed. Continue routine check-ups.", "Repeat the reading and visit the health centre soon.", "Go to the nearest health centre today."],
 "हिन्दी": ["कोई कार्रवाई ज़रूरी नहीं। सामान्य जाँच जारी रखें।", "दोबारा जाँच करें और जल्द स्वास्थ्य केंद्र जाएँ।", "आज ही नज़दीकी स्वास्थ्य केंद्र जाएँ।"],
 "తెలుగు": ["ఎలాంటి చర్య అవసరం లేదు. సాధారణ తనిఖీలు కొనసాగించండి.", "మళ్లీ పరీక్షించి, త్వరలో ఆరోగ్య కేంద్రానికి వెళ్లండి.", "ఈ రోజే సమీప ఆరోగ్య కేంద్రానికి వెళ్లండి."]}
COL = ["#2F7D5B", "#E0A33A", "#F2604F"]
DEMOS = {"Normal rhythm (72 bpm)": dict(hr=72), "Fast heart rate (130 bpm)": dict(hr=130),
         "Slow heart rate (45 bpm)": dict(hr=45), "Irregular rhythm": dict(irregular=True, seed=3), "Very fast (165 bpm)": dict(hr=165)}

st.set_page_config(page_title="HeartGuard Edge", page_icon="🫀")
st.title("HeartGuard Edge")
st.caption("Offline ECG screening and triage support. Not a diagnosis: always consult a doctor.")
lang = st.sidebar.selectbox("Advice language", list(ADVICE))
src = st.sidebar.radio("ECG source", ["Demo (synthetic)", "Upload CSV"])
fs = 250
if src == "Demo (synthetic)":
    sig = synth_ecg(**DEMOS[st.sidebar.selectbox("Scenario", list(DEMOS))])
else:
    fs = st.sidebar.number_input("Sampling rate (Hz)", 100, 1000, 250)
    up = st.sidebar.file_uploader("CSV with one ECG value per row", type="csv")
    if not up: st.info("Upload an ECG CSV to begin."); st.stop()
    sig = np.loadtxt(up, delimiter=",", usecols=0)
res = analyse(sig, fs)
if not res["ok"]:
    st.error("Signal too noisy or too short. Please retake the reading."); st.stop()
i = LEVELS.index(res["level"]); f = res["feat"]
st.markdown(f"<div style='background:{COL[i]};color:white;padding:14px;border-radius:12px;font-size:22px;font-weight:700'>{res['level']}</div>", unsafe_allow_html=True)
st.subheader(ADVICE[lang][i])
t = np.arange(len(res["x"])) / fs; sh = min(len(t), int(10 * fs))
fig, ax = plt.subplots(figsize=(9, 3)); ax.plot(t[:sh], res["x"][:sh], color="#0F2B33", lw=1)
pk = res["peaks"][res["peaks"] < sh]; ax.plot(t[pk], res["x"][pk], "o", color="#2F7D5B", ms=4, label="R-peaks")
fl = res["flagged"][res["flagged"] < sh]; ax.plot(t[fl], res["x"][fl], "o", color="#F2604F", ms=9, label="Irregular beats")
ax.set(xlabel="Seconds", yticks=[]); ax.legend(loc="upper right"); st.pyplot(fig)
c = st.columns(4); c[0].metric("Heart rate", f"{f['hr']:.0f} bpm"); c[1].metric("SDNN", f"{f['sdnn']:.0f} ms")
c[2].metric("RMSSD", f"{f['rmssd']:.0f} ms"); c[3].metric("Irregular beats", f"{f['irr']*100:.0f}%")
st.caption("Triage thresholds are illustrative and not clinically validated.")
