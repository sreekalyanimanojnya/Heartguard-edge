# HeartGuard Edge

Offline ECG screening and triage support for community health workers in places with no cardiologist nearby.
Built for the Quantumard National Hackathon 2027 (HealthTech).

> **Screening support, not diagnosis.** Triage thresholds are illustrative and not clinically validated. Always consult a doctor.

![demo](docs/demo.png)

## What it does
1. **Cleans** the ECG: 0.5-40 Hz bandpass and a 50 Hz notch filter for mains hum.
2. **Finds heartbeats** with a Pan-Tompkins style R-peak detector.
3. **Extracts features:** heart rate, SDNN, RMSSD, and the share of irregular beats.
4. **Triages** into Normal, Possible arrhythmia, or Refer urgently, and highlights the irregular beats.
5. **Advises** in English, Hindi or Telugu (text). Everything runs offline.

## Run it
**Quickest:** open `notebooks/demo.ipynb` in Google Colab and run all cells.

**Streamlit app (local):**
```bash
pip install -r requirements.txt
python -m streamlit run app/app.py
```

## Project status
| Part | Status |
|---|---|
| Filtering, R-peak detection, HRV features | Working, tested on synthetic ECG |
| Rule-based triage | Working (illustrative thresholds) |
| Streamlit demo app (`app/app.py`) | Written; run it locally with the command above |
| Notebook demo (`notebooks/demo.ipynb`) | Works in Google Colab, no setup |
| ML classifier on MIT-BIH (`src/train_model.py`) | Written, **not yet run on real data** |
| Live ESP32 + AD8232 sensor input | Planned |
| Voice advice, on-device mobile build | Planned |

## Honest limitations
- Demo results use **synthetic** ECG signals, so no accuracy claims are made yet.
- Real metrics (sensitivity, accuracy) will come from running `src/train_model.py` on PhysioNet MIT-BIH data.
- Hindi and Telugu advice text should be reviewed by a native speaker before any real use.

## Structure
```
src/heartguard.py     signal pipeline + triage
src/train_model.py    classifier training on MIT-BIH (PhysioNet)
app/app.py            Streamlit demo
notebooks/demo.ipynb  Colab-ready demo
docs/                 figures and slides
```

Data: MIT-BIH Arrhythmia Database, PhysioNet.
