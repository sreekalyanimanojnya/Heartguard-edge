"""HeartGuard Edge core: ECG cleaning, R-peak detection, HRV features, triage."""
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, find_peaks

LEVELS = ("Normal", "Possible arrhythmia", "Refer urgently")

def clean(sig, fs, mains=50):
    """Bandpass 0.5-40 Hz, then notch out mains hum (50 Hz in India)."""
    b, a = butter(3, [0.5, 40], btype="band", fs=fs)
    x = filtfilt(b, a, sig)
    b, a = iirnotch(mains, 30, fs=fs)
    return filtfilt(b, a, x)

def detect_r_peaks(x, fs):
    """Pan-Tompkins style: bandpass 5-15 Hz, differentiate, square, integrate, threshold."""
    b, a = butter(2, [5, 15], btype="band", fs=fs)
    f = filtfilt(b, a, x)
    m = np.convolve(np.diff(f, prepend=f[0]) ** 2, np.ones(max(1, int(.15 * fs))) / max(1, int(.15 * fs)), mode="same")
    pk, _ = find_peaks(m, height=.35 * np.percentile(m, 99), distance=int(.25 * fs))
    r = int(.08 * fs)  # refine each peak to the true R apex
    return np.unique([max(0, p - r) + int(np.argmax(np.abs(x[max(0, p - r):p + r]))) for p in pk])

def triage(f):
    """Illustrative thresholds for a prototype. NOT clinically validated."""
    if f["hr"] < 40 or f["hr"] > 150 or f["irr"] > .5:
        return LEVELS[2]
    if f["hr"] < 50 or f["hr"] > 100 or f["irr"] > .15 or f["cv"] > .12:
        return LEVELS[1]
    return LEVELS[0]

def analyse(sig, fs):
    x = clean(np.asarray(sig, float), fs)
    p = detect_r_peaks(x, fs)
    if len(p) < 5:
        return dict(x=x, peaks=p, ok=False)
    rr = np.diff(p) / fs
    odd = np.abs(rr - np.median(rr)) / np.median(rr) > .2
    f = dict(hr=60 / rr.mean(), sdnn=rr.std() * 1000, rmssd=np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000,
             cv=rr.std() / rr.mean(), irr=float(odd.mean()))
    return dict(x=x, peaks=p, ok=True, feat=f, flagged=p[1:][odd], level=triage(f))

def synth_ecg(hr=72, irregular=False, secs=30, fs=250, seed=0):
    """Synthetic ECG (for demos and tests only) with baseline drift, mains hum and noise."""
    rng = np.random.default_rng(seed); n = int(secs * fs); t = np.arange(n) / fs; sig = np.zeros(n); times = [.5]
    while times[-1] < secs:
        times.append(times[-1] + (rng.uniform(.4, 1.1) if irregular else 60 / hr * (1 + rng.normal(0, .03))))
    for c in times:
        for a, mu, s in [(.15, -.2, .025), (-.12, -.04, .012), (1., 0, .012), (-.25, .04, .012), (.3, .25, .045)]:
            sig += a * np.exp(-((t - c - mu) ** 2) / (2 * s ** 2))
    return sig + .15 * np.sin(2 * np.pi * .3 * t) + .05 * np.sin(2 * np.pi * 50 * t) + rng.normal(0, .03, n)
