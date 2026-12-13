"""Train a classifier on real MIT-BIH data (needs internet once, plus: pip install wfdb scikit-learn).
Window label: abnormal if the 30 s window holds 3+ beats not annotated 'N'. Run: python src/train_model.py"""
import numpy as np, wfdb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, recall_score
from heartguard import analyse

RECORDS = ["100", "101", "102", "103", "105", "106", "108", "109", "111", "112", "113", "114", "115", "116"]
X, y, g = [], [], []
for rec in RECORDS:
    r = wfdb.rdrecord(rec, pn_dir="mitdb", channels=[0]); a = wfdb.rdann(rec, "atr", pn_dir="mitdb")
    fs, sig = r.fs, r.p_signal[:, 0]; w = 30 * fs
    for s in range(0, len(sig) - w, w):
        res = analyse(sig[s:s + w], fs)
        if not res["ok"]: continue
        inside = (a.sample >= s) & (a.sample < s + w)
        bad = sum(1 for sym in np.array(a.symbol)[inside] if sym not in "N.+")
        X.append(list(res["feat"].values())); y.append(int(bad >= 3)); g.append(rec)
X, y, g = np.array(X), np.array(y), np.array(g)
tr, te = next(GroupShuffleSplit(test_size=.3, random_state=0).split(X, y, g))  # split by patient, not by window
clf = RandomForestClassifier(200, class_weight="balanced", random_state=0).fit(X[tr], y[tr])
p = clf.predict(X[te])
print(classification_report(y[te], p, target_names=["normal", "abnormal"]))
print("Sensitivity (abnormal recall):", round(recall_score(y[te], p), 3))
