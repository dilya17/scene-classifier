# calibration_report.py
# Recomputes the summary, temperature scaling, ECE and abstention numbers
# from the saved logits (results/logits_*.npz) - no GPU, no image download.
#
#   pip3 install numpy scipy scikit-learn huggingface_hub
#   python3 calibration_report.py --results kaggle_out/results --photos kaggle_out/repo/test_set/photos.csv

import argparse
import os

import numpy as np
import pandas as pd
from huggingface_hub import list_repo_files
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results")
parser.add_argument("--photos", default="test_set/photos.csv")
args = parser.parse_args()

CLASSES = ["buildings", "forest", "glacier", "mountain", "water", "street"]
INTEL = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
SEEDS = [0, 1, 2]

# Validation labels: same file order and same split as in the notebook
files = sorted(f for f in list_repo_files("dnth/clean-intel-scene-classification",
                                           repo_type="dataset", token=os.environ.get("HF_TOKEN"))
               if f.lower().endswith((".jpg", ".jpeg", ".png")))
labels = np.array([INTEL.index(f.split("/")[-2]) for f in files])
_, idx_va = train_test_split(np.arange(len(labels)), test_size=0.15, stratify=labels, random_state=42)
y_val = labels[idx_va]

meta = pd.read_csv(args.photos)
y_test = meta["class"].map({c: i for i, c in enumerate(CLASSES)}).values

L = {(m, s): np.load(f"{args.results}/logits_{m}_s{s}.npz") for m in ["cnn", "resnet18"] for s in SEEDS}


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(p, y, bins=15):
    conf, ok = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    return sum((((conf > lo) & (conf <= hi)).mean() * abs(ok[(conf > lo) & (conf <= hi)].mean() - conf[(conf > lo) & (conf <= hi)].mean()))
               for lo, hi in zip(edges[:-1], edges[1:]) if ((conf > lo) & (conf <= hi)).any())


def nll(T, z, y):
    p = softmax(z / T)
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()


# Check that the reconstructed validation labels are right
f1_check = f1_score(y_val, L["resnet18", 0]["val"].argmax(1), average="macro")
print(f"Check: ResNet-18 s0 val macro-F1 = {f1_check:.3f} (log said 0.951)")
if abs(f1_check - 0.951) > 0.005:
    raise SystemExit("Validation labels do not match the notebook - stop and send this output.")

rows, cal = [], []
for m in ["cnn", "resnet18"]:
    v = [f1_score(y_val, L[m, s]["val"].argmax(1), average="macro") for s in SEEDS]
    t = [f1_score(y_test, L[m, s]["test"].argmax(1), average="macro") for s in SEEDS]
    rows.append(dict(model=m, val_mean=np.mean(v), val_std=np.std(v),
                     phone_mean=np.mean(t), phone_std=np.std(t), drop=np.mean(v) - np.mean(t)))
    for s in SEEDS:
        T = minimize_scalar(nll, bounds=(0.05, 10), method="bounded", args=(L[m, s]["val"], y_val)).x
        for split, y in [("val", y_val), ("phone", y_test)]:
            z = L[m, s][split if split == "val" else "test"]
            cal.append(dict(model=m, seed=s, split=split, T=T,
                            ece_before=ece(softmax(z), y), ece_after=ece(softmax(z / T), y)))

print("\nMacro-F1 (mean ± std over 3 seeds)")
print(pd.DataFrame(rows).round(3).to_string(index=False))

cal = pd.DataFrame(cal)
print("\nTemperature scaling (fitted on val), ECE 15 bins - mean over seeds")
print(cal.groupby(["model", "split"])[["T", "ece_before", "ece_after"]].mean().round(3).to_string())

T0 = cal[(cal.model == "resnet18") & (cal.seed == 0)]["T"].iloc[0]
print(f"\nT for predict.py (ResNet-18 seed 0): {T0:.3f}")

pv, pt = softmax(L["resnet18", 0]["val"] / T0), softmax(L["resnet18", 0]["test"] / T0)
for target in [0.95, 0.98]:
    conf = np.sort(pv.max(1))[::-1]
    ok = (pv.argmax(1) == y_val)[np.argsort(-pv.max(1))]
    acc = np.cumsum(ok) / np.arange(1, len(ok) + 1)
    good = np.where(acc >= target)[0]
    tau = conf[good.max()] if len(good) else 1.0
    for name, p, y in [("val", pv, y_val), ("phone", pt, y_test)]:
        mask = p.max(1) >= tau
        print(f"target {target:.0%}: tau={tau:.3f}  {name:5} coverage={mask.mean():.3f}  "
              f"accuracy={(p.argmax(1) == y)[mask].mean():.3f}")
