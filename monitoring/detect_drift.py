"""Drift : images de conduite (référence) vs images de classe (production)."""
from pathlib import Path
import cv2, pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def features(paths):
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        g, hsv = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w = g.shape
        rows.append({"brightness": float(g.mean()), "contrast": float(g.std()),
                     "sharpness": float(cv2.Laplacian(g, cv2.CV_64F).var()),
                     "saturation": float(hsv[:, :, 1].mean()), "width": w, "height": h,
                     "aspect_ratio": w / h})
    if not rows:
        raise ValueError("Aucune image valide")
    return pd.DataFrame(rows)


test = pd.read_csv("data/processed/test.csv")
ref = features(test[test.context == "driving"].sample(500, random_state=0, replace=False)["path"]) \
    if (test.context == "driving").sum() >= 500 else features(test[test.context == "driving"]["path"])
prod = features(test[test.context == "classroom"]["path"])
Path("reports").mkdir(exist_ok=True)
Report([DataDriftPreset()]).run(prod, ref).save_html("reports/drift_report.html")
print("Rapport de drift généré : reports/drift_report.html")
