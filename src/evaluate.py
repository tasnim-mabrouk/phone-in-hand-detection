"""Évalue sur le jeu de TEST, séparément par contexte (conduite / classe)."""
import json
from pathlib import Path
import torch, yaml
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from data import ManifestDataset
from model import build_model


def main():
    thr = yaml.safe_load(open("configs/params.yaml"))["evaluate"]["threshold"]
    meta = json.load(open("models/meta.json"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(meta["architecture"], pretrained=False)
    model.load_state_dict(torch.load("models/model.pth", map_location=dev)); model.to(dev).eval()
    out = {}
    for ctx in ["driving", "classroom"]:
        ds = ManifestDataset("data/processed/test.csv", [ctx], meta["image_size"], False)
        if len(ds) == 0:
            continue
        ys, ps = [], []
        with torch.no_grad():
            for x, y in DataLoader(ds, batch_size=32):
                prob = torch.softmax(model(x.to(dev)), 1)[:, 1].cpu()
                ps += (prob >= thr).int().tolist(); ys += y.tolist()
        out[ctx] = {"n": len(ys),
                    "precision": precision_score(ys, ps, zero_division=0),
                    "recall": recall_score(ys, ps, zero_division=0),
                    "f1": f1_score(ys, ps, zero_division=0),
                    "confusion_matrix": confusion_matrix(ys, ps, labels=[0, 1]).tolist()}
        print(ctx, out[ctx])
    Path("reports").mkdir(exist_ok=True)
    json.dump(out, open("reports/metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
