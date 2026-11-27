"""Entraînement + suivi MLflow. Exemple :
python src/train.py --architecture mobilenet_v2 --contexts driving --run-name exp1_mobilenet
"""
import argparse, json, subprocess
from pathlib import Path
import mlflow, torch, yaml
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader
from data import ManifestDataset
from model import build_model


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def predict_all(model, loader, dev):
    model.eval(); ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps += model(x.to(dev)).argmax(1).cpu().tolist(); ys += y.tolist()
    return ys, ps


def main():
    p = yaml.safe_load(open("configs/params.yaml"))["train"]
    ap = argparse.ArgumentParser()
    for k, v in p.items():
        ap.add_argument(f"--{k.replace('_', '-')}", default=v, type=type(v))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--dataset-version", default="v1")
    a = vars(ap.parse_args())
    a = {k.replace("-", "_"): v for k, v in a.items()}
    torch.manual_seed(a["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = a["contexts"].split(",")
    mk = lambda f, tr: DataLoader(ManifestDataset(f"data/processed/{f}.csv", ctx, a["image_size"], tr),
                                  batch_size=a["batch_size"], shuffle=tr, num_workers=a["num_workers"])
    train_dl, val_dl = mk("train", True), mk("val", False)
    labels = train_dl.dataset.df["label"]
    w = torch.tensor([len(labels) / (2 * (labels == c).sum()) for c in (0, 1)], dtype=torch.float).to(dev)
    model = build_model(a["architecture"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a["learning_rate"])
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)  # gère le déséquilibre

    mlflow.set_experiment("Phone_In_Hand_Detection")
    with mlflow.start_run(run_name=a["run_name"]):
        mlflow.log_params({k: a[k] for k in p})
        mlflow.log_param("dataset_version", a["dataset_version"])
        mlflow.log_param("git_commit", git_commit())
        best = -1
        for ep in range(a["epochs"]):
            model.train(); tot = 0
            for x, y in train_dl:
                opt.zero_grad(); loss = loss_fn(model(x.to(dev)), y.to(dev)); loss.backward(); opt.step()
                tot += loss.item()
            ys, ps = predict_all(model, val_dl, dev)
            rec, f1 = recall_score(ys, ps, zero_division=0), f1_score(ys, ps, zero_division=0)
            mlflow.log_metrics({"train_loss": tot / len(train_dl), "val_recall": rec, "val_f1": f1}, step=ep)
            print(f"epoch {ep}: loss={tot/len(train_dl):.4f} val_recall={rec:.3f} val_f1={f1:.3f}")
            if f1 > best:
                best = f1
                Path("models").mkdir(exist_ok=True)
                torch.save(model.state_dict(), "models/model.pth")
                json.dump({"architecture": a["architecture"], "image_size": a["image_size"]},
                          open("models/meta.json", "w"))
        mlflow.log_metric("best_val_f1", best)
        mlflow.log_artifact("models/meta.json")


if __name__ == "__main__":
    main()
