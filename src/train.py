"""Entraînement du modèle. Exemple :
python src/train.py --architecture mobilenet_v2 --contexts driving
"""
import argparse, json
from pathlib import Path
import torch, yaml
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader
from data import ManifestDataset
from model import build_model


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

    best = -1
    history = []  # courbes loss / accuracy / recall par époque
    for ep in range(a["epochs"]):
        model.train(); tot = 0
        for x, y in train_dl:
            opt.zero_grad(); loss = loss_fn(model(x.to(dev)), y.to(dev)); loss.backward(); opt.step()
            tot += loss.item()
        ys, ps = predict_all(model, val_dl, dev)
        acc = accuracy_score(ys, ps)
        rec, f1 = recall_score(ys, ps, zero_division=0), f1_score(ys, ps, zero_division=0)
        train_loss = tot / len(train_dl)
        history.append({"epoch": ep, "train_loss": train_loss, "val_accuracy": acc,
                        "val_recall": rec, "val_f1": f1})
        print(f"epoch {ep}: loss={train_loss:.4f} val_acc={acc:.3f} val_recall={rec:.3f} val_f1={f1:.3f}")
        if f1 > best:
            best = f1
            Path("models").mkdir(exist_ok=True)
            torch.save(model.state_dict(), "models/model.pth")
            json.dump({"architecture": a["architecture"], "image_size": a["image_size"]},
                      open("models/meta.json", "w"))
    Path("results").mkdir(exist_ok=True)
    json.dump(history, open("results/history.json", "w"), indent=2)
    print(f"Meilleur val_f1 : {best:.3f}")


if __name__ == "__main__":
    main()