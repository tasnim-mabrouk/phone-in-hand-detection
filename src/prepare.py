"""Construit les manifestes train/val/test.
Split par GROUPE (conducteur ou session de classe) pour éviter la fuite de données.
Classes : 1 = phone_in_hand (c1..c4), 0 = no_phone (autres).
"""
from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit

PHONE_CLASSES = {"c1", "c2", "c3", "c4"}
RAW = Path("data/raw/state_farm")
CLASSROOM = Path("data/classroom")
OUT = Path("data/processed")


def to_binary(class_name: str) -> int:
    return 1 if class_name in PHONE_CLASSES else 0


def split_by_group(df, ratios, seed):
    """Retourne (train, val, test) sans aucun groupe partagé."""
    train_r, val_r, test_r = ratios
    gss = GroupShuffleSplit(n_splits=1, test_size=test_r, random_state=seed)
    trainval_idx, test_idx = next(gss.split(df, groups=df["group"]))
    trainval, test = df.iloc[trainval_idx], df.iloc[test_idx]
    rel_val = val_r / (train_r + val_r)
    gss = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
    tr_idx, va_idx = next(gss.split(trainval, groups=trainval["group"]))
    return trainval.iloc[tr_idx], trainval.iloc[va_idx], test


def load_driving():
    df = pd.read_csv(RAW / "driver_imgs_list.csv")  # subject, classname, img
    df["path"] = [str(RAW / "imgs" / "train" / c / i) for c, i in zip(df["classname"], df["img"])]
    df["label"] = df["classname"].map(to_binary)
    df["group"] = "driver_" + df["subject"].astype(str)
    df["context"] = "driving"
    return df[["path", "label", "group", "context"]]


def load_classroom():
    """data/classroom/labels.csv : colonnes path,label,session (path relatif à data/classroom)."""
    f = CLASSROOM / "labels.csv"
    if not f.exists():
        print("Pas de labels.csv pour la classe : contexte 'classroom' ignoré.")
        return None
    df = pd.read_csv(f)
    df["path"] = [str(CLASSROOM / p) for p in df["path"]]
    df["group"] = "session_" + df["session"].astype(str)
    df["context"] = "classroom"
    return df[["path", "label", "group", "context"]]


def main():
    p = yaml.safe_load(open("configs/params.yaml"))["prepare"]
    ratios = (p["train_ratio"], p["val_ratio"], p["test_ratio"])
    parts = [split_by_group(load_driving(), ratios, p["seed"])]
    cl = load_classroom()
    if cl is not None:
        parts.append(split_by_group(cl, ratios, p["seed"]))
    OUT.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(["train", "val", "test"]):
        pd.concat([x[i] for x in parts]).to_csv(OUT / f"{name}.csv", index=False)
        print(name, sum(len(x[i]) for x in parts), "images")


if __name__ == "__main__":
    main()
