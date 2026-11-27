import json
import torch
from PIL import Image
from data import get_transforms
from model import build_model


def load(path_model="models/model.pth", path_meta="models/meta.json"):
    meta = json.load(open(path_meta))
    m = build_model(meta["architecture"], pretrained=False)
    m.load_state_dict(torch.load(path_model, map_location="cpu")); m.eval()
    return m, get_transforms(meta["image_size"], False)


def predict_image(model, tf, image: Image.Image, threshold=0.5):
    with torch.no_grad():
        p = torch.softmax(model(tf(image.convert("RGB")).unsqueeze(0)), 1)[0, 1].item()
    return {"prediction": "phone_in_hand" if p >= threshold else "no_phone", "confidence": round(p, 4)}
