import io
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from predict import load, predict_image

app = FastAPI(title="Phone in hand detection")
model, tf = load()


@app.post("/predict")
async def predict(file: UploadFile = File(...), context: str = "unknown"):
    img = Image.open(io.BytesIO(await file.read()))
    return {**predict_image(model, tf, img), "context": context}
