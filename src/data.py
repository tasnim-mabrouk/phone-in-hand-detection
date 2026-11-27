import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_transforms(size, train):
    if train:  # augmentation UNIQUEMENT sur le train
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.RandomRotation(10),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return transforms.Compose([transforms.Resize((size, size)),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class ManifestDataset(Dataset):
    def __init__(self, csv, contexts, size, train):
        df = pd.read_csv(csv)
        self.df = df[df["context"].isin(contexts)].reset_index(drop=True)
        self.tf = get_transforms(size, train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(r["path"]).convert("RGB")), int(r["label"])
