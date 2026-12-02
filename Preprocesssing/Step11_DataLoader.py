import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
import numpy as np
import os

base_path = r"C:\Users\rahma\OneDrive\Desktop\COR_LVH"

class EchoDataset(Dataset):
    def __init__(self, csv_path, img_folder):
        self.df = pd.read_csv(csv_path)
        self.img_folder = img_folder
        self.wide = self.df.pivot(index='HashedFileName', columns='Calc', values='CalcValue').reset_index()
        self.video_ids = self.wide['HashedFileName'].tolist()

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, index):
        name = self.video_ids[index]
        img_path = os.path.join(self.img_folder, name + '.png')
        img = cv2.imread(img_path)
        row = self.wide[self.wide['HashedFileName'] == name].iloc[0]
        target = np.array([row['IVSd'], row['LVIDd'], row['LVPWd']], dtype=np.float32)
        img_normalized = img.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1)
        target_tensor = torch.from_numpy(target)
        return img_tensor, target_tensor

# ===== بناء الـDataset =====
dataset = EchoDataset(
    csv_path=os.path.join(base_path, "ResizedMeasurements.csv"),
    img_folder=os.path.join(base_path, "resized_frames")
)
print("عدد العناصر بالـDataset:", len(dataset))

img, target = dataset[0]
print("شكل الصورة (Tensor):", img.shape)
print("القياسات:", target)

# ===== بناء الـDataLoader =====
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
print("عدد الـbatches:", len(dataloader))

# ===== اختبار دفعة واحدة =====
batch_imgs, batch_targets = next(iter(dataloader))
print("شكل دفعة الصور:", batch_imgs.shape)
print("شكل دفعة القياسات:", batch_targets.shape)