import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
import numpy as np
import os

base_path = r"C:\Users\rahma\OneDrive\Desktop\COR_LVH"

class EchoDataset(Dataset):
    def __init__(self, df, img_folder):
        self.wide = df.pivot(index='HashedFileName', columns='Calc', values='CalcValue').reset_index()
        self.video_ids = self.wide['HashedFileName'].tolist()
        self.img_folder = img_folder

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

# ===== تحميل الملف النهائي وتقسيمه حسب split الرسمي =====
df = pd.read_csv(os.path.join(base_path, "FinalCleanMeasurements.csv"))

train_df = df[df['split'] == 'train']
val_df = df[df['split'] == 'val']
test_df = df[df['split'] == 'test']

print("train:", train_df['HashedFileName'].nunique())
print("val:", val_df['HashedFileName'].nunique())
print("test:", test_df['HashedFileName'].nunique())

img_folder = os.path.join(base_path, "resized_frames")

train_dataset = EchoDataset(train_df, img_folder)
val_dataset = EchoDataset(val_df, img_folder)
test_dataset = EchoDataset(test_df, img_folder)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print("\ntrain batches:", len(train_loader))
print("val batches:", len(val_loader))
print("test batches:", len(test_loader))

# ===== اختبار سريع لكل واحد =====
for name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
    imgs, targets = next(iter(loader))
    print(f"{name}: batch صور شكله {imgs.shape}, batch قياسات شكله {targets.shape}")

