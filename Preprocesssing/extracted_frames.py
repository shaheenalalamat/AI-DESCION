"""Run this on your machine, in the folder containing extracted_frames,
to compute real file-size and brightness/contrast stats from your actual data.
Prints the numbers you need to set MAX_FILE_BYTES, MIN_STD, MIN_MEAN, MAX_MEAN correctly."""

import os
import glob
import cv2
import numpy as np

FRAMES_DIR = "extracted_frames"  # غيّري المسار لو مختلف عندك
SAMPLE_SIZE = 200  # عدد الصور تاخدي عينة منها (0 = كل الصور)

paths = glob.glob(os.path.join(FRAMES_DIR, "**", "*.png"), recursive=True)
if not paths:
    paths = glob.glob(os.path.join(FRAMES_DIR, "**", "*.jpg"), recursive=True)

if not paths:
    print(f"ما لقيت صور بمجلد {FRAMES_DIR} — تأكدي من المسار.")
    exit()

if SAMPLE_SIZE and len(paths) > SAMPLE_SIZE:
    np.random.seed(0)
    paths = list(np.random.choice(paths, SAMPLE_SIZE, replace=False))

sizes = []
means = []
stds = []
widths = []
heights = []

for p in paths:
    sizes.append(os.path.getsize(p))
    img = cv2.imread(p)
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    means.append(gray.mean())
    stds.append(gray.std())
    h, w = img.shape[:2]
    widths.append(w)
    heights.append(h)

sizes = np.array(sizes)
means = np.array(means)
stds = np.array(stds)

print(f"عدد الصور المفحوصة: {len(paths)}\n")

print("=== حجم الملف (بايت) ===")
print(f"أصغر: {sizes.min():,} | أكبر: {sizes.max():,} | متوسط: {sizes.mean():,.0f}")
print(f"مقترح MAX_FILE_BYTES (أكبر قيمة × 5 كهامش أمان): {int(sizes.max() * 5):,}\n")

print("=== الأبعاد ===")
print(f"العرض: {min(widths)}-{max(widths)} | الارتفاع: {min(heights)}-{max(heights)}\n")

print("=== السطوع (mean) ===")
print(f"أصغر: {means.min():.2f} | أكبر: {means.max():.2f} | متوسط: {means.mean():.2f} | انحراف معياري: {means.std():.2f}")
print(f"مقترح MIN_MEAN (أصغر قيمة - هامش): {max(0, means.min() - 5):.1f}")
print(f"مقترح MAX_MEAN (أكبر قيمة + هامش): {min(255, means.max() + 5):.1f}\n")

print("=== التباين (std) ===")
print(f"أصغر: {stds.min():.2f} | أكبر: {stds.max():.2f} | متوسط: {stds.mean():.2f}")
print(f"مقترح MIN_STD (أصغر قيمة - هامش): {max(0, stds.min() - 2):.1f}")

