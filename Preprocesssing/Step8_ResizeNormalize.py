import cv2
import pandas as pd
import os
import time

TARGET_SIZE = 256
base_path = r"C:\Users\rahma\OneDrive\Desktop\COR_LVH"
extracted_path = os.path.join(base_path, "extracted_frames")
resized_path = os.path.join(base_path, "resized_frames")
os.makedirs(resized_path, exist_ok=True)

df = pd.read_csv(os.path.join(base_path, "FinalCleanMeasurements.csv"))
video_info = df.groupby('HashedFileName')[['Width', 'Height']].first().reset_index()
total = len(video_info)
print("إجمالي الفيديوهات:", total)

resized_coords = []
success = 0
missing = []
start = time.time()

for idx, row in video_info.iterrows():
    name = row['HashedFileName']
    orig_w, orig_h = row['Width'], row['Height']
    img_path = os.path.join(extracted_path, name + ".png")

    if not os.path.exists(img_path):
        missing.append(name)
        continue

    img = cv2.imread(img_path)
    if img is None:
        missing.append(name)
        continue

    resized_img = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE))
    cv2.imwrite(os.path.join(resized_path, name + ".png"), resized_img)

    scale_x = TARGET_SIZE / orig_w
    scale_y = TARGET_SIZE / orig_h
    video_rows = df[df['HashedFileName'] == name]
    for _, meas in video_rows.iterrows():
        resized_coords.append({
            'HashedFileName': name, 'Calc': meas['Calc'], 'CalcValue': meas['CalcValue'],
            'X1_resized': meas['X1']*scale_x, 'X2_resized': meas['X2']*scale_x,
            'Y1_resized': meas['Y1']*scale_y, 'Y2_resized': meas['Y2']*scale_y,
        })
    success += 1

    if success % 500 == 0:
        elapsed = time.time() - start
        print(f"وصلنا: {success}/{total} ({elapsed:.1f} ثانية)")

resized_df = pd.DataFrame(resized_coords)
resized_df.to_csv(os.path.join(base_path, "ResizedMeasurements.csv"), index=False)
elapsed = time.time() - start
 print(f"\n✅ خلص! نجح: {success}, مفقودة: {len(missing)}, الوقت: {elapsed:.1f} ثانية")