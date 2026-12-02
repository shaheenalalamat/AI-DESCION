import pandas as pd
import cv2
import os

# ===== إعداد المسارات =====
base_path = r"C:\Users\rahma\OneDrive\Desktop\COR_LVH\EchoNet-LVH"
csv_path = r"C:\Users\rahma\OneDrive\Desktop\COR_LVH\FinalCleanMeasurements.csv"

# ===== قراءة الملف =====
df = pd.read_csv(csv_path)
frame_per_video = df.groupby('HashedFileName')['Frame'].first().reset_index()
print("عدد الفيديوهات:", frame_per_video.shape[0])

# ===== تجربة الحلقة على 5 فيديوهات بس =====
os.makedirs("extracted_frames_test", exist_ok=True)

for i in range(5):
    name = frame_per_video.iloc[i]['HashedFileName']
    frame_num = int(frame_per_video.iloc[i]['Frame'])
    
    print(f"[{i+1}/5] {name}, فريم {frame_num}")
    
    path = None
    for folder in ["Batch1", "Batch2", "Batch3", "Batch4"]:
        p = os.path.join(base_path, folder, name + ".avi")
        if os.path.exists(p):
            path = p
            break
    
    if path is None:
        print("   مش موجود")
        continue
    
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        cv2.imwrite(f"extracted_frames_test/{name}.png", frame)
        print("   ✅ نجح")
    else:
        print("   ❌ فشل القراءة")

print("\nخلص!")
import time

start_all = time.time()
os.makedirs("extracted_frames", exist_ok=True)
success = 0
failed = []

total = len(frame_per_video)

for i in range(total):
    name = frame_per_video.iloc[i]['HashedFileName']
    frame_num = int(frame_per_video.iloc[i]['Frame'])
    
    path = None
    for folder in ["Batch1", "Batch2", "Batch3", "Batch4"]:
        p = os.path.join(base_path, folder, name + ".avi")
        if os.path.exists(p):
            path = p
            break
    
    if path is None:
        failed.append((name, "مش موجود"))
        continue
    
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        cv2.imwrite(f"extracted_frames/{name}.png", frame)
        success += 1
    else:
        failed.append((name, "فشل القراءة"))
    
    # طباعة تقدم كل 500 فيديو (عشان ما يطول السجل ونضمن إنه شغال)
    if (i+1) % 500 == 0:
        print(f"وصلنا [{i+1}/{total}] — نجح: {success}, فشل: {len(failed)}")

elapsed = time.time() - start_all
print(f"\n✅ خلص!")
print(f"نجح: {success}/{total}")
print(f"فشل: {len(failed)}")
print(f"الوقت الكلي: {elapsed/60:.1f} دقيقة")

# حفظ قائمة الفشل (لو في) للمراجعة
if failed:
    import pandas as pd
    pd.DataFrame(failed, columns=['HashedFileName', 'Reason']).to_csv("extraction_failed.csv", index=False)
    print("تم حفظ قائمة الفشل بملف extraction_failed.csv")