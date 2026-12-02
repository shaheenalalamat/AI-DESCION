import pandas as pd

df = pd.read_csv(r"C:\Users\rahma\OneDrive\Desktop\COR_LVH\EchoNet-LVH\MeasurementsList.csv")

# ===== 1) استبعاد الفيديوهات الفاسدة (column shift / PHI) =====
corrupted = ['0XBD41EBF599F7EE4F', '0X2061669A27571EA3', '0XA26FCACCC289023E']
df_clean = df[~df['HashedFileName'].isin(corrupted)]

# ===== 2) فلترة على قياسات End-Diastole فقط =====
ed_df = df_clean[df_clean['Calc'].isin(['IVSd', 'LVPWd', 'LVIDd'])]

# ===== 3) الاحتفاظ بس بالفيديوهات يلي فيها 3 أنواع قياسات كاملة =====
counts = ed_df.groupby('HashedFileName')['Calc'].nunique()
complete_videos = counts[counts == 3].index.tolist()
final_df = ed_df[ed_df['HashedFileName'].isin(complete_videos)].copy()
print("خطوة 3أ - فيديوهات فيها 3 قياسات كاملة:", len(complete_videos))  # المتوقع: 11,616

# ===== 4) لكل فيديو، اختيار أصغر رقم فريم (معيار "أول فريم") =====
min_frame_per_video = final_df.groupby('HashedFileName')['Frame'].min().reset_index()
min_frame_per_video.columns = ['HashedFileName', 'ChosenFrame']
merged = final_df.merge(min_frame_per_video, on='HashedFileName')
final_selected = merged[merged['Frame'] == merged['ChosenFrame']]

# ===== 5) التأكد إنه الثلاث قياسات موجودة فعليًا على الفريم المختار =====
check = final_selected.groupby('HashedFileName')['Calc'].nunique()
fully_ready = check[check == 3].index.tolist()
not_ready = check[check < 3].index.tolist()

print("خطوة 3ب - فيديوهات جاهزة تمامًا (3 قياسات على نفس الفريم المختار):", len(fully_ready))  # 11,578
print("خطوة 3ج - فيديوهات فيها مشكلة توافق الفريم (تُستبعد):", len(not_ready))  # 38

# ===== 6) القائمة النهائية النظيفة الجاهزة للـFrame Extraction =====
final_clean_df = final_selected[final_selected['HashedFileName'].isin(fully_ready)]
print("\n✅ العدد النهائي الجاهز للتدريب:", final_clean_df['HashedFileName'].nunique())
print("✅ عدد الصفوف النهائية (3 لكل فيديو):", final_clean_df.shape[0])

# حفظ القائمة النهائية كملف جاهز للخطوة الجاية (Frame Extraction)
final_clean_df.to_csv("FinalCleanMeasurements.csv", index=False)
print("\nتم حفظ الملف النهائي: FinalCleanMeasurements.csv")
