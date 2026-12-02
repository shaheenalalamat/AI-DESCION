import pandas as pd

df = pd.read_csv(r"C:\Users\rahma\OneDrive\Desktop\COR_LVH\EchoNet-LVH\MeasurementsList.csv")

# 1) استبعاد الفيديوهات الفاسدة (column shift)
corrupted = ['0XBD41EBF599F7EE4F', '0X2061669A27571EA3', '0XA26FCACCC289023E']
df_clean = df[~df['HashedFileName'].isin(corrupted)]

# 2) تحديد الفيديوهات الكاملة بس (3 قياسات ED بالضبط)
ed_df = df_clean[df_clean['Calc'].isin(['IVSd', 'LVPWd', 'LVIDd'])]
counts = ed_df.groupby('HashedFileName')['Calc'].nunique()
complete_videos = counts[counts == 3].index.tolist()

print("عدد الفيديوهات الجاهزة للتدريب:", len(complete_videos))  # المتوقع: 11,616

# 3) هاي القائمة (complete_videos) هي يلي رح نستخدمها بخطوة استخراج الفريمات الجاية
final_df = ed_df[ed_df['HashedFileName'].isin(complete_videos)]
print("عدد الصفوف النهائية (3 لكل فيديو):", final_df.shape[0])  # المتوقع: 11,616 × 3 = 34,848
