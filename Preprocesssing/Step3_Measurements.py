import pandas as pd

df = pd.read_csv(r"C:\Users\rahma\OneDrive\Desktop\COR_LVH\EchoNet-LVH\MeasurementsList.csv")

# استبعاد الفيديوهات الفاسدة الثلاثة
excluded = ['0XBD41EBF599F7EE4F', '0X2061669A27571EA3', '0XA26FCACCC289023E']
df_clean = df[~df['HashedFileName'].isin(excluded)]

# فلترة على قياسات ED بس
ed_df = df_clean[df_clean['Calc'].isin(['IVSd', 'LVPWd', 'LVIDd'])]

# كم قياس عند كل فيديو؟ (المتوقع: 3 بالضبط)
counts = ed_df.groupby('HashedFileName')['Calc'].nunique()
print("توزيع عدد أنواع القياسات لكل فيديو:")
print(counts.value_counts())

print("\nعدد الفيديوهات الناقصة (أقل من 3 قياسات):", (counts < 3).sum())
print("عدد الفيديوهات الكاملة (3 قياسات بالضبط):", (counts == 3).sum())

