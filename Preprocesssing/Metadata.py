import pandas as pd

df = pd.read_csv(r"C:\Users\rahma\OneDrive\Desktop\COR_LVH\EchoNet-LVH\MeasurementsList.csv")
print(df.shape)
print(df.columns.tolist())


# ===== 1. فحص عام لكل عمود Metadata =====
print("=== Frames ===")
print(df['Frames'].describe())

print("\n=== FPS ===")
print(df['FPS'].describe())
print("FPS ناقصة:", df['FPS'].isnull().sum())

print("\n=== Width ===")
print(df['Width'].describe())
print("قيم Width الفريدة:", df['Width'].unique())

print("\n=== Height ===")
print(df['Height'].describe())

# ===== 2. تحويل الأعمدة لأرقام صح =====
df['Frames_num'] = pd.to_numeric(df['Frames'], errors='coerce')
df['Frame_num'] = pd.to_numeric(df['Frame'], errors='coerce')

# ===== 3. التأكد إنه رقم الفريم المطلوب دايمًا أصغر من إجمالي فريمات
print("\n=== تأكيد: Frame < Frames ===")
invalid = df[df['Frame_num'] >= df['Frames_num']]
print("عدد الصفوف اللي فيها مشكلة:", len(invalid))

# ===== 4. كشف الصفوف الفاسدة (column shift) عبر فحص Width غير المنطقي =====
print("\n=== فحص القيم الغريبة بعمود Width (أصغر من 100) ===")
weird = df[pd.to_numeric(df['Width'], errors='coerce') < 100]
print("عدد الصفوف المشبوهة:", len(weird))
print(weird[['HashedFileName', 'Width', 'Height', 'Frames', 'FPS']])

# ===== 5. فحص وحدة القياس (CalcValue) على البيانات النظيفة فقط =====
clean = df[pd.to_numeric(df['Width'], errors='coerce') >= 100]
print("\n=== توزيع CalcValue حسب نوع القياس (بيانات نظيفة) ===")
print(clean.groupby('Calc')['CalcValue'].describe())
