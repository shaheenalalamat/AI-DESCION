import cv2
import os

def adjust_brightness_contrast(image, brightness=0, contrast=1.0):
    """
    brightness: من -50 لـ+50 (سالب = أغمق، موجب = أفتح)
    contrast: من 0.8 لـ1.3
    """
    return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)

# ===== مسار ثابت لكل شي =====
base_path = r"C:\Users\rahma\OneDrive\Desktop\COR_LVH"
resized_folder = os.path.join(base_path, "resized_frames")

# ===== اختبار الدالة على صورة حقيقية =====
first_image_name = os.listdir(resized_folder)[0]
sample_img_path = os.path.join(resized_folder, first_image_name)

img = cv2.imread(sample_img_path)
bright = adjust_brightness_contrast(img, brightness=30, contrast=1.0)
dark = adjust_brightness_contrast(img, brightness=-30, contrast=1.0)

cv2.imwrite(os.path.join(base_path, "test_original.png"), img)
cv2.imwrite(os.path.join(base_path, "test_bright.png"), bright)
cv2.imwrite(os.path.join(base_path, "test_dark.png"), dark)

print("تم حفظ 3 صور للمقارنة بنجاح، بمجلد:", base_path)
print("اسم الصورة المستخدمة:", first_image_name)