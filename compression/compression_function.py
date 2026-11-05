import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Папка для сохранения сжатых файлов
output_dir = "compression_results"
os.makedirs(output_dir, exist_ok=True)

# 1. Загрузка изображения
img_bgr = cv2.imread("img_2.png", cv2.IMREAD_COLOR)

# Если файла 'img.png' нет рядом со скриптом, создаем тестовую картинку
if img_bgr is None:
    print("Файл 'img.png' не найден, создаю тестовое изображение...")
    img_bgr = np.zeros((320, 440, 3), dtype=np.uint8)
    cv2.circle(img_bgr, (120, 120), 65, (40, 50, 220), -1)
    cv2.rectangle(img_bgr, (240, 50), (400, 180), (50, 200, 70), -1)
    cv2.ellipse(img_bgr, (220, 250), (140, 40), 5, 0, 360, (220, 140, 40), -1)
    cv2.putText(img_bgr, "OpenCV", (110, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

# =====================================================================
# Сохраняем одну и ту же картинку с разными алгоритмами и степенями сжатия
# =====================================================================

# 1. BMP — вообще без сжатия (чистый исходный размер файла)
path_bmp = os.path.join(output_dir, "01_uncompressed.bmp")
cv2.imwrite(path_bmp, img_bgr)
img_bmp = cv2.imread(path_bmp)
size_bmp = os.path.getsize(path_bmp)

# 2. PNG — сжатие БЕЗ потерь (Lossless, уровень сжатия 9 из 9)
path_png = os.path.join(output_dir, "02_lossless_png9.png")
cv2.imwrite(path_png, img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 9])
img_png = cv2.imread(path_png)
size_png = os.path.getsize(path_png)

# 3. JPEG (Качество 80%) — стандартное сжатие с малыми потерями
path_jpg80 = os.path.join(output_dir, "03_jpeg_quality_80.jpg")
cv2.imwrite(path_jpg80, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
img_jpg80 = cv2.imread(path_jpg80)
size_jpg80 = os.path.getsize(path_jpg80)

# 4. JPEG (Качество 5%) — экстремальное сжатие (хорошо видны квадраты 8x8)
path_jpg5 = os.path.join(output_dir, "04_jpeg_quality_05.jpg")
cv2.imwrite(path_jpg5, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 5])
img_jpg5 = cv2.imread(path_jpg5)
size_jpg5 = os.path.getsize(path_jpg5)

# 5. Пирамидальное сжатие разрешения (cv2.pyrDown — уменьшаем в 4 раза и возвращаем размер)
pyr_small = cv2.pyrDown(cv2.pyrDown(img_bgr))
path_pyr = os.path.join(output_dir, "05_pyramid_downsampled.jpg")
cv2.imwrite(path_pyr, pyr_small, [cv2.IMWRITE_JPEG_QUALITY, 80])
size_pyr = os.path.getsize(path_pyr)
img_pyr = cv2.resize(pyr_small, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

# 6. Карта потерь (разница между оригиналом и экстремальным JPEG x10 яркости)
diff_error = cv2.absdiff(img_bgr, img_jpg5)
diff_amplified = cv2.multiply(diff_error, 10)  # Усиливаем в 10 раз, чтобы было ярко видно потери
path_diff = os.path.join(output_dir, "06_compression_error_map.png")
cv2.imwrite(path_diff, diff_amplified)

# =====================================================================
# Вывод таблицы размеров и коэффициентов сжатия в консоль + график
# =====================================================================
items = [
    ("1. Без сжатия (BMP)", img_bmp, size_bmp),
    ("2. PNG Lossless (Без потерь)", img_png, size_png),
    ("3. JPEG Качество 80%", img_jpg80, size_jpg80),
    ("4. JPEG Сильное сжатие (5%)", img_jpg5, size_jpg5),
    ("5. Pyramid Downsample (cv2.pyrDown)", img_pyr, size_pyr),
    ("6. Карта потерь (Артефакты JPEG x10)", diff_amplified, size_jpg5),
]

print("=" * 75)
print(f"{'Метод сжатия':<36} | {'Размер файла':<14} | {'Во сколько раз сжато'}")
print("=" * 75)

plt.figure(figsize=(15, 9))

for i, (title, image, fsize) in enumerate(items):
    kb = fsize / 1024.0
    ratio = size_bmp / max(fsize, 1)
    print(f"{title:<36} | {kb:>9.1f} KB   | {ratio:>6.1f}x")

    plt.subplot(2, 3, i + 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if i < 5:
        plt.title(f"{title}\nВес: {kb:.1f} KB (Сжатие: {ratio:.1f}x)", fontsize=10)
    else:
        plt.title(f"{title}\n(Визуализация потерянных деталей)", fontsize=10)
    plt.axis("off")

print("=" * 75)

plt.tight_layout()
summary_path = os.path.join(output_dir, "00_compression_comparison.png")
plt.savefig(summary_path, dpi=200)
print(f"Готово! Все файлы сохранены в папку: {os.path.abspath(output_dir)}")

plt.show()