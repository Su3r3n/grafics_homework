import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def to_uint8(arr: np.ndarray) -> np.ndarray:
    """Нормализует массив в диапазон 0..255 (uint8) без предупреждений типов в PyCharm."""
    dst = np.empty_like(arr, dtype=np.uint8)
    return cv2.normalize(arr, dst, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


# Папка для сохранения всех результатов
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

# 1. Загрузка изображения в оттенках серого
img = cv2.imread('img.png', cv2.IMREAD_GRAYSCALE)

# Если файла нет под рукой, создадим синтетическое тестовое изображение
if img is None:
    img = np.zeros((300, 400), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (180, 180), 200, -1)
    cv2.circle(img, (290, 110), 65, 255, -1)
    cv2.ellipse(img, (200, 240), (120, 35), 10, 0, 360, 150, -1)
    cv2.putText(img, "OpenCV", (80, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 3)

img_float = img.astype(np.float32)

# =====================================================================
# 1. Variance Filter (Фильтр дисперсии в окне 3x3)
# =====================================================================
mean = cv2.blur(img_float, (3, 3))
mean_sq = cv2.blur(np.square(img_float), (3, 3))
variance_filter = np.sqrt(np.maximum(mean_sq - np.square(mean), 0))
variance_edge = to_uint8(variance_filter)

# =====================================================================
# 2. Range Filter (Фильтр размаха: Max - Min в окне 3x3)
# =====================================================================
kernel_3x3 = np.ones((3, 3), dtype=np.uint8)
range_edge = cv2.subtract(cv2.dilate(img, kernel_3x3), cv2.erode(img, kernel_3x3))

# =====================================================================
# 3. Roberts' Filter (Оператор Робертса 2x2)
# =====================================================================
roberts_x = np.array([[1, 0], [0, -1]], dtype=np.float32)
roberts_y = np.array([[0, 1], [-1, 0]], dtype=np.float32)
gx_rob = cv2.filter2D(img_float, cv2.CV_32F, roberts_x)
gy_rob = cv2.filter2D(img_float, cv2.CV_32F, roberts_y)
roberts_mag = cv2.magnitude(gx_rob, gy_rob)
roberts_edge = to_uint8(roberts_mag)

# =====================================================================
# 4. Prewitt's Gradient Filter (Оператор Прюитта 3x3)
# =====================================================================
prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
gx_pre = cv2.filter2D(img_float, cv2.CV_32F, prewitt_x)
gy_pre = cv2.filter2D(img_float, cv2.CV_32F, prewitt_y)
prewitt_mag = cv2.magnitude(gx_pre, gy_pre)
prewitt_edge = to_uint8(prewitt_mag)

# =====================================================================
# 5. Sobel's Gradient Filter & Image Gradients (Оператор Собеля)
# =====================================================================
gx_sob = cv2.Sobel(img_float, cv2.CV_32F, 1, 0, ksize=3)
gy_sob = cv2.Sobel(img_float, cv2.CV_32F, 0, 1, ksize=3)
sobel_mag, sobel_angle = cv2.cartToPolar(gx_sob, gy_sob, angleInDegrees=True)
sobel_edge = to_uint8(sobel_mag)

# =====================================================================
# 6. Kirsch's Template Filter (8 направленных компасных масок Кирша)
# =====================================================================
kirsch_kernels = [
    np.array([[ 5,  5,  5], [-3,  0, -3], [-3, -3, -3]], dtype=np.float32),
    np.array([[ 5,  5, -3], [ 5,  0, -3], [-3, -3, -3]], dtype=np.float32),
    np.array([[ 5, -3, -3], [ 5,  0, -3], [ 5, -3, -3]], dtype=np.float32),
    np.array([[-3, -3, -3], [ 5,  0, -3], [ 5,  5, -3]], dtype=np.float32),
    np.array([[-3, -3, -3], [-3,  0, -3], [ 5,  5,  5]], dtype=np.float32),
    np.array([[-3, -3, -3], [-3,  0,  5], [-3,  5,  5]], dtype=np.float32),
    np.array([[-3, -3,  5], [-3,  0,  5], [-3, -3,  5]], dtype=np.float32),
    np.array([[-3,  5,  5], [-3,  0,  5], [-3, -3, -3]], dtype=np.float32)
]
kirsch_responses = [cv2.filter2D(img_float, cv2.CV_32F, k) for k in kirsch_kernels]
kirsch_max = np.max(kirsch_responses, axis=0)
kirsch_edge = to_uint8(kirsch_max)

# =====================================================================
# 7. Gradient + Gaussian Filter, thinned using Canny's method
# =====================================================================
gaussian_blurred = cv2.GaussianBlur(img, (5, 5), sigmaX=1.4)

gx_gauss = cv2.Sobel(gaussian_blurred, cv2.CV_32F, 1, 0, ksize=3)
gy_gauss = cv2.Sobel(gaussian_blurred, cv2.CV_32F, 0, 1, ksize=3)
gauss_grad_mag = cv2.magnitude(gx_gauss, gy_gauss)
gauss_grad_edge = to_uint8(gauss_grad_mag)

canny_edge = cv2.Canny(gaussian_blurred, threshold1=50, threshold2=150)

# =====================================================================
# Сохранение каждого фильтра в отдельный файл и вывод на экран
# =====================================================================
results = [
    ("01_original.png", "1. Оригинал", img),
    ("02_variance_filter.png", "2. Variance Filter (cv2.blur)", variance_edge),
    ("03_range_filter.png", "3. Range Filter (dilate - erode)", range_edge),
    ("04_roberts_filter.png", "4. Roberts' Filter (cv2.filter2D)", roberts_edge),
    ("05_prewitt_filter.png", "5. Prewitt's Filter (cv2.filter2D)", prewitt_edge),
    ("06_sobel_gradient.png", "6. Sobel's Gradient (cv2.Sobel)", sobel_edge),
    ("07_kirsch_filter.png", "7. Kirsch's Template Filter (8 масок)", kirsch_edge),
    ("08_gaussian_gradient.png", "8. Gaussian + Gradient", gauss_grad_edge),
    ("09_canny_thinning.png", "9. Canny Thinning (cv2.Canny)", canny_edge),
]

plt.figure(figsize=(15, 12))

for i, (filename, title, image) in enumerate(results):
    # Сохраняем отдельный файл
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, image)
    print(f"Сохранено: {filepath}")

    # Добавляем на общую сетку
    plt.subplot(3, 3, i + 1)
    plt.imshow(image, cmap='gray')
    plt.title(title, fontsize=11)
    plt.axis('off')

plt.tight_layout()

# Сохраняем общую сводную картинку со всеми 9 фильтрами
summary_path = os.path.join(output_dir, "00_all_filters_comparison.png")
plt.savefig(summary_path, dpi=200)
print(f"Общее сравнение сохранено: {summary_path}")

plt.show()