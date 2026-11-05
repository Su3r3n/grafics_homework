import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def kmeans_segment(image_bgr: np.ndarray, k: int) -> np.ndarray:
    """Сегментация изображения методом K-Means (cv2.kmeans) на K кластеров."""
    # Преобразуем изображение (H, W, 3) в двумерный список пикселей (N, 3) типа float32
    pixels = image_bgr.reshape((-1, 3)).astype(np.float32)

    # Критерий остановки: максимум 100 итераций или точность 0.2
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    best_labels = np.empty((pixels.shape[0], 1), dtype=np.int32)

    # Запуск K-Means с инициализацией K-Means++
    _, labels, centers = cv2.kmeans(
        pixels, k, best_labels, criteria, 10, cv2.KMEANS_PP_CENTERS
    )

    # Переводим центры кластеров обратно в uint8 и закрашиваем каждый пиксель цветом его центра
    centers_uint8 = np.uint8(centers)
    segmented_flat = centers_uint8[labels.flatten()]
    return segmented_flat.reshape(image_bgr.shape)


def watershed_segment(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Сегментация методом Водораздела / Водопада (cv2.watershed).
    Возвращает:
      1) Карту расстояний (рельеф / маркеры),
      2) Раскрашенные сегменты (области),
      3) Исходное изображение с красными границами водораздела.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Бинаризация методом Оцу (отделяем объекты от фона)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Если фон оказался темнее объектов и инверсия закрасила почти всё, берем обычный порог Оцу
    if np.mean(thresh) > 180:
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. Удаление мелкого шума морфологическим открытием
    kernel = np.ones((3, 3), dtype=np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # 3. Определяем гарантированный фон (расширяем области объектов)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # 4. Определяем гарантированный передний план (центры объектов через Distance Transform)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    dist_vis = np.empty_like(dist_transform, dtype=np.uint8)
    cv2.normalize(dist_transform, dist_vis, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    _, sure_fg = cv2.threshold(dist_transform, 0.4 * float(dist_transform.max()), 255, 0)
    sure_fg = np.uint8(sure_fg)

    # 5. Неизвестная область (граница между фоном и центрами объектов)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 6. Разметка маркеров связных компонент
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1          # Чтобы фон был 1, а не 0
    markers[unknown == 255] = 0    # Неизвестную область помечаем 0 для заполнения водоразделом

    # 7. Применяем алгоритм Водораздела (Watershed / Waterfall)
    markers = cv2.watershed(image_bgr, markers)

    # Создаём раскрашенную карту сегментов
    rng = np.random.default_rng(42)
    num_labels = int(markers.max()) + 2
    palette = rng.integers(40, 255, size=(num_labels, 3), dtype=np.uint8)
    palette[1] = [30, 30, 30]  # Фон делаем тёмно-серым

    colored_segments = np.zeros_like(image_bgr)
    for label_id in range(1, int(markers.max()) + 1):
        colored_segments[markers == label_id] = palette[label_id]
    # Границы водораздела (markers == -1) выделяем белым на карте сегментов
    colored_segments[markers == -1] = [255, 255, 255]

    # Изображение с наложенными ярко-красными границами поверх оригинала (в BGR красный = [0, 0, 255])
    boundaries_img = image_bgr.copy()
    boundaries_img[markers == -1] = [0, 0, 255]

    return dist_vis, colored_segments, boundaries_img


# =====================================================================
# Основной блок: загрузка, обработка и сохранение каждого результата
# =====================================================================
output_dir = "segmentation_results"
os.makedirs(output_dir, exist_ok=True)

# Загружаем цветное изображение
img_bgr = cv2.imread("img_2.png", cv2.IMREAD_COLOR)

# Если файла 'img_2.png' нет, создаём наглядное цветное тестовое изображение с фигурами
if img_bgr is None:
    img_bgr = np.full((320, 420, 3), 25, dtype=np.uint8)
    cv2.circle(img_bgr, (110, 110), 65, (60, 180, 75), -1)     # Зеленый круг
    cv2.circle(img_bgr, (200, 120), 60, (230, 130, 50), -1)    # Синий круг (пересекающийся)
    cv2.rectangle(img_bgr, (270, 55), (385, 175), (45, 130, 245), -1)  # Оранжевый квадрат
    cv2.ellipse(img_bgr, (210, 250), (140, 40), 5, 0, 360, (180, 70, 210), -1)  # Фиолетовый эллипс

# 1. Сегментация K-Means (K = 3 и K = 5 кластеров)
kmeans_k3 = kmeans_segment(img_bgr, k=3)
kmeans_k5 = kmeans_segment(img_bgr, k=5)

# 2. Сегментация Водоразделом / Водопадом (Watershed / Waterfall)
dist_map, watershed_regions, watershed_boundaries = watershed_segment(img_bgr)

# Список всех результатов для сохранения в отдельные файлы и вывода на экран
results = [
    ("01_original.png", "1. Оригинал", img_bgr, False),
    ("02_kmeans_k3.png", "2. K-Means Clustering (K = 3)", kmeans_k3, False),
    ("03_kmeans_k5.png", "3. K-Means Clustering (K = 5)", kmeans_k5, False),
    ("04_watershed_distance_map.png", "4. Топографический рельеф (Distance Map)", dist_map, True),
    ("05_watershed_segments.png", "5. Waterfall / Watershed (Сегменты)", watershed_regions, False),
    ("06_watershed_boundaries.png", "6. Waterfall / Watershed (Границы)", watershed_boundaries, False),
]

plt.figure(figsize=(15, 9))

for i, (filename, title, image, is_gray) in enumerate(results):
    # Сохраняем каждый результат в отдельный файл
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, image)
    print(f"Сохранено: {filepath}")

    # Отображаем на общей сетке (для Matplotlib переводим BGR -> RGB)
    plt.subplot(2, 3, i + 1)
    if is_gray:
        plt.imshow(image, cmap="magma")
    else:
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title, fontsize=11)
    plt.axis("off")

plt.tight_layout()

# Сохраняем общую сводную картинку сравнения
summary_path = os.path.join(output_dir, "00_segmentation_comparison.png")
plt.savefig(summary_path, dpi=200)
print(f"Общее сравнение сохранено: {summary_path}")

plt.show()