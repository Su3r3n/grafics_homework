import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Папка для сохранения результатов измерений
output_dir = "measurement_results"
os.makedirs(output_dir, exist_ok=True)

# 1. Загрузка изображения
img_bgr = cv2.imread("img_2.png", cv2.IMREAD_COLOR)

gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

# Бинаризация (отделяем объекты от фона для измерений)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
if np.mean(binary) > 180:  # Если фон светлый, инвертируем маску
    binary = cv2.bitwise_not(binary)

# Находим внешние контуры объектов
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# Фильтруем слишком мелкий шум (оставляем объекты площадью > 100 пикселей)
contours = [c for c in contours if cv2.contourArea(c) > 100]

# Холсты для отдельных видов измерений
vis_area_perim = img_bgr.copy()      # 1. Площадь, периметр и центроид (cv2.moments, contourArea, arcLength)
vis_bboxes = img_bgr.copy()          # 2. Прямая и повернутая габаритные рамки (boundingRect, minAreaRect)
vis_circle_ellipse = img_bgr.copy()  # 3. Описанная окружность и эллипс (minEnclosingCircle, fitEllipse)
vis_hull_shape = img_bgr.copy()      # 4. Выпуклая оболочка, Округлость и Выпуклость (convexHull, Solidity)

print("=" * 85)
print(f"{'ID':<4} | {'Area (px²)':<10} | {'Perim (px)':<10} | {'Centroid (x,y)':<15} | {'Circularity':<11} | {'Solidity':<8} | {'Mean Gray'}")
print("=" * 85)

for idx, cnt in enumerate(contours, start=1):
    # --- А. Базовые измерения: Площадь, Периметр, Моменты и Центр масс ---
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    M = cv2.moments(cnt)
    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
    cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0

    # Коэффициент округлости (Circularity = 4*pi*Area / Perimeter^2, для идеального круга = 1.0)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0

    # Рисуем контур, центроид и подписи площади/периметра
    cv2.drawContours(vis_area_perim, [cnt], -1, (0, 255, 255), 2)
    cv2.circle(vis_area_perim, (cx, cy), 5, (0, 0, 255), -1)
    cv2.putText(vis_area_perim, f"#{idx} A:{int(area)} P:{int(perimeter)}",
                (max(cx - 55, 5), max(cy - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # --- Б. Габаритные прямоугольники (Bounding Box & Rotated Min Area Box) ---
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(vis_bboxes, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Зеленый: прямой прямоугольник

    rot_rect = cv2.minAreaRect(cnt)  # ((cx, cy), (w, h), angle)
    box_pts = np.int32(cv2.boxPoints(rot_rect))
    cv2.drawContours(vis_bboxes, [box_pts], 0, (0, 165, 255), 2)       # Оранжевый: повернутый прямоугольник
    cv2.putText(vis_bboxes, f"{w}x{h}px", (x, max(y - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

    # --- В. Описанная окружность и аппроксимация эллипсом ---
    (circle_x, circle_y), radius = cv2.minEnclosingCircle(cnt)
    cv2.circle(vis_circle_ellipse, (int(circle_x), int(circle_y)), int(radius), (255, 255, 0), 2)
    if len(cnt) >= 5:  # Для построения эллипса нужно минимум 5 точек
        ellipse = cv2.fitEllipse(cnt)
        cv2.ellipse(vis_circle_ellipse, ellipse, (255, 0, 255), 2)
        angle = ellipse[2]
        cv2.putText(vis_circle_ellipse, f"R:{int(radius)} Ang:{int(angle)}deg",
                    (int(circle_x) - 45, int(circle_y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

    # --- Г. Выпуклая оболочка (Convex Hull) и плотность формы (Solidity) ---
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0

    cv2.drawContours(vis_hull_shape, [cnt], -1, (255, 200, 0), 2)
    cv2.drawContours(vis_hull_shape, [hull], -1, (0, 0, 255), 2)  # Красный контур = выпуклая оболочка
    cv2.putText(vis_hull_shape, f"Cir:{circularity:.2f} Sol:{solidity:.2f}",
                (max(cx - 55, 5), cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

    # --- Д. Измерение яркости внутри объекта (cv2.meanStdDev по маске) ---
    obj_mask = np.zeros_like(gray)
    cv2.drawContours(obj_mask, [cnt], -1, 255, -1)
    mean_val, std_val = cv2.meanStdDev(gray, mask=obj_mask)
    mean_gray = float(mean_val[0][0])

    print(f"{idx:<4} | {area:<10.1f} | {perimeter:<10.1f} | ({cx:>3}, {cy:>3})      | "
          f"{circularity:<11.3f} | {solidity:<8.3f} | {mean_gray:.1f}")

print("=" * 85)

# =====================================================================
# Сохранение каждого вида измерений в отдельный файл и вывод на экран
# =====================================================================
results = [
    ("01_original.png", "1. Оригинал", img_bgr, False),
    ("02_binary_mask.png", "2. Бинарная маска объектов", binary, True),
    ("03_area_perimeter_centroid.png", "3. Area, Perimeter & Centroid (Моменты)", vis_area_perim, False),
    ("04_bounding_boxes.png", "4. Bounding Rect & MinAreaRect (Габариты)", vis_bboxes, False),
    ("05_circle_and_ellipse.png", "5. Enclosing Circle & FitEllipse (Радиус и угол)", vis_circle_ellipse, False),
    ("06_convex_hull_solidity.png", "6. Convex Hull, Circularity & Solidity (Форма)", vis_hull_shape, False),
]

plt.figure(figsize=(15, 9))

for i, (filename, title, image, is_gray) in enumerate(results):
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, image)
    print(f"Сохранено: {filepath}")

    plt.subplot(2, 3, i + 1)
    if is_gray:
        plt.imshow(image, cmap="gray")
    else:
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title, fontsize=11)
    plt.axis("off")

plt.tight_layout()

summary_path = os.path.join(output_dir, "00_measurements_comparison.png")
plt.savefig(summary_path, dpi=200)
print(f"Общее сравнение сохранено: {summary_path}")

plt.show()