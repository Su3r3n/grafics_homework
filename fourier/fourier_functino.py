import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def to_uint8(arr: np.ndarray) -> np.ndarray:
    """Нормализует массив в диапазон 0..255 (uint8) без предупреждений типов в PyCharm."""
    dst = np.empty_like(arr, dtype=np.uint8)
    return cv2.normalize(arr, dst, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


def apply_frequency_filter(dft_shifted: np.ndarray, mask_2d: np.ndarray) -> np.ndarray:
    """
    Умножает 2-канальный спектр Фурье (Re, Im) на частотную маску
    и выполняет Обратное Преобразование Фурье (cv2.idft).
    """
    # Дублируем 2D маску на оба канала (действительную Re и мнимую Im части)
    mask_complex = np.repeat(mask_2d[:, :, np.newaxis], 2, axis=2).astype(np.float32)

    # Применяем частотный фильтр в спектре Фурье
    filtered_shift = dft_shifted * mask_complex

    # Возвращаем нулевую частоту из центра обратно в угол (ifftshift)
    f_ishift = np.fft.ifftshift(filtered_shift)

    # Обратное дискретное преобразование Фурье через OpenCV (cv2.idft)
    img_back = cv2.idft(f_ishift)

    # Вычисляем итоговую яркость пикселей из Re и Im каналов
    img_restored = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])
    return to_uint8(img_restored)


# =====================================================================
# Основной блок: загрузка, преобразование Фурье и сохранение результатов
# =====================================================================
output_dir = "fourier_results"
os.makedirs(output_dir, exist_ok=True)

# 1. Загрузка изображения в оттенках серого
img = cv2.imread("img_2.png", cv2.IMREAD_GRAYSCALE)

img_float = img.astype(np.float32)

# =====================================================================
# 1. Прямое преобразование Фурье (cv2.dft) -> Амплитудный и Фазовый спектры
# =====================================================================
dft = cv2.dft(img_float, flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)  # Центрируем низкие частоты в середину

# Амплитудный спектр в логарифмическом масштабе: log(1 + |F(u,v)|)
magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
magnitude_log = 20.0 * np.log(magnitude + 1.0)
magnitude_spectrum = to_uint8(magnitude_log)

# Фазовый спектр: arg(F(u,v)) через cv2.phase
phase = cv2.phase(dft_shift[:, :, 0], dft_shift[:, :, 1])
phase_spectrum = to_uint8(phase)

# =====================================================================
# 2. Частотная фильтрация в области Фурье + Обратное Фурье (cv2.idft)
# =====================================================================
rows, cols = img.shape
crow, ccol = rows // 2, cols // 2
y, x = np.ogrid[:rows, :cols]
dist_from_center = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)

# А) Low-Pass Filter (ФНЧ — фильтр нижних частот): оставляет только круг в центре (размывает детали/шум)
r_low = 30
mask_lpf = (dist_from_center <= r_low).astype(np.float32)
img_lpf = apply_frequency_filter(dft_shift, mask_lpf)

# Б) High-Pass Filter (ФВЧ — фильтр верхних частот): закрывает центр, оставляет края спектра (выделяет контуры!)
r_high = 20
mask_hpf = (dist_from_center > r_high).astype(np.float32)
img_hpf = apply_frequency_filter(dft_shift, mask_hpf)

# В) Band-Pass Filter (Полосовой фильтр — пропускает только кольцо средних частот)
mask_bpf = ((dist_from_center >= 12) & (dist_from_center <= 55)).astype(np.float32)
img_bpf = apply_frequency_filter(dft_shift, mask_bpf)

# =====================================================================
# Сохранение каждого результата в отдельный файл и вывод на экран
# =====================================================================
results = [
    ("01_original.png", "1. Оригинал", img),
    ("02_magnitude_spectrum.png", "2. Амплитудный спектр Фурье (cv2.dft)", magnitude_spectrum),
    ("03_phase_spectrum.png", "3. Фазовый спектр Фурье (cv2.phase)", phase_spectrum),
    ("04_low_pass_idft.png", "4. Низкие частоты — ФНЧ (cv2.idft)", img_lpf),
    ("05_high_pass_idft.png", "5. Высокие частоты — Границы ФВЧ (cv2.idft)", img_hpf),
    ("06_band_pass_idft.png", "6. Полосовой фильтр — Кольцо частот (BPF)", img_bpf),
]

plt.figure(figsize=(15, 9))

for i, (filename, title, image) in enumerate(results):
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, image)
    print(f"Сохранено: {filepath}")

    plt.subplot(2, 3, i + 1)
    plt.imshow(image, cmap="gray")
    plt.title(title, fontsize=11)
    plt.axis("off")

plt.tight_layout()

summary_path = os.path.join(output_dir, "00_fourier_comparison.png")
plt.savefig(summary_path, dpi=200)
print(f"Общее сравнение сохранено в: {summary_path}")

plt.show()