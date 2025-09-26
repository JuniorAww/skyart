import cv2
import numpy as np

def color_transfer_alpha(source, target):
    # Разделяем альфа-канал, если есть
    if source.shape[2] == 4:
        alpha = source[:, :, 3]
        source_rgb = source[:, :, :3]
    else:
        alpha = None
        source_rgb = source

    if target.shape[2] == 4:
        target_rgb = target[:, :, :3]
    else:
        target_rgb = target

    # LAB
    source_lab = cv2.cvtColor(source_rgb, cv2.COLOR_BGR2LAB).astype("float32")
    target_lab = cv2.cvtColor(target_rgb, cv2.COLOR_BGR2LAB).astype("float32")

    # Средние и std
    (l_mean_src, a_mean_src, b_mean_src), (l_std_src, a_std_src, b_std_src) = cv2.meanStdDev(source_lab)
    (l_mean_tar, a_mean_tar, b_mean_tar), (l_std_tar, a_std_tar, b_std_tar) = cv2.meanStdDev(target_lab)

    # Преобразуем каналы
    l, a, b = cv2.split(source_lab)
    strength = 0.5  # 0 = оригинал, 1 = полностью под целевое
    l = ((l - l_mean_src) * (l_std_tar / l_std_src)) + l_mean_tar
    a = ((a - a_mean_src) * (a_std_tar / a_std_src)) + a_mean_tar
    b = ((b - b_mean_src) * (b_std_tar / b_std_src)) + b_mean_tar

    # смешиваем с оригиналом
    l = l * strength + cv2.split(source_lab)[0] * (1 - strength)
    a = a * strength + cv2.split(source_lab)[1] * (1 - strength)
    b = b * strength + cv2.split(source_lab)[2] * (1 - strength)

    transfer = cv2.merge([l, a, b])
    transfer = np.clip(transfer, 0, 255).astype("uint8")
    transfer_bgr = cv2.cvtColor(transfer, cv2.COLOR_LAB2BGR)

    # Добавляем альфа-канал обратно
    if alpha is not None:
        transfer_bgra = cv2.merge([transfer_bgr[:, :, 0], transfer_bgr[:, :, 1], transfer_bgr[:, :, 2], alpha])
        return transfer_bgra
    else:
        return transfer_bgr

# Загрузка изображений с альфой
source_img = cv2.imread("1.png", cv2.IMREAD_UNCHANGED)
target_img = cv2.imread("2.jpeg", cv2.IMREAD_UNCHANGED)

result = color_transfer_alpha(source_img, target_img)
cv2.imwrite("result.png", result)

