import cv2
import numpy as np

def detect_sky_color(hsv_image):
    height = hsv_image.shape[0]
    upper_half_image = hsv_image[:height // 2, :]

    blue_lower = np.array([46, 17, 148], np.uint8)
    blue_upper = np.array([154, 185, 249], np.uint8)
    orange_lower = np.array([10, 100, 100], np.uint8)
    orange_upper = np.array([25, 183, 254], np.uint8)
    pale_lower = np.array([0, 0, 129], np.uint8)
    pale_upper = np.array([171, 64, 225], np.uint8)

    blue_mask = cv2.inRange(upper_half_image, blue_lower, blue_upper)
    orange_mask = cv2.inRange(upper_half_image, orange_lower, orange_upper)
    pale_mask = cv2.inRange(upper_half_image, pale_lower, pale_upper)

    blue_percentage = np.sum(blue_mask > 0) / (upper_half_image.shape[0] * upper_half_image.shape[1]) * 100
    orange_percentage = np.sum(orange_mask > 0) / (upper_half_image.shape[0] * upper_half_image.shape[1]) * 100
    pale_percentage = np.sum(pale_mask > 0) / (upper_half_image.shape[0] * upper_half_image.shape[1]) * 100

    max_color = max(blue_percentage, orange_percentage, pale_percentage)
    if max_color == blue_percentage:
        return blue_lower, blue_upper
    elif max_color == orange_percentage:
        return orange_lower, orange_upper
    else:
        return pale_lower, pale_upper

def sky_segmentation(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть файл {image_path}")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv_lower, hsv_upper = detect_sky_color(hsv)

    mask_initial = cv2.inRange(hsv, hsv_lower, hsv_upper)

    kernel = np.ones((3, 3), np.uint8)
    mask_fine_tuned = cv2.erode(mask_initial, kernel, iterations=1)
    mask_fine_tuned = cv2.dilate(mask_fine_tuned, kernel, iterations=1)

    num_labels, labels_im = cv2.connectedComponents(mask_fine_tuned)

    sizes = np.bincount(labels_im.flatten())
    sizes[0] = 0
    max_label = np.argmax(sizes)

    sky_mask = np.zeros_like(mask_fine_tuned)
    sky_mask[labels_im == max_label] = 255

    return image, sky_mask

if __name__ == "__main__":
    path = input("Введите путь к изображению: ")
    original, mask = sky_segmentation(path)

    cv2.imshow("Original", original)
    cv2.imshow("Sky Mask", mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
