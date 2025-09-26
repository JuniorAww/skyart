import cv2
import numpy as np

# загружаем панораму
img = cv2.imread("pano.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# используем Canny для поиска границ
edges = cv2.Canny(gray, 50, 150, apertureSize=3)

# используем HoughLines для поиска линии горизонта
lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=200)

# выбираем линию, наиболее горизонтальную
best_line = None
min_angle = 90
for rho, theta in lines[:,0]:
    angle = abs(np.rad2deg(theta) - 90)
    if angle < min_angle:
        min_angle = angle
        best_line = (rho, theta)

rho, theta = best_line
roll = theta - np.pi/2  # roll = отклонение линии от горизонтали

# pitch можно взять как смещение линии от центра изображения
h, w = img.shape[:2]
y_center = h / 2
# y = (rho - x*cos(theta))/sin(theta)
pitch = (rho - w * np.cos(theta)/2) / np.sin(theta)
print(roll, pitch)
