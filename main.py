import cv2
import numpy as np

img = cv2.imread("snimki/stop.jpg")

if img is None:
    print("Грешка: снимката не е намерена!")
else:
    visochina, shirochina, kanali = img.shape
    print("Снимката е заредена.")
    print("Размер:", shirochina, "x", visochina, "пиксела")
    print("Брой цветови канали:", kanali)

    mashtab = 400 / max(visochina, shirochina)
    img = cv2.resize(img, None, fx=mashtab, fy=mashtab)
    print("Нов размер:", img.shape[1], "x", img.shape[0], "пиксела")

    razmazana = cv2.GaussianBlur(img, (5, 5), 0)

    hsv = cv2.cvtColor(razmazana, cv2.COLOR_BGR2HSV)

    cherveno1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255]))
    cherveno2 = cv2.inRange(hsv, np.array([160, 70, 50]), np.array([179, 255, 255]))
    maska = cherveno1 | cherveno2

    yadro = np.ones((5, 5), np.uint8)
    maska = cv2.morphologyEx(maska, cv2.MORPH_OPEN, yadro)   # маха малки точки
    maska = cv2.morphologyEx(maska, cv2.MORPH_CLOSE, yadro)  # запълва малки дупки

    vsichki = maska.shape[0] * maska.shape[1]
    procent = cv2.countNonZero(maska) / vsichki * 100
    print("Червени пиксели:", round(procent, 1), "%")

    cv2.imshow("Original", img)
    cv2.imshow("Maska cherveno", maska)
    cv2.waitKey(0)          # чака да натиснеш клавиш
    cv2.destroyAllWindows()