import cv2
import numpy as np
import math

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

    granici = cv2.Canny(maska, 50, 150)

    konturi, _ = cv2.findContours(maska, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print("Намерени контури:", len(konturi))

    if len(konturi) == 0:
        print("Не е намерен знак.")
    else:
        kontur = max(konturi, key=cv2.contourArea)

        plosht = cv2.contourArea(kontur)
        perimetar = cv2.arcLength(kontur, True)
        kraglost = 4 * math.pi * plosht / (perimetar ** 2)
        x, y, w, h = cv2.boundingRect(kontur)

        print("Площ:", round(plosht), "пиксела")
        print("Периметър:", round(perimetar), "пиксела")
        print("Кръглост:", round(kraglost, 2))
        print("Правоъгълник около знака: x =", x, "y =", y,
              "ширина =", w, "височина =", h)

        s_kontur = img.copy()
        cv2.drawContours(s_kontur, [kontur], -1, (0, 255, 0), 3)
        cv2.rectangle(s_kontur, (x, y), (x + w, y + h), (255, 0, 0), 2)

        cv2.imshow("Original", img)
        cv2.imshow("Maska cherveno", maska)
        cv2.imshow("Granici", granici)
        cv2.imshow("Kontur", s_kontur)
        cv2.waitKey(0)
        cv2.destroyAllWindows()