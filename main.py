import cv2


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

    cv2.imshow("Original", img)
    cv2.waitKey(0)          # чака да натиснеш клавиш
    cv2.destroyAllWindows()