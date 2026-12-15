import os
import glob
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPKA_SNIMKI = "snimki"
PAPKA_REZULTATI = "rezultati"

CVETOVE = {
    "cherven": [(10, 160), (6, 165), (3, 168), (0, 172)],
    "sin": [(95, 130, 90), (98, 128, 120), (100, 125, 150)],
    "zhalt": [(15, 35)],
}
CVETOVE_BG = {"cherven": "червен", "sin": "син", "zhalt": "жълт"}
FORMI_BG = {
    "triagalnik_gore": "триъгълник с връх нагоре",
    "triagalnik_dolu": "триъгълник с връх надолу",
    "osmoagalnik": "осмоъгълник",
    "krag": "кръг",
    "romb": "ромб",
    "kvadrat": "квадрат",
    "neizvestna": "неизвестна",
}

def napravi_maska(hsv, cvqt, interval):
    H, S, V = cv2.split(hsv)
    if cvqt == "cherven":
        do, ot = interval
        maska = ((H <= do) | (H >= ot)) & (S >= 30) & (V >= 40)
    elif cvqt == "sin":
        maska = (H >= interval[0]) & (H <= interval[1]) & (S >= interval[2]) & (V >= 40)
    else:  
        maska = (H >= interval[0]) & (H <= interval[1]) & (S >= 80) & (V >= 80)
    maska = maska.astype(np.uint8) * 255

    yadro = np.ones((5, 5), np.uint8)
    maska = cv2.morphologyEx(maska, cv2.MORPH_OPEN, yadro)   
    maska = cv2.morphologyEx(maska, cv2.MORPH_CLOSE, yadro)  
    return maska


def izberi_znak(maska):
    visochina, shirochina = maska.shape
    konturi, _ = cv2.findContours(maska, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    konturi = [k for k in konturi if cv2.contourArea(k) > 0.01 * visochina * shirochina]
    if not konturi:
        return None

    nai_golqm = max(cv2.contourArea(k) for k in konturi)
    izbrani = []
    for k in konturi:
        M = cv2.moments(k)
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        v_sredata = abs(cx - shirochina / 2) < 0.3 * shirochina and \
                    abs(cy - visochina / 2) < 0.3 * visochina
        if v_sredata and cv2.contourArea(k) > 0.1 * nai_golqm:
            izbrani.append(k)
    if not izbrani:
        return None

    return cv2.convexHull(np.vstack(izbrani))


def dokosva_ruba(kontur, razmer):
    visochina, shirochina = razmer
    x, y, w, h = cv2.boundingRect(kontur)
    return (x <= 3) + (y <= 3) + (x + w >= shirochina - 3) + (y + h >= visochina - 3)


def nameri_znak(hsv):
    nai_dobri = []  
    for cvqt, intervali in CVETOVE.items():
        nai_dobar = None
        for interval in intervali:
            maska = napravi_maska(hsv, cvqt, interval)
            kontur = izberi_znak(maska)
            if kontur is None:
                continue
            plosht = cv2.contourArea(kontur)
            if plosht < 0.1 * maska.size:  
                continue
            dokosva = dokosva_ruba(kontur, maska.shape)
            vatre_v_znaka = np.zeros(maska.shape, np.uint8)
            cv2.drawContours(vatre_v_znaka, [kontur], -1, 255, -1)
            shum = cv2.countNonZero(maska & cv2.bitwise_not(vatre_v_znaka)) / maska.size
            ocenka = (-dokosva, -int(shum / 0.05), plosht)
            if nai_dobar is None or ocenka > nai_dobar["ocenka"]:
                nai_dobar = {"ocenka": ocenka, "cvqt": cvqt, "maska": maska,
                             "kontur": kontur, "plosht": plosht, "dokosva": dokosva}
            if dokosva <= 1 and shum < 0.05:
                break
        if nai_dobar:
            nai_dobri.append(nai_dobar)

    if not nai_dobri:
        return None
    dobri = [z for z in nai_dobri if z["dokosva"] <= 1]
    if dobri:
        return max(dobri, key=lambda z: z["plosht"])
    return max(nai_dobri, key=lambda z: z["ocenka"])


def opisanie_na_kontura(kontur):
    plosht = cv2.contourArea(kontur)
    perimetar = cv2.arcLength(kontur, True)
    return {
        "plosht": plosht,
        "perimetar": perimetar,
        "kraglost": 4 * math.pi * plosht / (perimetar ** 2),
        "pravoagalnik": cv2.boundingRect(kontur),
    }

def opredeli_forma(kontur, opisanie):
    plosht = opisanie["plosht"]
    perimetar = opisanie["perimetar"]

    _, triagalnik = cv2.minEnclosingTriangle(kontur.astype(np.float32))
    if plosht / cv2.contourArea(triagalnik) > 0.75:
        x, y, w, h = opisanie["pravoagalnik"]
        centar_y = y + h / 2
        tochki = triagalnik.reshape(-1, 2)
        vrahove_gore = sum(1 for t in tochki if t[1] < centar_y)
        return ("triagalnik_gore" if vrahove_gore == 1 else "triagalnik_dolu"), 3

    vrahove = len(cv2.approxPolyDP(kontur, 0.04 * perimetar, True))
    if vrahove == 4 and opisanie["kraglost"] < 0.85:
        (_, _), (_, _), ygal = cv2.minAreaRect(kontur)
        if 25 < ygal % 90 < 65:
            return "romb", 4
        return "kvadrat", 4

    if opisanie["kraglost"] > 0.8:
        fini_vrahove = len(cv2.approxPolyDP(kontur, 0.01 * perimetar, True))
        if 7 <= fini_vrahove <= 9:
            return "osmoagalnik", fini_vrahove
        return "krag", fini_vrahove
    return "neizvestna", vrahove

def analiz_vatreshnost(hsv, kontur, maska_cvqt):
    cqla = np.zeros(hsv.shape[:2], np.uint8)
    cv2.drawContours(cqla, [kontur], -1, 255, -1)
    x, y, w, h = cv2.boundingRect(kontur)
    ramka = max(3, int(0.15 * min(w, h)))
    vatre = cv2.erode(cqla, np.ones((3, 3), np.uint8), iterations=ramka)
    obshto = cv2.countNonZero(vatre)
    if obshto == 0:
        return None, vatre

    H, S, V = cv2.split(hsv)
    sredna_qrkost = np.median(V[vatre > 0])
    bqlo = ((S < 80) & (V > 0.8 * sredna_qrkost) & (V > 90)).astype(np.uint8) * 255
    tamno = ((V < 0.55 * sredna_qrkost) | (V < 50)).astype(np.uint8) * 255
    tamno = cv2.bitwise_and(tamno, cv2.bitwise_not(maska_cvqt))

    def chast(m):
        return cv2.countNonZero(cv2.bitwise_and(m, vatre)) / obshto

    def petna(m):
        sim = cv2.bitwise_and(m, vatre)
        n, _, stats, _ = cv2.connectedComponentsWithStats(sim)
        return [stats[i] for i in range(1, n) if stats[i][4] > 0.015 * obshto]

    info = {
        "bqlo": chast(bqlo),
        "tamno": chast(tamno),
        "cvqt_na_znaka": chast(maska_cvqt),
        "tamni_simvoli": petna(tamno),
        "beli_simvoli": petna(bqlo),
    }

    info["bqla_lenta"] = any(s[2] > 2.0 * s[3] and s[2] > 0.4 * w
                             for s in info["beli_simvoli"])

    tamni = info["tamni_simvoli"]
    info["cifri"] = False
    if 2 <= len(tamni) <= 4:
        visochini = [s[3] for s in tamni]
        centrove_y = [s[1] + s[3] / 2 for s in tamni]
        if max(visochini) < 1.6 * min(visochini) and \
                max(centrove_y) - min(centrove_y) < 0.4 * max(visochini):
            info["cifri"] = True
    return info, vatre



SHABLON_VISOCHINA, SHABLON_SHIROCHINA = 32, 24

SHRIFTOVE = [
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

DUPKI = {"2": 0, "3": 0, "5": 0, "6": 1, "7": 0, "8": 2}


def normalizirai_cifra(cifra):
    h, w = cifra.shape
    nova_shirochina = min(SHABLON_SHIROCHINA, max(1, round(w * SHABLON_VISOCHINA / h)))
    cifra = cv2.resize(cifra, (nova_shirochina, SHABLON_VISOCHINA), interpolation=cv2.INTER_AREA)
    rezultat = np.zeros((SHABLON_VISOCHINA, SHABLON_SHIROCHINA), np.float32)
    x0 = (SHABLON_SHIROCHINA - nova_shirochina) // 2
    rezultat[:, x0:x0 + nova_shirochina] = cifra / 255.0
    return cv2.GaussianBlur(rezultat, (0, 0), 1.0)  


def izrezhi(cherno_bqlo):
    ys, xs = np.nonzero(cherno_bqlo)
    return cherno_bqlo[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def shirochina_otdolu(cifra):
    h, w = cifra.shape
    dolu = cifra[int(0.85 * h):, :]
    koloni = np.nonzero(dolu.any(axis=0))[0]
    if len(koloni) == 0:
        return 0
    return (koloni.max() - koloni.min() + 1) / w


def napravi_shabloni():
    shrift = next((pat for pat in SHRIFTOVE if os.path.exists(pat)), None)
    shabloni = {}
    for cifra in "0123456789":
        platno = np.zeros((300, 300), np.uint8)
        if shrift:
            kartinka = Image.new("L", (300, 300), 0)
            ImageDraw.Draw(kartinka).text((50, 20), cifra, font=ImageFont.truetype(shrift, 200), fill=255)
            platno = np.array(kartinka)
        else:  
            cv2.putText(platno, cifra, (60, 230), cv2.FONT_HERSHEY_SIMPLEX, 7, 255, 25)
        izrqzana = izrezhi(platno)
        shabloni[cifra] = normalizirai_cifra(izrqzana)
        SHIROCHINA_OTDOLU[cifra] = shirochina_otdolu(izrqzana)
    return shabloni


SHIROCHINA_OTDOLU = {}  
SHABLONI = napravi_shabloni()


def prilika(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def prilika_cifra(cifra, ime_shablon):
    q = normalizirai_cifra(cifra)
    shablon = SHABLONI[ime_shablon]
    tochki = 0.5 * prilika(q, shablon) \
        + 0.25 * prilika(q.sum(axis=1), shablon.sum(axis=1)) \
        + 0.25 * prilika(q.sum(axis=0), shablon.sum(axis=0))
    return tochki - 0.6 * abs(shirochina_otdolu(cifra) - SHIROCHINA_OTDOLU[ime_shablon])


def broi_dupki(cifra):
    konturi, ierarhiq = cv2.findContours(cifra, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if ierarhiq is None:
        return 0
    plosht = cifra.shape[0] * cifra.shape[1]
    return sum(1 for i, h in enumerate(ierarhiq[0])
               if h[3] >= 0 and cv2.contourArea(konturi[i]) > 0.01 * plosht)


def izrezhi_cifrite(hsv, kontur, vatre, maska_cvqt):
    V = hsv[:, :, 2]
    prag, _ = cv2.threshold(V[vatre > 0].reshape(-1, 1), 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tamno = (V < prag).astype(np.uint8) * 255
    tamno = tamno & cv2.bitwise_not(maska_cvqt) & vatre

    _, _, w_znak, h_znak = cv2.boundingRect(kontur)
    n, etiketi, stats, _ = cv2.connectedComponentsWithStats(tamno)
    chasti = []
    for i in range(1, n):
        x, y, w, h, plosht = stats[i]
        if h > 0.2 * h_znak and plosht > 0.003 * w_znak * h_znak:  
            chasti.append((x, (etiketi[y:y + h, x:x + w] == i).astype(np.uint8) * 255))
    chasti.sort(key=lambda c: c[0])

    cifri = []
    for _, chast in chasti:
        h, w = chast.shape
        broi = max(1, min(3, round(w / (0.62 * h)))) if w > 0.9 * h else 1
        for j in range(broi):
            parche = chast[:, j * w // broi:(j + 1) * w // broi]
            if cv2.countNonZero(parche):
                cifri.append(izrezhi(parche))
    return cifri


def procheti_chisloto(cifri):
    if len(cifri) < 2:
        return None

    if len(cifri) >= 3:
        vtora = cifri[1]
        dupki = broi_dupki(vtora)
        tochki_2 = prilika_cifra(vtora, "2") - 0.15 * (dupki != 0)
        tochki_0 = prilika_cifra(vtora, "0") - 0.15 * (dupki != 1)
        return 120 if tochki_2 > tochki_0 else 100

    parva = cifri[0]
    dupki = broi_dupki(parva)
    tochki = {}
    for cifra, ochakvani_dupki in DUPKI.items():
        nakazanie = 0.15 if min(dupki, 2) != ochakvani_dupki else 0
        tochki[cifra] = prilika_cifra(parva, cifra) - nakazanie
    nai_dobra = max(tochki, key=tochki.get)
    return int(nai_dobra) * 10


SHABLON_STRELKA = 48  

SINI_ZNACI = {
    "napravo": ("Ahead only", "Задължително движение направо (Г1)"),
    "nadqsno": ("Turn right", "Задължителна посока надясно (Г2)"),
    "nalqvo": ("Turn left", "Задължителна посока наляво (Г3)"),
    "napravo_ili_nadqsno": ("Ahead or right", "Задължително направо или надясно (Г4)"),
    "napravo_ili_nalqvo": ("Ahead or left", "Задължително направо или наляво (Г5)"),
    "otdqsno": ("Keep right", "Задължително заобикаляне отдясно (Г9)"),
    "otlqvo": ("Keep left", "Задължително заобикаляне отляво (Г10)"),
}


def narisuvai_strelka(platno, tochki, debelina, glava):
    for i in range(len(tochki) - 1):
        cv2.line(platno, tochki[i], tochki[i + 1], 255, debelina)
    (x1, y1), (x2, y2) = tochki[-2], tochki[-1]
    ygal = math.atan2(y2 - y1, x2 - x1)
    vrah = (x2 + glava * math.cos(ygal), y2 + glava * math.sin(ygal))
    lqv = (x2 + 0.8 * glava * math.cos(ygal + 2.3), y2 + 0.8 * glava * math.sin(ygal + 2.3))
    desen = (x2 + 0.8 * glava * math.cos(ygal - 2.3), y2 + 0.8 * glava * math.sin(ygal - 2.3))
    cv2.fillPoly(platno, [np.array([vrah, lqv, desen], np.int32)], 255)


def normalizirai_simvol(simvol, razmer):
    ys, xs = np.nonzero(simvol)
    simvol = simvol[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = simvol.shape
    mashtab = razmer / max(h, w)
    nov = cv2.resize(simvol, (max(1, round(w * mashtab)), max(1, round(h * mashtab))),
                     interpolation=cv2.INTER_AREA)
    rezultat = np.zeros((razmer, razmer), np.float32)
    y0 = (razmer - nov.shape[0]) // 2
    x0 = (razmer - nov.shape[1]) // 2
    rezultat[y0:y0 + nov.shape[0], x0:x0 + nov.shape[1]] = nov / 255.0
    return cv2.GaussianBlur(rezultat, (0, 0), 1.5)


def napravi_shabloni_strelki():
    chertezhi = {
        "napravo": [[(200, 320), (200, 130)]],
        "nadqsno": [[(160, 320), (160, 190), (250, 190)]],
        "nalqvo": [[(240, 320), (240, 190), (150, 190)]],
        "napravo_ili_nadqsno": [[(180, 320), (180, 130)], [(180, 250), (260, 250)]],
        "napravo_ili_nalqvo": [[(220, 320), (220, 130)], [(220, 250), (140, 250)]],
        "otdqsno": [[(130, 130), (250, 250)]],
        "otlqvo": [[(270, 130), (150, 250)]],
    }
    shabloni = {}
    for ime, strelki in chertezhi.items():
        platno = np.zeros((400, 400), np.uint8)
        for tochki in strelki:
            narisuvai_strelka(platno, tochki, 34, 65)
        shabloni[ime] = normalizirai_simvol(platno, SHABLON_STRELKA)
    return shabloni


SHABLONI_STRELKI = napravi_shabloni_strelki()


def vatreshnost_s_malka_ramka(kontur, razmer, chast=0.08):
    cqla = np.zeros(razmer, np.uint8)
    cv2.drawContours(cqla, [kontur], -1, 255, -1)
    _, _, w, h = cv2.boundingRect(kontur)
    return cv2.erode(cqla, np.ones((3, 3), np.uint8), iterations=max(2, int(chast * min(w, h))))


def posoka_na_strelkata(hsv, kontur, maska_sinio):
    vatre = vatreshnost_s_malka_ramka(kontur, hsv.shape[:2])
    H, S, V = cv2.split(hsv)
    prag, _ = cv2.threshold(V[vatre > 0].reshape(-1, 1), 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bqlo = ((V > prag) & (S < 110)).astype(np.uint8) * 255
    bqlo = bqlo & cv2.bitwise_not(maska_sinio) & vatre
    bqlo = cv2.morphologyEx(bqlo, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    n, etiketi, stats, _ = cv2.connectedComponentsWithStats(bqlo)
    obshto = cv2.countNonZero(vatre)
    strelka = np.zeros_like(bqlo)
    for i in range(1, n):
        if stats[i][4] > 0.02 * obshto:
            strelka[etiketi == i] = 255
    if cv2.countNonZero(strelka) < 0.03 * obshto:
        return None, strelka

    q = normalizirai_simvol(strelka, SHABLON_STRELKA)
    tochki = {ime: prilika(q, shablon) for ime, shablon in SHABLONI_STRELKI.items()}
    nai_dobra = max(tochki, key=tochki.get)
    return (nai_dobra if tochki[nai_dobra] > 0.4 else None), strelka


def ima_udivitelen(hsv, vatre, maska_cherveno):
    V = hsv[:, :, 2]
    prag, _ = cv2.threshold(V[vatre > 0].reshape(-1, 1), 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tamno = ((V < prag).astype(np.uint8) * 255) & cv2.bitwise_not(maska_cherveno) & vatre
    n, _, stats, _ = cv2.connectedComponentsWithStats(tamno)
    obshto = cv2.countNonZero(vatre)
    petna = [stats[i] for i in range(1, n) if stats[i][4] > 0.005 * obshto]
    petna.sort(key=lambda s: -s[4])  

    if not petna:
        return False
    x, y, w, h, _ = petna[0]
    cherta = h > 2.2 * w
    if len(petna) == 2:
        tx, ty, tw, th, _ = petna[1]
        tochka_otdolu = ty > y + 0.7 * h and abs((tx + tw / 2) - (x + w / 2)) < 1.0 * w + tw
        return cherta and tochka_otdolu
    if len(petna) == 1:  
        _, _, w_vatre, _ = cv2.boundingRect(vatre)
        return h > 2.5 * w and w < 0.27 * w_vatre
    return False


def nameri_bql_krag(hsv):
    H, S, V = cv2.split(hsv)
    bqlo = ((S < 60) & (V > np.percentile(V, 40))).astype(np.uint8) * 255
    bqlo = cv2.morphologyEx(bqlo, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    kontur = izberi_znak(bqlo)
    if kontur is None or dokosva_ruba(kontur, bqlo.shape) > 1:
        return None
    opisanie = opisanie_na_kontura(kontur)
    if opisanie["kraglost"] < 0.8 or opisanie["plosht"] < 0.1 * bqlo.size:
        return None
    (cx, cy), r = cv2.minEnclosingCircle(kontur)
    vatre = np.zeros(bqlo.shape, np.uint8)
    cv2.circle(vatre, (int(cx), int(cy)), int(0.8 * r), 255, -1)
    if np.median(S[vatre > 0]) > 70:  
        return None
    return {"kontur": kontur, "maska": bqlo, "vatre": vatre}


def ima_diagonalni_ivici(hsv, krag):
    V = hsv[:, :, 2]
    vatre = krag["vatre"]
    prag, _ = cv2.threshold(V[vatre > 0].reshape(-1, 1), 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tamno = ((V < prag).astype(np.uint8) * 255) & vatre
    dial = cv2.countNonZero(tamno) / cv2.countNonZero(vatre)
    if not 0.02 < dial < 0.6:
        return None

    ys, xs = np.nonzero(tamno)
    sobstveni = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
    if sobstveni[1] < 4 * sobstveni[0]:
        return None

    vx, vy, _, _ = cv2.fitLine(np.column_stack([xs, ys]).astype(np.float32),
                               cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    ygal = math.degrees(math.atan2(-vy, vx)) % 180 
    if not 20 < ygal < 70:
        return None
    return ygal


def razpoznai(cvqt, forma, info):
    if info is None:
        return "Unknown", "Неразпознат знак"

    if cvqt == "cherven":
        if forma == "triagalnik_dolu":
            return "Yield", "Пропусни движещите се по пътя с предимство (Б1)"
        if forma == "triagalnik_gore":
            return "Warning", "Предупредителен знак - опасност (група А)"
        if info["cvqt_na_znaka"] > 0.4:
            if info["bqla_lenta"]:
                return "No entry", "Забранено влизането (В2)"
            return "STOP", "СТОП (Б1)"
        if info["cifri"]:
            return "Speed limit", "Ограничение на скоростта (В26)"
        if info["bqlo"] > 0.6 and not info["tamni_simvoli"]:
            return "No vehicles", "Забранено е движението в двете посоки (В1)"
        return "Prohibition", "Забранителен знак (група В2)"

    if cvqt == "sin":
        if forma == "krag" or forma == "osmoagalnik":
            return "Mandatory", "Задължителен знак - посока на движение (група Г)"
        return "Information", "Указателен знак (група Д)"

    if cvqt == "zhalt":
        return "Priority road", "Път с предимство (Б3)"

    return "Unknown", "Неразпознат знак"


def obraboti(pat):
    img = cv2.imread(pat)
    if img is None:
        print("Грешка: не мога да отворя", pat)
        return None

    ime = os.path.splitext(os.path.basename(pat))[0]
    print("\n=====", ime, "=====")

    visochina, shirochina = img.shape[:2]
    mashtab = 400 / max(visochina, shirochina)
    img = cv2.resize(img, None, fx=mashtab, fy=mashtab, interpolation=cv2.INTER_CUBIC)

    razmazana = cv2.GaussianBlur(img, (5, 5), 0)
    hsv = cv2.cvtColor(razmazana, cv2.COLOR_BGR2HSV)
    znak = nameri_znak(hsv)

    bql_krag = nameri_bql_krag(hsv)
    ygal = ima_diagonalni_ivici(hsv, bql_krag) if bql_krag else None
    if ygal and znak and znak["cvqt"] == "cherven" and \
            znak["plosht"] > cv2.contourArea(bql_krag["kontur"]):
        ygal = None  
    if ygal:
        kraj = bql_krag
        print("Цвят: бял с черни ивици")
        print("Форма: кръг")
        print("Ивици под ъгъл:", round(ygal), "градуса")
        rezultat = "Край на забраната / ограничението (В43)"
        print(">>> РЕЗУЛТАТ:", rezultat)
        rezultat_img = img.copy()
        cv2.drawContours(rezultat_img, [kraj["kontur"]], -1, (0, 255, 0), 3)
        napishi(rezultat_img, "End of restriction")
        zapishi(ime, [img, kraj["maska"], cv2.Canny(kraj["maska"], 50, 150),
                      cv2.bitwise_and(img, img, mask=kraj["vatre"]), rezultat_img])
        return rezultat

    if znak is None:
        print("Не е намерен пътен знак.")
        prazno = np.zeros(img.shape[:2], np.uint8)
        zapishi(ime, [img, prazno, prazno, prazno, img])
        return "Не е намерен"

    maska, kontur, cvqt = znak["maska"], znak["kontur"], znak["cvqt"]

    granici = cv2.Canny(maska, 50, 150)
    opisanie = opisanie_na_kontura(kontur)

    forma, broi_vrahove = opredeli_forma(kontur, opisanie)

    info, vatre = analiz_vatreshnost(hsv, kontur, maska)

    cifri = []
    if info and cvqt == "cherven" and forma in ("krag", "osmoagalnik"):
        cifri = izrezhi_cifrite(hsv, kontur, vatre, maska)
        if 2 <= len(cifri) <= 3 and info["cvqt_na_znaka"] < 0.4:
            info["cifri"] = True

    etiket, rezultat = razpoznai(cvqt, forma, info)


    if etiket != "Speed limit" and bql_krag:
        cifri_v_kraga = izrezhi_cifrite(hsv, bql_krag["kontur"], bql_krag["vatre"],
                                        np.zeros(hsv.shape[:2], np.uint8))
        if 2 <= len(cifri_v_kraga) <= 3:
            cifri = cifri_v_kraga
            kontur, vatre = bql_krag["kontur"], bql_krag["vatre"]
            etiket, rezultat = razpoznai("cherven", "krag", {**(info or {}), "cifri": True,
                                                            "cvqt_na_znaka": 0})
            print("(резервно: цифри в белия кръг)")

    dop_img = None  

    if etiket == "Speed limit":
        chislo = procheti_chisloto(cifri)
        if chislo:
            etiket = "Speed limit " + str(chislo)
            rezultat = "Ограничение на скоростта: " + str(chislo) + " km/h (В26)"
            print("Разчетени цифри:", len(cifri), "-> число", chislo)
        if cifri:
            dop_img = np.hstack([cv2.resize(c, (60, 80)) for c in cifri])

    if etiket == "Mandatory":
        posoka, strelka = posoka_na_strelkata(hsv, kontur, maska)
        if posoka:
            etiket, rezultat = SINI_ZNACI[posoka]
            print("Стрелка:", posoka)
        if cv2.countNonZero(strelka):
            dop_img = cv2.resize(strelka[np.ix_(np.any(strelka, 1), np.any(strelka, 0))], (100, 100))

    if etiket == "Warning" and ima_udivitelen(hsv, vatre, maska):

        etiket, rezultat = "Danger!", "Внимание! Други опасности (А39)"

    print("Цвят:", CVETOVE_BG[cvqt])
    print("Форма:", FORMI_BG[forma], "(" + str(broi_vrahove), "върха)")
    print("Контур: площ =", round(opisanie["plosht"]), "px, периметър =",
          round(opisanie["perimetar"]), "px, кръглост =", round(opisanie["kraglost"], 2))
    if info:
        print("Вътрешност: бяло = {:.0%}, тъмно = {:.0%}, цвят на знака = {:.0%}, "
              "тъмни символи = {}".format(info["bqlo"], info["tamno"],
                                          info["cvqt_na_znaka"], len(info["tamni_simvoli"])))
    print(">>> РЕЗУЛТАТ:", rezultat)

    rezultat_img = img.copy()
    cv2.drawContours(rezultat_img, [kontur], -1, (0, 255, 0), 3)
    napishi(rezultat_img, etiket)

    vatreshnost_img = cv2.bitwise_and(img, img, mask=vatre) 
    if dop_img is not None: 
        h, w = dop_img.shape
        if w < 390 and h < 390:
            vatreshnost_img[400 - h - 5:400 - 5, 5:5 + w] = cv2.cvtColor(dop_img, cv2.COLOR_GRAY2BGR)
    zapishi(ime, [img, maska, granici, vatreshnost_img, rezultat_img])
    return rezultat


def napishi(kartinka, tekst):
    cv2.putText(kartinka, tekst, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
    cv2.putText(kartinka, tekst, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)


def zapishi(ime, kartinki):
    os.makedirs(PAPKA_REZULTATI, exist_ok=True)
    red = []
    for k in kartinki:
        if len(k.shape) == 2:
            k = cv2.cvtColor(k, cv2.COLOR_GRAY2BGR)
        red.append(cv2.resize(k, (300, 300)))
    cv2.imwrite(os.path.join(PAPKA_REZULTATI, ime + ".png"), np.hstack(red))


snimki = []
for razshirenie in ("*.jpg", "*.jpeg", "*.png", "*.ppm"):
    snimki += glob.glob(os.path.join(PAPKA_SNIMKI, razshirenie))

print("Намерени снимки:", len(snimki))
obobshtenie = []
for pat in sorted(snimki):
    obobshtenie.append((os.path.basename(pat), obraboti(pat)))

print("\n================ ОБОБЩЕНИЕ ================")
for ime, rezultat in obobshtenie:
    print("{:30s} -> {}".format(ime, rezultat))
print("\nРезултатите (картинки) са в папка", PAPKA_REZULTATI)