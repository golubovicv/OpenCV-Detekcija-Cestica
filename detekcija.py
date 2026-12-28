import cv2
import numpy as np
from scipy.ndimage import find_objects
from skimage.segmentation import watershed

MIN_POVRSINA = 100
MALA_RUPA = 35
RELATIVNI_PAD = 0.30
MIN_PAD = 1.0
MAKS_PAD = 26.0


def izdvoji_cestice(slika):
    crveni = slika[:, :, 2]
    filtriran = cv2.GaussianBlur(crveni, (0, 0), 2)
    _, maska = cv2.threshold(filtriran, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    _, oznake, statistika, _ = cv2.connectedComponentsWithStats(
        255 - maska, connectivity=4
    )
    prednji = maska > 0
    if not prednji.any() or prednji.all():
        return maska, maska, 0.08
    kontrast = filtriran[prednji].mean() - filtriran[~prednji].mean()
    prag = 200 if kontrast < 130 else 75
    velicine = statistika[:, cv2.CC_STAT_AREA][oznake]
    mjerenje = (prednji | (velicine < MALA_RUPA)).astype(np.uint8)
    podjela = (prednji | (velicine < prag)).astype(np.uint8)
    return mjerenje, podjela, 0.17 if kontrast < 130 else 0.08


def dodiri(regije, visina):
    prelazi = []
    for rez1, rez2 in [(np.s_[1:, :], np.s_[:-1, :]),
                       (np.s_[:, 1:], np.s_[:, :-1])]:
        a, b = regije[rez1], regije[rez2]
        granica = (a != b) & (a > 0) & (b > 0)
        nivo = np.minimum(visina[rez1][granica], visina[rez2][granica])
        prelazi.extend(zip(nivo, a[granica], b[granica]))
    return sorted(prelazi, reverse=True)


def jaki_vrhovi(visina, maska, gusto):
    vrh = (visina >= cv2.dilate(visina, None)) & (maska > 0)
    broj, oznake = cv2.connectedComponents(vrh.astype(np.uint8))
    regije = watershed(-visina, oznake, mask=maska > 0)
    visine = np.zeros(broj)
    visine[oznake[vrh]] = visina[vrh]

    roditelj = np.arange(broj)
    pad = np.full(broj, np.inf)

    def korijen(i):
        while roditelj[i] != i:
            i = roditelj[i]
        return i

    for nivo, lijevi, desni in dodiri(regije, visina):
        a, b = korijen(lijevi), korijen(desni)
        if a == b:
            continue
        if visine[a] > visine[b]:
            a, b = b, a
        roditelj[a] = b
        pad[a] = visine[a] - nivo

    faktor = np.where(visine < (12 if gusto else 16), 0.40, RELATIVNI_PAD)
    prag = np.minimum(MAKS_PAD, MIN_PAD + faktor * visine)
    zadrzi = pad >= prag
    return oznake * zadrzi[oznake]


def razdvoji(maska, crveni, tezina):
    rastojanje = cv2.distanceTransform(maska, cv2.DIST_L2, 5)
    visina = cv2.GaussianBlur(rastojanje, (0, 0), 2)
    sjaj = cv2.GaussianBlur(crveni, (0, 0), 5).astype(np.float32)
    razlika = sjaj - sjaj[maska > 0].mean()
    gusto = np.mean(maska) > 0.35
    korekcija = 1 + (0.15 if gusto else 0.10) * np.clip(razlika / 50, -1, 1)
    markeri = jaki_vrhovi(visina * korekcija, maska, gusto)
    intenzitet = cv2.GaussianBlur(crveni, (0, 0), 3).astype(np.float32)
    reljef = -visina - tezina * intenzitet
    return watershed(reljef, markeri, mask=maska > 0, watershed_line=True)


def spoji(regije):
    oznake = regije.astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    najveca = cv2.dilate(oznake, kernel)
    oznake[regije == 0] = regije.max() + 1
    najmanja = cv2.erode(oznake, kernel)
    y, x = np.where((regije == 0) & (najmanja < najveca))
    if not len(x):
        return regije

    povrsine = np.bincount(regije.ravel())
    broj = len(povrsine)
    parovi = najmanja[y, x].astype(np.int64) * broj + najveca[y, x].astype(np.int64)
    red = np.argsort(parovi)
    granice = np.flatnonzero(np.diff(parovi[red])) + 1
    roditelj = np.arange(broj)

    for dio in np.split(red, granice):
        if len(dio) < 3:
            continue
        a, b = divmod(parovi[dio[0]], broj)
        if povrsine[a] < povrsine[b]:
            a, b = b, a
        if povrsine[b] < 500:
            continue
        raspon = np.hypot(np.ptp(x[dio]), np.ptp(y[dio]))
        sirina = np.sqrt(raspon * len(dio))
        if sirina > 0.8 * np.sqrt(povrsine[b]):
            roditelj[b] = a

    while np.any(roditelj != roditelj[roditelj]):
        roditelj = roditelj[roditelj]
    return roditelj[regije]


def izmjeri(regije):
    rezultat = []
    for oznaka, isjecak in enumerate(find_objects(regije), start=1):
        if isjecak is None:
            continue
        y, x = isjecak
        lokalna = (regije[isjecak] == oznaka).astype(np.uint8)
        povrsina = cv2.countNonZero(lokalna)
        if povrsina < MIN_POVRSINA:
            continue
        tacke = cv2.findNonZero(lokalna)
        (cx, cy), (a, b), ugao = cv2.minAreaRect(tacke)
        if a < b:
            a, b = b, a
            ugao += 90
        rezultat.append((cx + x.start, cy + y.start, povrsina, a, b, ugao % 180))
    return rezultat


def detektuj(slika):
    mjerenje, podjela, tezina = izdvoji_cestice(slika)
    if not podjela.any() or podjela.all():
        return []
    regije = razdvoji(podjela, slika[:, :, 2], tezina)
    regije[mjerenje == 0] = 0
    return izmjeri(spoji(regije))
