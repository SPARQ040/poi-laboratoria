# -*- coding: utf-8 -*-
"""
Laboratorium 2 - Dopasowywanie płaszczyzn do chmur punktów metodą RANSAC
Autor: Bartosz Wachowicz
Programowanie w obliczeniach inteligentnych (PŁ)

Realizacja punktów 1-6 instrukcji:
  1. własna implementacja algorytmu RANSAC dopasowującego płaszczyznę,
  2. wczytanie chmury z pliku .xyz (laboratorium 1) modułem `csv`,
  3. wyznaczenie rozłącznych chmur algorytmem k-średnich (k = 3),
  4. dopasowanie płaszczyzny do każdej chmury + ocena, czy chmura JEST
     płaszczyzną, a jeśli tak - czy jest pionowa, czy pozioma,
  5. instalacja pakietu pyransac3d,
  6. powtórzenie kroków 3-4 algorytmem DBSCAN oraz funkcjami z pyransac3d,
  7. kod w repozytorium Git.

Uruchomienie:
    python lab2_ransac.py
"""

import csv
import os
import random
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyransac3d as pyrsc
from sklearn.cluster import DBSCAN, KMeans

# konsola Windows (cp1250) nie radzi sobie z polskimi znakami - wymuszamy UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEED = 263952
KATALOG = os.path.dirname(os.path.abspath(__file__))
PLIK_XYZ = os.path.join(KATALOG, "dane", "chmura_zbiorcza.xyz")
KATALOG_WYKRESOW = os.path.join(KATALOG, "wykresy")

PROG_INLIERA = 1.0        # [j.sceny] odległość punktu od płaszczyzny uznawana za "trafienie"
LICZBA_ITERACJI = 2000    # liczba prób losowych RANSAC
PROG_PLASKOSCI = 1.5      # [j.sceny] mediana odległości powyżej której chmura NIE jest płaszczyzną
PROG_PIONOWOSCI = 0.30    # |n_z| poniżej tej wartości oznacza płaszczyznę pionową
PROG_POZIOMOSCI = 0.90    # |n_z| powyżej tej wartości oznacza płaszczyznę poziomą
K_LIK = 3                 # liczba klastrów (3 powierzchnie wzorcowe z laboratorium 1)
DBSCAN_EPS = 25.0         # promień sąsiedztwa DBSCAN
DBSCAN_MIN_SAMPLES = 5


# ======================================================================================
# 2. wczytywanie danych
# ======================================================================================
def wczytaj_xyz(sciezka):
    """Wczytuje chmurę punktów z pliku tekstowego .xyz za pomocą modułu `csv`.

    Plik jest plikiem tekstowym o układzie CSV ze spacją jako separatorem,
    każdy wiersz to jeden punkt: ``x y z``. Puste wiersze i komentarze
    (zaczynające się od ``#``) są pomijane.
    """
    punkty = []
    with open(sciezka, newline="") as plik:
        for wiersz in csv.reader(plik, delimiter=" "):
            pola = [pole for pole in wiersz if pole.strip()]
            if not pola or pola[0].startswith("#"):
                continue
            punkty.append([float(pole) for pole in pola[:3]])
    return np.asarray(punkty, dtype=float)


# ======================================================================================
# 1. własna implementacja RANSAC dla płaszczyzny
# ======================================================================================
def dopasuj_plaszczyzne_ransac(chmura, prog_inliera=PROG_INLIERA,
                               liczba_iteracji=LICZBA_ITERACJI, rng=None):
    """Dopasowuje płaszczyznę ``n_x*x + n_y*y + n_z*z + d = 0`` metodą RANSAC.

    Schemat (wg opisu algorytmu ze strony RANSAC w Wikipedii):
      1. Pętla prób: losujemy 3 różne, niespkółliniowe punkty - wyznaczają one
         płaszczyznę kandydującą, jej normalną ``n = (p2-p1) x (p3-p1)`` oraz
         przesunięcie ``d = -n·p1``,
      2. zliczamy inlierów, czyli punkty leżące w odległości ``|n·p + d| < prog_inliera``,
      3. zatrzymujemy model z największą liczbą inlierów,
      4. model końcowy doszacowujemy metodą najmniejszych kwadratów (SVD)
         na zbiorze inlierów - pojedyncza trójka punktów obarczona jest
         błędem losowym, a SVD daje płaszczyznę średniokwadratową.

    Zwraca słownik z normalną, wyrazem wolnym, maską inlierów i statystykami
    odległości punktów od wyznaczonej płaszczyzny.
    """
    rng = rng if rng is not None else np.random.default_rng(SEED)
    if len(chmura) < 3:
        raise ValueError("Do dopasowania płaszczyzny potrzebne są co najmniej 3 punkty")

    najlepsza_liczba = -1
    najlepsza_normalna = None
    best_d = None

    for _ in range(liczba_iteracji):
        indeksy = rng.choice(len(chmura), size=3, replace=False)
        p1, p2, p3 = chmura[indeksy]

        normalna = np.cross(p2 - p1, p3 - p1)
        dlugosc = np.linalg.norm(normalna)
        if dlugosc < 1e-9:      # punkty współliniowe - płaszczyzna nie jest określona
            continue

        normalna /= dlugosc
        d = -float(normalna @ p1)
        liczba_inlierow = int(np.count_nonzero(np.abs(chmura @ normalna + d) < prog_inliera))

        if liczba_inlierow > najlepsza_liczba:
            najlepsza_liczba, najlepsza_normalna, best_d = liczba_inlierow, normalna, d

    if najlepsza_normalna is None:
        raise ValueError("Chmura nie zawiera trzech niewspółliniowych punktów w wylosowanych próbach")

    # --- doszacowanie modelu końcowego na inlierach (najmniejsze kwadraty, SVD) -------
    odleglosci = np.abs(chmura @ najlepsza_normalna + best_d)
    inlierzy = odleglosci < prog_inliera
    srodek = chmura[inlierzy].mean(axis=0)
    _, _, wektory = np.linalg.svd(chmura[inlierzy] - srodek, full_matrices=False)
    normalna = wektory[2]
    d = -float(normalna @ srodek)

    # normalna jest określona z dokładnością do znaku - przyjmujemy n_z >= 0
    if normalna[2] < 0:
        normalna, d = -normalna, -d

    odleglosci = np.abs(chmura @ normalna + d)
    return {
        "normalna": normalna,
        "d": d,
        "srodek": srodek,
        "inlierzy": odleglosci < prog_inliera,
        "odleglosci": odleglosci,
        "odleglosc_srednia": float(odleglosci.mean()),
        "odleglosc_mediana": float(np.median(odleglosci)),
        "udzial_inlierow": float(np.mean(odleglosci < prog_inliera)),
    }


def zaklasyfikuj_plaszczyzne(wynik, prog_plaskosci=PROG_PLASKOSCI):
    """Ocena, czy chmura jest płaszczyzną, a jeśli tak - czy jest poziomą czy pionową.

    O płaskości decyduje **mediana** odległości punktów do wyznaczonej płaszczyzny
    (jest odporna na outliery w przeciwieństwie do średniej). Kierunek płaszczyzny
    wynika z trzeciej współrzędnej znormalizowanej wektora normalnego:
    ``|n_z| ~ 1`` - normalna pionowa, więc płaszczyzna pozioma;
    ``|n_z| ~ 0`` - normalna pozioma, więc płaszczyzna pionowa.
    """
    if wynik["odleglosc_mediana"] > prog_plaskosci:
        return False, None            # chmura nie jest płaszczyzną
    if abs(wynik["normalna"][2]) > PROG_POZIOMOSCI:
        return True, "POZIOMA"
    if abs(wynik["normalna"][2]) < PROG_PIONOWOSCI:
        return True, "PIONOWA"
    return True, "POCHYŁA"


def opis_decyzji(wynik):
    """Zwraca czytelne zdanie podsumowujące klasyfikację chmury."""
    _, etykieta = zaklasyfikuj_plaszczyzne(wynik)
    if etykieta is None:
        return "to NIE jest płaszczyzna (sugerowana powierzchnia cylindryczna)"
    return f"płaszczyzna {etykieta}"


def opisz_wynik(nazwa, wynik):
    n = wynik["normalna"]
    print(f"  {nazwa}")
    print(f"      wektor normalny   : [{n[0]: .4f}, {n[1]: .4f}, {n[2]: .4f}]   d = {wynik['d']: .3f}")
    print(f"      inlierów          : {wynik['udzial_inlierow'] * 100:5.1f} % "
          f"(próg {PROG_INLIERA} j.sceny)")
    print(f"      odległość od płaszczyzny: średnia {wynik['odleglosc_srednia']:7.3f} | "
          f"mediana {wynik['odleglosc_mediana']:7.3f}")
    print(f"      -> {opis_decyzji(wynik)}")


# ======================================================================================
# 3. i 6. segmentacja chmur
# ======================================================================================
def segmentuj_k_srednimi(chmura, k=K_LIK):
    """Podział chmury na `k` rozłącznych grup algorytmem k-średnich."""
    etykiety = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(chmura)
    return etykiety, [chmura[etykiety == klaster] for klaster in range(k)]


def segmentuj_dbscan(chmura, eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES):
    """Podział chmury algorytmem DBSCAN; punkty -1 to szum (outliery)."""
    etykiety = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(chmura)
    klastery = [klaster for klaster in sorted(set(etykiety)) if klaster != -1]
    return etykiety, [chmura[etykiety == klaster] for klaster in klastery]


# ======================================================================================
# wizualizacja
# ======================================================================================
def narysuj_klastery(chmura, etykiety, tytul, sciezka, czy_szum=False):
    """Rysuje chmurę pogrupowaną w klastry (każdy klaster innym kolorem)."""
    fig = plt.figure(figsize=(9, 6))
    osie = fig.add_subplot(111, projection="3d")
    kolory = plt.get_cmap("tab10")

    for klaster in sorted(set(etykiety)):
        punkty = chmura[etykiety == klaster]
        if czy_szum and klaster == -1:
            osie.scatter(punkty[:, 0], punkty[:, 1], punkty[:, 2],
                         s=6, c="black", marker="x", label=f"szum ({len(punkty)})")
        else:
            osie.scatter(punkty[:, 0], punkty[:, 1], punkty[:, 2],
                         s=2, c=[kolory(klaster % 10)], label=f"klaster {klaster} ({len(punkty)})")

    osie.set_box_aspect([1, 1, 1])
    osie.set_title(tytul)
    osie.legend(markerscale=4, loc="center left", bbox_to_anchor=(0.92, 0.5))
    fig.tight_layout()
    fig.savefig(sciezka, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  zapisano wykres -> {os.path.relpath(sciezka, KATALOG)}")


def narysuj_dopasowanie(chmura, wynik, tytul, sciezka):
    """Rysuje chmurę wraz z wyznaczoną płaszczyzną (półprzezroczysta siatka)."""
    normalna, srodek = wynik["normalna"], wynik["srodek"]

    # dwie wektory rozpinające płaszczyznę: cokolwiek prostopadłego do normalnej
    wektor = np.array([1.0, 0.0, 0.0]) if abs(normalna[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normalna, wektor)
    u /= np.linalg.norm(u)
    v = np.cross(normalna, u)

    # zakres siatki = rzut inlierów na ośki płaszczyzny, z marginesem
    r = (chmura[wynik["inlierzy"]] - srodek) @ u
    s = (chmura[wynik["inlierzy"]] - srodek) @ v
    linie_u = np.linspace(r.min(), r.max(), 8)
    linie_v = np.linspace(s.min(), s.max(), 8)
    siatka_u, siatka_v = np.meshgrid(linie_u, linie_v)
    plat = srodek + siatka_u[..., None] * u + siatka_v[..., None] * v

    fig = plt.figure(figsize=(8, 6))
    osie = fig.add_subplot(111, projection="3d")
    osie.scatter(chmura[:, 0], chmura[:, 1], chmura[:, 2], s=2, c="tab:blue", label="punkty chmury")
    osie.plot_surface(plat[:, :, 0], plat[:, :, 1], plat[:, :, 2],
                      color="tab:orange", alpha=0.25, rstride=1, cstride=1,
                      label="płaszczyzna RANSAC")
    osie.quiver(*srodek, *(normalna * 0.25 * np.ptp(chmura)), color="k", arrow_length_ratio=0.08,
               label="wektor normalny")
    osie.set_box_aspect([1, 1, 1])
    osie.set_title(tytul)
    osie.legend(markerscale=4, loc="center left", bbox_to_anchor=(0.92, 0.5))
    fig.tight_layout()
    fig.savefig(sciezka, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  zapisano wykres -> {os.path.relpath(sciezka, KATALOG)}")


# ======================================================================================
# główna część ćwiczenia
# ======================================================================================
def main():
    os.makedirs(KATALOG_WYKRESOW, exist_ok=True)
    rng = np.random.default_rng(SEED)
    random.seed(SEED)  # pyransac3d losuje próbki z modułu random

    print("Laboratorium 2 - RANSAC (Bartosz Wachowicz)\n")

    # --- pkt 2: wczytanie chmury ------------------------------------------------------
    chmura = wczytaj_xyz(PLIK_XYZ)
    print("[2] Wczytanie chmury punktów z pliku .xyz (moduł csv)")
    print(f"      plik            : {os.path.relpath(PLIK_XYZ, KATALOG)}")
    print(f"      liczba punktow  : {len(chmura)}")
    for litera, dol, gora in zip("XYZ", chmura.min(axis=0), chmura.max(axis=0)):
        print(f"      oś {litera}          : [{dol:9.2f} ... {gora:9.2f}]")

    # --- pkt 3: k-średnie -------------------------------------------------------------
    print(f"\n[3] Segmentacja algorytmem k-średnich (k = {K_LIK}, random_state = {SEED})")
    etykiety_km, grupy_km = segmentuj_k_srednimi(chmura)
    for nr, grupa in enumerate(grupy_km):
        print(f"      klaster {nr}: {len(grupa)} punktow")
    narysuj_klastery(chmura, etykiety_km, "Segmentacja k-średnimi (k = 3)",
                     os.path.join(KATALOG_WYKRESOW, "kmeans_klastery.png"))

    # --- pkt 4: własny RANSAC dla każdej chmury --------------------------------------
    print(f"\n[4] Dopasowanie płaszczyzny własną implementacją RANSAC "
          f"({LICZBA_ITERACJI} iteracji, próg inliera {PROG_INLIERA} j.sceny)")
    plaszczyzny_km = []
    for nr, grupa in enumerate(grupy_km):
        wynik = dopasuj_plaszczyzne_ransac(grupa, rng=rng)
        plaszczyzny_km.append(zaklasyfikuj_plaszczyzne(wynik)[1])
        opisz_wynik(f"klaster {nr}", wynik)
        narysuj_dopasowanie(grupa, wynik, f"RANSAC - klaster k-średnich {nr}",
                            os.path.join(KATALOG_WYKRESOW, f"kmeans_ransac_{nr}.png"))

    # --- pkt 6a: DBSCAN + pyransac3d --------------------------------------------------
    print(f"\n[6] Segmentacja DBSCAN (eps = {DBSCAN_EPS}, min_samples = {DBSCAN_MIN_SAMPLES}) "
          f"i pakiet pyransac3d")
    etykiety_db, grupy_db = segmentuj_dbscan(chmura)
    licznik = {klaster: int(np.sum(etykiety_db == klaster)) for klaster in sorted(set(etykiety_db))}
    print(f"      liczba klastrow : {len(grupy_db)}")
    print(f"      punkty szumu    : {licznik.get(-1, 0)} (outliery odrzucone przez DBSCAN)")
    narysuj_klastery(chmura, etykiety_db, "Segmentacja DBSCAN (czarne x - punkty szumu)",
                     os.path.join(KATALOG_WYKRESOW, "dbscan_klastery.png"), czy_szum=True)

    plaszczyzny_db = []
    for nr, grupa in enumerate(grupy_db):
        rownanie, inlierzy = pyrsc.Plane().fit(grupa, thresh=PROG_INLIERA,
                                               maxIteration=LICZBA_ITERACJI)
        normalna = np.asarray(rownanie[:3], dtype=float)
        d = float(rownanie[3])
        dlugosc = np.linalg.norm(normalna)
        normalna, d = normalna / dlugosc, d / dlugosc
        if normalna[2] < 0:
            normalna, d = -normalna, -d

        odleglosci = np.abs(grupa @ normalna + d)
        wynik = {
            "normalna": normalna,
            "d": d,
            "srodek": grupa.mean(axis=0),
            "inlierzy": odleglosci < PROG_INLIERA,
            "odleglosci": odleglosci,
            "odleglosc_srednia": float(odleglosci.mean()),
            "odleglosc_mediana": float(np.median(odleglosci)),
            "udzial_inlierow": len(inlierzy) / len(grupa),
        }
        plaszczyzny_db.append(zaklasyfikuj_plaszczyzne(wynik)[1])
        opisz_wynik(f"klaster {nr} (DBSCAN)", wynik)
        narysuj_dopasowanie(grupa, wynik, f"pyransac3d - klaster DBSCAN {nr}",
                            os.path.join(KATALOG_WYKRESOW, f"dbscan_pyransac_{nr}.png"))

    # --- porównanie obu ścieżek -------------------------------------------------------
    print("\n[7] Porównanie wyników obu ścieżek (k-średnie + własny RANSAC vs DBSCAN + pyransac3d)")
    for metoda, orientacje in (("k-średnie + własny RANSAC", plaszczyzny_km),
                               ("DBSCAN + pyransac3d", plaszczyzny_db)):
        print(f"      {metoda}:")
        for nr, orientacja in enumerate(orientacje):
            opis = f"płaszczyzna {orientacja}" if orientacja else "brak płaszczyzny"
            print(f"        klaster {nr}: {opis}")

    # --- dodatkowa weryfikacja: czy chmura niebędąca płaszczyzną jest walcem? ---------
    print("\n[8] Weryfikacja dodatkowa - dopasowanie walca (pyransac3d.Cylinder)")
    for nr, grupa in enumerate(grupy_db):
        if plaszczyzny_db[nr] is not None:
            print(f"      klaster {nr}: pominięto (chmura jest płaszczyzną)")
            continue
        walec = pyrsc.Cylinder().fit(grupa, thresh=2.0, maxIteration=2000)
        oś = np.asarray(walec.axis, dtype=float)
        print(f"      klaster {nr}: promień = {float(walec.radius):6.2f} j.sceny (oczekiwany 70,0), "
              f"oś walca = [{oś[0]: .2f}, {oś[1]: .2f}, {oś[2]: .2f}], "
              f"inlierów = {100 * len(walec.inliers) / len(grupa):.1f} %")

    print("\nZakończono.")


if __name__ == "__main__":
    main()
