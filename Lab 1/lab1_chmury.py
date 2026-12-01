# -*- coding: utf-8 -*-
"""
Laboratorium 1 - Programowanie w obliczeniach inteligentnych (PŁ)
Autor: Bartosz Wachowicz

Cel ćwiczenia: generowanie symulacyjnych chmur punktów 3D położonych na trzech
powierzchniach wzorcowych. Przyjęta orientacja układu odniesienia: oś Z pionowa
(skierowana w górę), osie X i Y leżą w płaszczyźnie poziomej.

    a) płaska powierzchnia pozioma  - ograniczona długość (wzdłuż X) i szerokość (wzdłuż Y)
    b) płaska powierzchnia pionowa  - ograniczona szerokość (wzdłuż X) i wysokość (wzdłuż Z)
    c) powierzchnia cylindryczna    - zadany promień, oś równoległa do Z, ograniczona wysokość

Modele są celowo "nieidealne" - każda powierzchnia otrzymuje szum czujnika
(rozkład normalny prostopadle do powierzchni, odchylenie `sigma`) oraz niewielki
odsetek punktów zakłócających (outliery). Dzięki temu wygenerowane chmury
przypominają rzeczywisty skan, a algorytmy z laboratorium 2 (RANSAC) mają
co faktycznie odrzucać.

Wyniki działania skryptu:
  * pliki .xyz (wiersz = "x y z", separator - spacja) w katalogu `chmury/`,
  * wizualizacje 3D (matplotlib) w katalogu `wykresy/`,
  * plik `chmury/chmura_zbiorcza.xyz` ze wszystkimi trzema chmurami
    rozstawionymi w przestrzeni - dane wejściowe do laboratorium 2.

Uruchomienie:
    python lab1_chmury.py
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")  # zapis do plików PNG bez uruchomionego serwera wyświetlania
import matplotlib.pyplot as plt

SEED = 263952

# konsola Windows (cp1250) nie radzi sobie z polskimi znakami - wymuszamy UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
KATALOG_WYJSCIOWY = os.path.dirname(os.path.abspath(__file__))
KATALOG_CHMUR = os.path.join(KATALOG_WYJSCIOWY, "chmury")
KATALOG_WYKRESOW = os.path.join(KATALOG_WYJSCIOWY, "wykresy")


# --------------------------------------------------------------------------------------
# pomocnicze
# --------------------------------------------------------------------------------------
def dodaj_zaklocenia(chmura, odsetek, zasieg, rng):
    """Zamienia wskazany odsetek punktów na punkty zakłócające (outliery).

    Outliery losowane są jednostajnie z prostopadłościanu obejmującego chmurę
    i powiększonego o `zasieg` w każdej osi - symuluje to błędne trafienia
    promienia lasera w obiekty spoza mierzonej powierzchni.
    """
    liczba = int(round(len(chmura) * odsetek))
    if liczba == 0:
        return chmura

    indeksy = rng.choice(len(chmura), size=liczba, replace=False)
    dol = chmura.min(axis=0) - zasieg
    gora = chmura.max(axis=0) + zasieg
    chmura[indeksy] = rng.uniform(dol, gora, size=(liczba, 3))
    return chmura


def zapisz_xyz(chmura, sciezka):
    """Zapisuje chmurę do pliku tekstowego .xyz (kolumny: x y z)."""
    np.savetxt(sciezka, chmura, fmt="%.4f", delimiter=" ")
    print(f"  zapisano {len(chmura):>5d} pkt -> {os.path.relpath(sciezka, KATALOG_WYJSCIOWY)}")


def narysuj(chmura, tytul, sciezka, kolor="tab:blue"):
    """Rysuje chmurę 3D i zapisuje ją do pliku PNG."""
    fig = plt.figure(figsize=(7, 6))
    osie = fig.add_subplot(111, projection="3d")
    osie.scatter(chmura[:, 0], chmura[:, 1], chmura[:, 2], s=3, c=kolor, alpha=0.7)

    # proporcje 1:1:1 - inaczej walec wygląda jak elipsoida
    zakres = [np.ptp(chmura[:, o]) for o in range(3)]
    osie.set_box_aspect([z / max(zakres) for z in zakres])
    for osia, nazwa in zip((osie.xaxis, osie.yaxis, osie.zaxis), ("X", "Y", "Z")):
        osia.label.set_text(nazwa)

    osie.set_title(tytul)
    fig.tight_layout()
    fig.savefig(sciezka, dpi=120)
    plt.close(fig)
    print(f"  zapisano wykres -> {os.path.relpath(sciezka, KATALOG_WYJSCIOWY)}")


# --------------------------------------------------------------------------------------
# a) płaska powierzchnia pozioma
# --------------------------------------------------------------------------------------
def chmura_powierzchni_poziomej(dlugosc, szerokosc, liczba_punktow,
                                wysokosc=0.0, sigma=0.02, odsetek_zaklocen=0.0, zasieg_zaklocen=10.0, rng=None):
    """Chmura punktów na płaskiej POZIOMEJ powierzchni o zadanej długości i szerokości.

    Współrzędne X i Y losowane są jednostajnie z obrysu powierzchni (w znormalizowanym
    układzie ze środkiem w początku układu współrzędnych), a Z jest stałe (`wysokosc`)
    z nałożonym szumem normalnym N(0, sigma) - model grubości warstwy/skany.
    """
    rng = rng if rng is not None else np.random.default_rng(SEED)

    x = rng.uniform(-dlugosc / 2.0, dlugosc / 2.0, liczba_punktow)
    y = rng.uniform(-szerokosc / 2.0, szerokosc / 2.0, liczba_punktow)
    z = wysokosc + rng.normal(0.0, sigma, liczba_punktow)

    chmura = np.column_stack((x, y, z))
    return dodaj_zaklocenia(chmura, odsetek_zaklocen, zasieg_zaklocen, rng)


# --------------------------------------------------------------------------------------
# b) płaska powierzchnia pionowa
# --------------------------------------------------------------------------------------
def chmura_powierzchni_pionowej(szerokosc, wysokosc, liczba_punktow,
                                glebokosc=0.0, sigma=0.02, odsetek_zaklocen=0.0, zasieg_zaklocen=10.0, rng=None):
    """Chmura punktów na płaskiej PIONOWEJ powierzchni o zadanej szerokości i wysokości.

    Powierzchnia jest równoległa do płaszczyzny XOZ, czyli stała współrzędna Y
    (`glebokosc`) wyznacza jej położenie w głąb sceny; zmieniane są X (szerokość)
    i Z (wysokość). Odchylenie od płaszczyzny - szum normalny w osi Y.
    """
    rng = rng if rng is not None else np.random.default_rng(SEED)

    x = rng.uniform(-szerokosc / 2.0, szerokosc / 2.0, liczba_punktow)
    y = glebokosc + rng.normal(0.0, sigma, liczba_punktow)
    z = rng.uniform(0.0, wysokosc, liczba_punktow)

    chmura = np.column_stack((x, y, z))
    return dodaj_zaklocenia(chmura, odsetek_zaklocen, zasieg_zaklocen, rng)


# --------------------------------------------------------------------------------------
# c) powierzchnia cylindryczna
# --------------------------------------------------------------------------------------
def chmura_powierzchni_cylindrycznej(promien, wysokosc, liczba_punktow,
                                     srodek=(0.0, 0.0), sigma=0.02,
                                     luk=2.0 * np.pi, odsetek_zaklocen=0.0, zasieg_zaklocen=10.0, rng=None):
    """Chmura punktów na boku walca o zadanym promieniu i ograniczonej wysokości.

    Parametryzacja kątowa: kąt losowany jednostajnie z [0, luk), wysokość Z z [0, wysokosc).
    Promień jest perturbowany szumem normalnym wzdłuż normalnej powierzchni
    (kierunek radialny), więc chmura ma skończoną "grubość", ale nie jest
    płaska - odległość punktów od dowolnej płaszczyzny jest duża.
    """
    rng = rng if rng is not None else np.random.default_rng(SEED)

    kat = rng.uniform(0.0, luk, liczba_punktow)
    wys = rng.uniform(0.0, wysokosc, liczba_punktow)
    promien_zaszumiony = promien + rng.normal(0.0, sigma, liczba_punktow)

    x = srodek[0] + promien_zaszumiony * np.cos(kat)
    y = srodek[1] + promien_zaszumiony * np.sin(kat)
    z = wys

    chmura = np.column_stack((x, y, z))
    return dodaj_zaklocenia(chmura, odsetek_zaklocen, zasieg_zaklocen, rng)


# --------------------------------------------------------------------------------------
# podsumowanie
# --------------------------------------------------------------------------------------
def podsumowanie(nazwa, chmura):
    dol = chmura.min(axis=0)
    gora = chmura.max(axis=0)
    print(f"  {nazwa:<22} liczba punktów: {len(chmura):>5d}")
    for o, (a, b) in enumerate(zip(dol, gora)):
        print(f"      oś {'XYZ'[o]}: [{a:9.2f} ... {b:9.2f}]  (zakres {b - a:8.2f})")


def main():
    os.makedirs(KATALOG_CHMUR, exist_ok=True)
    os.makedirs(KATALOG_WYKRESOW, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("Laboratorium 1 - generowanie chmur punktów 3D (Bartosz Wachowicz)\n")

    # a) podłoga: 400 x 300, na wysokości z = 0
    pozioma = chmura_powierzchni_poziomej(dlugosc=400.0, szerokosc=300.0, liczba_punktow=1500,
                                          wysokosc=0.0, sigma=0.5, odsetek_zaklocen=0.02, rng=rng)
    # b) ściana: szerokość 300, wysokość 250, stałe y = 0
    pionowa = chmura_powierzchni_pionowej(szerokosc=300.0, wysokosc=250.0, liczba_punktow=1500,
                                          glebokosc=0.0, sigma=0.5, odsetek_zaklocen=0.02, rng=rng)
    # c) słupek: promień 70, wysokość 200, oś w punkcie (0, 0)
    waliec = chmura_powierzchni_cylindrycznej(promien=70.0, wysokosc=200.0, liczba_punktow=1500,
                                              srodek=(0.0, 0.0), sigma=0.5, odsetek_zaklocen=0.02, rng=rng)

    for nazwa, plik, chmura, kolor in (
            ("powierzchnia pozioma", "plaska_pozioma.xyz", pozioma, "tab:blue"),
            ("powierzchnia pionowa", "plaska_pionowa.xyz", pionowa, "tab:orange"),
            ("powierzchnia cylindryczna", "waliec.xyz", waliec, "tab:green"),
    ):
        podsumowanie(nazwa, chmura)
        zapisz_xyz(chmura, os.path.join(KATALOG_CHMUR, plik))
        narysuj(chmura, f"Chmura punktów - {nazwa}",
                os.path.join(KATALOG_WYKRESOW, plik.replace(".xyz", ".png")), kolor)

    # --- chmura zbiorcza (dane wejściowe laboratorium 2) -------------------------------
    # trzy obiekty rozstawione są tak, aby tworzyły rozłączne grupy punktów:
    #   podłoga pozostaje w środku sceny, ściana jest przesunięta wzdłuż Y,
    #   słupek - wzdłuż X (z obniżoną podstawą, żeby nie nachodził na podłogę).
    zbiorcza = np.vstack((
        pozioma + [0.0, 0.0, 0.0],
        pionowa + [0.0, 450.0, 0.0],
        waliec + [-550.0, -100.0, 0.0],
    ))
    print()
    podsumowanie("chmura zbiorcza", zbiorcza)
    zapisz_xyz(zbiorcza, os.path.join(KATALOG_CHMUR, "chmura_zbiorcza.xyz"))
    narysuj(zbiorcza, "Chmura zbiorcza - 3 powierzchnie wzorcowe (dane do laboratorium 2)",
            os.path.join(KATALOG_WYKRESOW, "chmura_zbiorcza.png"), "tab:purple")

    print("\nZakończono. Pliki .xyz można otworzyć w programie CloudCompare (File -> Open).")


if __name__ == "__main__":
    main()
