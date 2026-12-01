# Laboratorium 2 — Dopasowywanie płaszczyzn do chmur punktów metodą RANSAC

**Programowanie w obliczeniach inteligentnych** (Politechnika Łódzka)
Autor: **Bartosz Wachowicz** · nr indeksu: **263952** · prowadzący: dr hab. inż. Artur Klepaczko

---

## Cel ćwiczenia

Zapoznanie się z algorytmem dopasowania powierzchni (płaskich i cylindrycznych) do chmur
punktów w przestrzeni 3D: własna implementacja **RANSAC**, segmentacja chmury na rozłączne
obiekty (**k-średnie** oraz **DBSCAN**) i klasyfikacja wyznaczonych powierzchni.

## Środowisko

Python 3.12 · numpy 2.5 · scikit-learn 1.9 · pyransac3d 0.7 · matplotlib 3.11

```bash
pip install -r requirements.txt
python lab2_ransac.py
```

## Dane wejściowe

`dane/chmura_zbiorcza.xyz` — chmura 4500 punktów wygenerowana skryptem z laboratorium 1
([`../Lab 1/lab1_chmury.py`](../Lab 1/lab1_chmury.py)). Zawiera trzy powierzchnie wzorcowe
rozesłane w scenie, dzięki czemu tworzą rozłączne grupy punktów:

| obiekt | geometria | liczba punktów |
|---|---|---|
| podłoga (płaszczyzna pozioma) | 400 × 300, `z ≈ 0` | 1500 |
| ściana (płaszczyzna pionowa) | 300 × 250, `y ≈ 450` | 1500 |
| słupek (powierzchnia cylindryczna) | `R = 70`, `H = 200`, oś `‖ Z` | 1500 |

Każda chmura zawiera 2 % outlierów i „grubość" `σ = 0,5` — nie jest więc idealnie
analityczna i RANSAC ma co odrzucać.

## Realizacja punktów instrukcji

### Pkt 2 — wczytanie pliku `xyz` modułem `csv`

```python
def wczytaj_xyz(sciezka):
    with open(sciezka, newline="") as plik:
        for wiersz in csv.reader(plik, delimiter=" "):
            ...
```
Plik `xyz` traktowany jest jak CSV ze separatorem-spacją; pomijane są wiersze puste
i komentarze (`#`). Odczytano **4500 punktów**, obrys sceny
`X: [-623,44 … 199,10]`, `Y: [-177,66 … 458,72]`, `Z: [-11,24 … 258,65]`.

### Pkt 1 — własna implementacja RANSAC

`dopasuj_plaszczyzne_ransac(chmura, prog_inliera=1,0, liczba_iteracji=2000)`:

1. **Pętla prób** — losujemy 3 różne punkty; `n = (p₂−p₁) × (p₃−p₁)` (odrzucamy trójki
   współliniowe, `‖n‖ < 10⁻⁹`), `d = −n·p₁`,
2. **Konsensus** — zliczamy punkty spełniające `|n·p + d| < 1,0` i zatrzymujemy model
   z największą liczbą inlierów,
3. **Doszacowanie** — model końcowy liczony jest metodą najmniejszych kwadratów (SVD
   macierzy scentrowanych inlierów), ponieważ pojedyncza trójka punktów jest silnie
   obarczona błędem losowym, a SVD daje płaszczyznę średniokwadratową,
4. Normalna jest określona z dokładnością do znaku, więc umownie przyjmujemy `n_z ≥ 0`.

### Pkt 3 i 4 — k-średnie (k = 3) + RANSAC dla każdej chmury

| klaster | wektor normalny `[nx, ny, nz]` | `d` | inlierzy | śr. / mediana odległości | decyzja |
|---|---|---|---|---|---|
| 0 | `[-0,0001; −1,0000; 0,0002]` | 449,98 | 93,9 % | 0,518 / **0,342** | płaszczyzna **PIONOWA** |
| 1 | `[0,7478; 0,6640; 0,0007]` | 408,21 | 6,7 % | 68,090 / **67,966** | **to NIE jest płaszczyzna** |
| 2 | `[-0,0001; −0,0000; 1,0000]` | −0,01 | 94,1 % | 0,504 / **0,327** | płaszczyzna **POZIOMA** |

Kryterium „czy chmura jest płaszczyzną" to **mediana** odległości punktów od wyznaczonej
płaszczyzny (próg `1,5` j. sceny) — w przeciwieństwie do średniej jest odporna na outliery,
które w chmurze poziomej/pionowej podnoszą średnią do ~0,5. Kierunek wynika z `|n_z|`:
`|n_z| > 0,9` → pozioma, `|n_z| < 0,3` → pionowa. W klastrze cylindrycznym dopasowana
płaszczyzna „przechodzi przez środek słupka", ale mediana odległości ~68 j. (rząd promienia)
jednoznacznie dyskwalifikuje model płaski.

### Pkt 5 i 6 — DBSCAN + `pyransac3d`

`DBSCAN(eps = 25, min_samples = 5)` zwraca 3 klastry oraz **5 punktów szumu** (outliery
odrzucone, a nie przydzielone na siłę do grupy — przewaga nad k-średnimi).

| klaster DBSCAN | wektor normalny `[nx, ny, nz]` | inlierzy | mediana odległości | decyzja |
|---|---|---|---|---|
| 0 | `[0,0003; 0,0007; 1,0000]` | 94,2 % | 0,329 | płaszczyzna **POZIOMA** |
| 1 | `[−0,0001; −1,0000; 0,0007]` | 93,7 % | 0,364 | płaszczyzna **PIONOWA** |
| 2 | `[0,7037; 0,7105; 0,0054]` | 6,4 % | 68,273 | **to NIE jest płaszczyzna** |

Porównanie obu ścieżek — kolejność klastrów jest oczywiście inna, ale **decyzje są identyczne**:

| obiekt | k-średnie + własny RANSAC | DBSCAN + pyransac3d |
|---|---|---|
| podłoga | płaszczyzna POZIOMA | płaszczyzna POZIOMA |
| ściana | płaszczyzna PIONOWA | płaszczyzna PIONOWA |
| słupek | brak płaszczyzny (waliec) | brak płaszczyzny (waliec) |

### Weryfikacja dodatkowa: dopasowanie walca

Aby dowieść, że trzeci obiekt jest powierzchnią cylindryczną (a nie np. pochyłą płaszczyzną),
do klastra nieplaskiego dopasowano walec funkcją `pyransac3d.Cylinder()`:

```
promień = 70,09 j. sceny (oczekiwany 70,0), oś walca = [−0,01; 0,06; 1,00]
```

Otrzymany promień zgadza się z zadaniem w laboratorium 1 (`R = 70`), a oś walca jest w przybliżeniu równoległa
do osi `Z` — model cylindryczny potwierdzony.

## Wykresy

Segmentacje oraz dopasowania (półprzezroczysta siatka = wyznaczona płaszczyzna, czarna strzałka =
wektor normalny):

| k-średnie | DBSCAN (× = szum) | RANSAC – podłoga | RANSAC – ściana | RANSAC – słupek |
|---|---|---|---|---|
| ![km](wykresy/kmeans_klastery.png) | ![db](wykresy/dbscan_klastery.png) | ![p](wykresy/kmeans_ransac_2.png) | ![w](wykresy/kmeans_ransac_0.png) | ![w](wykresy/kmeans_ransac_1.png) |

Pozostałe rysunki w katalogu [`wykresy/`](wykresy/).

## Wnioski

* RANSAC poprawnie odzyskuje orientację obu płaszczyzn mimo szumu i punktów odstających.
  Mediany odległości rzędu 0,33–0,36 są zgodne ze skalą szumu `σ = 0,5` wprowadzonemu w ćwiczeniu 1.
* Sama płaszczyzna dopasowana do słupka istnieje (algorytm zawsze zwróci „najlepsze"
  przybliżenie), dlatego konieczne jest kryterium jakości — mediana odległości lub udział
  inlierów odróżniają powierzchnię płaską od nieplaskiej.
* k-średnie wymagają z góry znanego `k` i przypisują outliery do najbliższego klastra;
  DBSCAN nie wymaga podawania liczby grup i wyraźnie oznacza punkty szumu, natomiast jest
  wrażliwy na dobór `eps` (dla `eps = 15` odrzucił 23 punkty, dla `eps = 40` zaczął łączyć
  obiekty).
* Własna implementacja i `pyransac3d` dają te same decyzje o typie powierzchni; dodatkowo biblioteka pozwala
  dopasować walca, co pozwoliło zweryfikować trzeci przypadek.
