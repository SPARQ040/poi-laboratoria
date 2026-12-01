# Laboratorium 1 — Generowanie chmur punktów 3D

**Programowanie w obliczeniach inteligentnych** (Politechnika Łódzka)
Autor: **Bartosz Wachowicz** · nr indeksu: **263952** · prowadzący: dr hab. inż. Artur Klepaczko

---

## Cel ćwiczenia

Zapoznanie ze środowiskiem uruchomieniowym Pythona oraz pracą ze zdalnym repozytorium Git,
a następnie napisanie funkcji generujących **chmury punktów położonych w przestrzeni 3D** na
trzech powierzchniach wzorcowych i zapisywanie ich do plików tekstowych `xyz`.

## Środowisko

| element | wersja / opis |
|---------|---------------|
| Python | 3.12 |
| numpy | 2.5 |
| matplotlib | 3.11 (wizualizacje 3D zapisywane do PNG) |
| Git | repozytorium wersjonujące kod ćwiczenia |
| CloudCompare | docelowy podgląd plików `.xyz` (opcjonalnie) |

Instalacja zależności:

```bash
pip install -r requirements.txt
```

## Układ odniesienia

Przyjęto konwencję zgodną z instrukcją: **oś Z jest pionowa** (skierowana w górę),
osie **X** i **Y** leżą w płaszczyźnie poziomej.

| powierzchnia | współrzędne zmieniane | współrzędna stała |
|---|---|---|
| płaska **pozioma** | `X` (długość), `Y` (szerokość) | `Z = wysokosc` |
| płaska **pionowa** | `X` (szerokość), `Z` (wysokość) | `Y = glebokosc` |
| **cylindryczna** | kąt `θ` → `X`, `Y`; `Z` (wysokość) | promień `R` (oś równoległa do `Z`) |

## Wykonanie — punkty instrukcji

Punkty 1.–4. instrukcji (instalacja Anacondy / PyCharma, założenie konta Git,
utworzenie projektu przez *Get from Version Control*) dotyczą konfiguracji środowiska —
efekt to niniejsze repozytorium Git.

### Zadanie 5 — funkcje generujące chmury

W pliku [`lab1_chmury.py`](lab1_chmury.py) zaimplementowano trzy generatory. Każdy przyjmuje
liczbę punktów, parametry geometryczne, odchylenie standardowe szumu `sigma`, odsetek
outlierów oraz generator losowy `rng` — daje to pełną powtarzalność wyników (`SEED = 263952`):

```python
chmura_powierzchni_poziomej(dlugosc, szerokosc, liczba_punktow, wysokosc, sigma, ...)
chmura_powierzchni_pionowej(szerokosc, wysokosc, liczba_punktow, glebokosc, sigma, ...)
chmura_powierzchni_cylindrycznej(promien, wysokosc, liczba_punktow, srodek, sigma, luk, ...)
```

* **Pozioma** — `X`, `Y` z rozkładu jednostajnego w obrębie obrysu, `Z = const + N(0, sigma)`.
* **Pionowa** — `X` i `Z` z rozkładu jednostajnego, `Y = const + N(0, sigma)`.
* **Cylindryczna** — parametryzacja kątowa `θ ~ U(0, 2π)`, `Z ~ U(0, H)`, a promień
  perturbowany jest szumem **wzdłuż normalnej powierzchni** (kierunek radialny),
  czyli `x = (R + N(0, sigma))·cos θ`, `y = (R + N(0, sigma))·sin θ`.

Punkty celowo **nie są idealnie analityczne**: 2 % z nich to outliery (symulacja błędnych
trafień promienia lasera w obiekty spoza mierzonej powierzchni), a każda powierzchnia ma
skończoną „grubość" (`sigma = 0,5`). Tak przygotowana chmura jest dopiero właściwym
materiałem dla algorytmu RANSAC z laboratorium 2 — bez szumu każda płaszczyzna pasowałaby
idealnie i nie byłoby czego odrzucać.

### Zadanie 6 — zapis do plików `xyz` i wizualizacja

```bash
python lab1_chmury.py
```

Skrypt tworzy katalog `chmury/` (chmury w formacie ASCII, wiersz = `x y z`)
oraz `wykresy/` (rzuty 3D matplotlib w proporcjach osi 1 : 1 : 1):

| plik | zawartość |
|---|---|
| `chmury/plaska_pozioma.xyz` | podłoga 400 × 300, `z = 0`, 1500 pkt |
| `chmury/plaska_pionowa.xyz` | ściana 300 × 250, `y = 0`, 1500 pkt |
| `chmury/waliec.xyz` | słupek `R = 70`, `H = 200`, oś przez `(0, 0)`, 1500 pkt |
| `chmury/chmura_zbiorcza.xyz` | wszystkie 3 obiekty rozstawione w scenie, 4500 pkt |

Plik `chmura_zbiorcza.xyz` jest **danymi wejściowymi do laboratorium 2** — obiekty
przesunięto tak (podłoga w środku sceny, ściana o `+450` wzdłuż `Y`, słupek o `-550`
wzdłuż `X`), aby tworzyły rozłączne grupy punktów możliwe do wyznaczenia
przez k-średnie i DBSCAN.

## Wyniki

Zakresy wygenerowanych chmur (zrzut ze `stdout` skryptu):

```
powierzchnia pozioma        X: [-199,51 ... 199,10]  Y: [-149,82 ... 150,04]  Z: [-11,24 ... 10,78]
powierzchnia pionowa        X: [-153,44 ... 153,39]  Y: [ -11,41 ...   8,72]  Z: [ -8,84 ... 258,65]
powierzchnia cylindryczna   X: [ -73,44 ...  75,84]  Y: [ -77,66 ...  79,43]  Z: [ -9,90 ... 208,70]
chmura zbiorcza             X: [-623,44 ... 199,10]  Y: [-177,66 ... 458,72]  Z: [-11,24 ... 258,65]
```

Kontrola poprawności modeli — mediana odchylenia od powierzchni wzorcowej jest bliska
przyjętemu `sigma = 0,5`, więc chmury faktycznie leżą na zadanych powierzchniach:

| chmura | miera | wartość |
|---|---|---|
| pozioma | mediana \|z\| | 0,33 |
| pionowa | mediana \|y\| | 0,34 |
| cylindryczna | mediana \|\|r\| − 70\| | 0,34 |

Rzuty 3D wygenerowanych chmur:

| pozioma | pionowa | walec | zbiorcza |
|---|---|---|---|
| ![pozioma](wykresy/plaska_pozioma.png) | ![pionowa](wykresy/plaska_pionowa.png) | ![walec](wykresy/waliec.png) | ![zbiorcza](wykresy/chmura_zbiorcza.png) |

Pliki `.xyz` można dodatkowo otworzyć w programie CloudCompare (`File -> Open`),
np. w celu wykonania przekroju poprzecznego chmury.

## Wnioski

Modelowanie chmur przez losowanie współrzędnych z rozkładów jednostajnych (wzdłuż
powierzchni) i normalnych (prostopadle do powierzchni) pozwala tanim kosztem otrzymać
realistyczne dane pomiarowe o regulowanej jakości — zmieniając `sigma` i
`odsetek_zaklocen` symulujemy zarówno skan bardzo dokładny, jak i silnie zakłócony.
Istotne było rozdzielenie *generowania* obiektów od ich *rozmieszczania* w scenie:
te same funkcje tworzą zarówno pojedyncze chmury (wygodny podgląd w CloudCompare),
jak i zbiorczą chmurę wieloobiektową wykorzystywaną dalej w ćwiczeniu 2.
