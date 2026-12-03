# sparrow 🐦

Mnożenie macierzy rzadkiej przez wektor (SpMV, y = A·x) i przez drugą macierz rzadką (SpMM, C = A·B)
na GPU w CUDA, w formatach COO, CSR i CSC. Każdy wynik jest sprawdzany z wersją na CPU, mierzony
i porównany z biblioteką NVIDII cuSPARSE. Dane są generowane albo wczytywane z plików tekstowych COO,
a wynik można zapisać do pliku w tym samym formacie.

---

## 1. Problem

Macierz rzadka to taka, w której prawie wszystkie elementy są zerami, np. 500 000 × 500 000 z kilkunastoma
niezerami w wierszu. Trzymanie jej w całości (1 TB) nie ma sensu, więc zapisuje się tylko niezera i ich
położenie. Mnożenie y = A·x to dla każdego wiersza i suma y[i] = Σ a_ij · x_j, liczona tylko po niezerach.

Dlaczego to trudne dla GPU: na jedno niezero przypadają tylko 2 działania (mnożenie i dodawanie), ale aż
3 odczyty z pamięci (wartość, indeks kolumny i element x, razem 12 bajtów). To ok. 0,17 działania na bajt,
więc o czasie decyduje przepustowość pamięci, a nie moc obliczeniowa (problem *memory-bound*). GPU pomaga,
bo ma dużo szybszą pamięć niż CPU (RTX 5070: 672 GB/s, nasz CPU: rzędu 100 GB/s).

Memory-bound wyznacza sufit: kernel nie może trwać krócej niż liczba bajtów / przepustowość pamięci.
Najprościej myśleć o tym tak:

> czas ≈ ile bajtów naprawdę przenosimy / jak sprawnie wykorzystujemy przepustowość

W macierzy gęstej obie rzeczy są proste, bo adresy wynikają z kodu (`i * n + j`). W rzadkiej są trudne, bo
adresy wynikają z danych (`x[col[e]]`, gdzie `col` może być dowolne).

Ile bajtów:
- **Rozmiar formatu.** COO to 12 B na niezero, CSR i CSC 8 B, bo zamiast tablicy `row` jest krótkie `row_ptr`.
- **Cache.** Element x, który już leży w pamięci podręcznej L2, nie idzie z pamięci drugi raz. Stąd macierze
  pasmowe są szybsze (sąsiednie wiersze czytają te same x) i stąd „ponad 100%” przy macierzy, która cała
  mieści się w L2.

Jak sprawnie:
- **Odczyty łączone (coalescing):** ile z przeczytanego idzie do kosza. Pamięć oddaje dane kawałkami
  po 32 B; gdy 32 wątki warpu czytają sąsiednie adresy, przydaje się każdy bajt, gdy porozrzucane,
  większość kawałka się marnuje.
- **Podział pracy:** czy jest dość wątków, które pytają pamięć. Wątki bez pracy nie pytają, a warp czeka na
  wątek z najdłuższym wierszem.
- **`atomicAdd`:** czekanie w kolejce. Gdy kilka wątków dodaje naraz do tego samego y[i], dodawania idą po
  kolei, jedno po drugim (bez `atomicAdd` część wyników by przepadła).

Reszta to drobiazgi albo rzeczy spoza kernela: samo uruchomienie kernela kosztuje kilka µs (widać przy małym
przykładzie), a kopiowanie przez PCIe to osobny etap.

Jak mierzymy: czas kernela przez `cudaEvent` (średnia ze 100 uruchomień SpMV i 20 SpMM, po rozgrzewce),
czas CPU zegarem systemowym. Z czasu liczymy:
- GFLOP/s: 2·nnz / t (w SpMM 2·liczba iloczynów a_ik·b_kj / t);
- % przepustowości teoretycznej (*% peak*): ile z możliwości pamięci wykorzystaliśmy (wzory z wykładu,
  Part 2). Najkrótszy możliwy czas to najmniejsza liczba bajtów do przeczytania i zapisania (każda tablica
  raz) / przepustowość teoretyczna karty; % peak = ten czas / zmierzony czas. Np. 266 MB przy 672 GB/s to
  co najmniej 0,40 ms, a CSR vector trwał 0,70 ms, więc wykorzystał 57%.

Osobno mierzone są etapy: generowanie lub wczytanie danych, konwersje formatów, kopiowanie na GPU, kernel,
kopiowanie wyniku i zapis wyniku do pliku.

---

## 2. Formaty

Każdy format to kilka osobnych tablic (*Structure of Arrays*): wątki czytające kolejne elementy trafiają
w kolejne adresy. Ten sam układ ma cuSPARSE, więc dostaje on nasze tablice bez kopiowania. Indeksy `int`,
wartości `float`.

Przykład: `data/example_A.csv` (5 × 4, 7 niezer, czwarty wiersz, czyli wiersz 3, pusty):

```
        [ 1.0   .    .  -3.0 ]
        [  .    .   2.0   .  ]
    A = [ 1.5  4.0   .    .  ]
        [  .    .    .    .  ]
        [  .  -1.0   .   5.0 ]

COO  row     = 0 0 1 2 2 4 4         jedna trójka (wiersz, kolumna, wartość) na niezero,
     col     = 0 3 2 0 1 1 3         posortowane po wierszu
     val     = 1 -3 2 1.5 4 -1 5

CSR  row_ptr = 0 2 3 5 5 7           wiersz i to pozycje row_ptr[i] .. row_ptr[i+1]-1
     col     = 0 3 2 0 1 1 3
     val     = 1 -3 2 1.5 4 -1 5

CSC  col_ptr = 0 2 4 5 7             to samo, ale kolumnami
     row     = 0 2 2 4 1 0 4
     val     = 1 1.5 4 -1 2 -3 5
```

CSR i CSC powstają z COO na CPU: liczymy niezera w każdym wierszu (kolumnie), a suma prefiksowa tych liczb
daje `row_ptr` (`col_ptr`).

---

## 3. Kernele SpMV

| wariant | podział pracy | plus | minus |
|---|---|---|---|
| COO | wątek na niezero, `atomicAdd(&y[row], val * x[col])` | praca podzielona idealnie równo, niezależnie od długości wierszy | każde niezero to `atomicAdd`; przy długim wierszu wiele wątków czeka na ten sam y[i] |
| CSR scalar | wątek na wiersz, ta sama pętla co na CPU | bez `atomicAdd` (każdy wątek pisze swój y[i]); świetny dla krótkich wierszy | sąsiednie wątki czytają odległe adresy (brak coalescingu); warp czeka na najdłuższy wiersz |
| CSR vector | warp na wiersz: wątek l bierze niezera l, l+32, l+64..., na końcu suma 32 wyników przez `__shfl_down_sync` | warp czyta 32 sąsiednie niezera naraz, bez `atomicAdd` | przy wierszu krótszym niż 32 większość wątków nie ma pracy |
| CSC | wątek na kolumnę: czyta x[c] raz i dla każdego niezera kolumny robi `atomicAdd` do y[row] | x czytane raz i po kolei | `atomicAdd` i odczyty niełączone; mało wątków, gdy kolumn jest mało |

Bloki po 256 wątków. W COO i CSC y jest zerowane przed każdym uruchomieniem, a zerowanie wlicza się do czasu.

---

## 4. Kernele SpMM (A i B rzadkie, C gęste)

Idea (algorytm Gustavsona): wiersz i macierzy C to suma wierszy macierzy B ważonych niezerami wiersza i
macierzy A, C[i][:] = Σ_k a_ik · B[k][:]. To SpMV, w którym zamiast jednej liczby x[k] jest cały rzadki
wiersz k macierzy B. Tak samo liczy wersja CPU, trzema pętlami:

```
for i in wiersze A:                       // pętla 1
    for a_ik in wiersz i macierzy A:      // pętla 2
        for b_kj in wiersz k macierzy B:  // pętla 3
            C[i][j] += a_ik · b_kj
```

Każdy kernel rozdaje te pętle inaczej. Jednostka, która niesie cały wiersz B (albo całą kolumnę A), dostaje
warp, a jego 32 wątki dzielą się tym wierszem tak jak w CSR vector w SpMV (wątek l bierze elementy l, l+32,
l+64, ...). Nazwy scalar i vector znaczą to samo co w SpMV: wiersz wyniku należy do jednego wątku albo do
jednego warpu.

| wariant | kto co dostaje | co dzielą wątki warpu | plus | minus |
|---|---|---|---|---|
| COO | warp na niezero a_ik | wiersz k macierzy B, szukany binarnie (COO nie ma `row_ptr`) | równy podział pracy, najwięcej warpów | `atomicAdd` do C (wiersz i współdzielą warpy wszystkich a_ik z tego wiersza) i wyszukiwanie w B |
| CSR scalar | wątek na wiersz i; pętle 2 i 3 po kolei, jak na CPU | nic | prosty, bez `atomicAdd` | jeden wątek sam liczy cały wiersz C: brak coalescingu, mało wątków, przy długich wierszach B bardzo wolny |
| CSR vector | warp na wiersz i macierzy A (i zarazem C); niezera a_ik tego wiersza cały warp przerabia po kolei | wiersz k macierzy B dla bieżącego a_ik | odczyty łączone, bez `atomicAdd` (wiersz i pisze tylko ten warp) | krótkie wiersze B zostawiają wątki bez pracy; a_ik po kolei |
| CSC | warp na niezero b_kj; liczymy kolumnami, C[:,j] = Σ_k b_kj · A[:,k]; kolumna j szukana binarnie w `col_ptr` | kolumna k macierzy A | lustro COO (role A i B zamienione), równy podział pracy | `atomicAdd` i zapisy w dół kolumny C, rozrzucone po wielu wierszach |

CSR vector jednym warpem, dla wiersza i:

```
a_i0  →  32 wątki dzielą wiersz 0 macierzy B  →  dopisują do wiersza i macierzy C
__syncwarp()
a_i3  →  32 wątki dzielą wiersz 3 macierzy B  →  dopisują do wiersza i macierzy C
__syncwarp()
...
```

W obrębie jednego a_ik wątki piszą w różne kolumny C (wiersz B ma różne kolumny), więc nie kolidują. Następne
a_ik może jednak kazać innemu wątkowi pisać w tę samą komórkę, dlatego `__syncwarp()` czeka, aż cały warp
skończy poprzednie.

---

## 5. Co jest inaczej niż w dokumentacji wstępnej

Dokumentacja wstępna: [docs/preliminary-documentation.pdf](docs/preliminary-documentation.pdf).

- Druga macierz jest rzadka, więc SpMM jest napisane od nowa: zamiast bloków 32 × 8 z gęstą B
  są 4 warianty opisane w punkcie 4.
- Wynik C jest gęsty, bo iloczyn rzadkich macierzy szybko się zagęszcza (zmierzone: A 1% × B 10% daje C
  wypełnione w 63%; wiersz C to suma ok. 10 losowych wierszy B, więc kolumna zostaje pusta z
  prawdopodobieństwem 0,9¹⁰ ≈ 35%; przykładowe MC2·MR2 prowadzącego to dwie macierze po 1024 niezera i C
  w całości niezerowe), a gęste C liczy się w jednym przebiegu. Do pliku C trafia w formacie COO: zamiana jest
  częścią zapisu wyniku. Koszt tej decyzji: pamięć rośnie z rozmiarem C (n·p), a nie z liczbą jego niezer, więc
  bardzo duże i bardzo rzadkie C (np. 1M × 1M) się nie zmieści. Do takich danych służy rzadki wynik
  dwuprzebiegowy (najpierw liczba niezer w każdym wierszu C, potem wartości), czyli to, co robi cuSPARSE SpGEMM,
  z którym się porównujemy.
- cuSPARSE w SpMM to funkcja SpGEMM, która daje rzadkie C, bo `cusparseSpMM` z dokumentacji wymaga gęstej B.
- GFLOP/s w SpMM liczone są z liczby iloczynów a_ik·b_kj, a nie z 2·nnz·p (tamten wzór był dla gęstej B).
- Dane można wczytać z plików tekstowych w formacie COO podanym przez prowadzącego, a wynik (y albo C)
  jest zapisywany do pliku w tym samym formacie.
- Wywołanie jak w dokumentacji, plus tryb `file` (pliki z danymi i plik na wynik), opcjonalny `paramB`
  i uruchomienie bez argumentów (wszystkie testy).

---

## 6. Wyniki

Karty: RTX 5070 (48 SM, 672 GB/s, L2 48 MB, CUDA 13.0, komputer domowy) i Tesla T4 (40 SM, 320 GB/s, L2 4 MB,
CUDA 12.6, gpunode3). CPU: na każdej maszynie jeden wątek (wersja sekwencyjna). Wszystkie liczby pochodzą
z `./sparrow` bez argumentów, wszystkie 127 sprawdzeń z CPU przeszło na obu kartach. Pełne wypisy tych
uruchomień są w katalogu `results/`:

- `results/rtx5070.txt` - RTX 5070,
- `results/t4.txt` - Tesla T4 na gpunode3.

Jak je powtórzyć, opisuje punkt 7 („Zapis wyników do `results/`”). Czasy na tej samej karcie różnią się między
uruchomieniami o kilka, czasem kilkanaście procent (czasy CPU na gpunode3 bardziej, bo to maszyna współdzielona).

> **Uwaga do porównania z cuSPARSE.** To, że w części przypadków jesteśmy szybsi, nie znaczy, że pokonaliśmy
> bibliotekę. Nasze macierze są regularne (wszystkie wiersze mają podobną liczbę niezer), czyli to łatwy
> przypadek, w którym proste kernele działają dobrze, a w SpMV wszyscy dochodzimy do tego samego sufitu
> przepustowości pamięci. Na macierzach nieregularnych, z kilkoma bardzo długimi wierszami, różnica byłaby
> najpewniej wyraźna na korzyść biblioteki: u nas taki wiersz liczy jeden warp (w CSR scalar jeden wątek),
> a cuSPARSE dzieli pracę według liczby niezer. W SpMM naszą przewagę daje gęste C: cuSPARSE liczy trudniejsze
> zadanie (rzadki wynik o nieznanym z góry rozmiarze).

> W README są tylko czasy. Pełne wyniki każdego wariantu (czas, GFLOP/s, GB/s, % peak, przyspieszenie
> względem CPU i czasy wszystkich etapów) program wypisuje sam po uruchomieniu `./sparrow`; dla obu kart są
> w `results/`.

Czasy jednego uruchomienia w ms, w każdej komórce **RTX 5070 / T4**. Pogrubiony jest najkrótszy czas w wierszu,
osobno dla każdej karty. Dla orientacji, ile przepustowości teoretycznej wykorzystują najszybsze warianty SpMV:

| karta | losowa, 65 niezer / wiersz | pasmowa, k = 32 |
|---|---|---|
| RTX 5070 | nasz CSR vector 57% | nasz CSR vector 86%, cuSPARSE 95% |
| T4 | nasz CSR vector 39% | nasz CSR vector 66%, cuSPARSE 71% |

Na T4 przy losowej macierzy jest wyraźnie mniej, bo rozrzucone odczyty x nie mieszczą się w jej małym L2
(obserwacja 3).

SpMV, różna gęstość: A losowa 500 000 × 500 000

| niezer / wiersz | CPU (mój / gpunode3) | COO | CSR scalar | CSR vector | CSC | cuSPARSE CSR |
|---|---|---|---|---|---|---|
| 3 | 3,5 / 15,0 | 0,039 / 0,165 | **0,035** / 0,130 | 0,167 / 0,851 | 0,036 / **0,127** | 0,057 / 0,177 |
| 9 | 5,0 / 30,7 | 0,143 / 0,762 | 0,111 / 0,428 | 0,179 / 0,836 | **0,109** / 0,543 | 0,152 / **0,367** |
| 17 | 6,6 / 51,7 | 0,367 / 1,643 | 0,223 / 0,952 | 0,258 / 0,770 | **0,205** / 2,041 | 0,250 / **0,639** |
| 33 | 10,5 / 95,2 | 1,101 / 3,272 | 0,491 / 2,366 | **0,374** / **1,234** | 0,433 / 6,503 | 0,478 / 1,246 |
| 65 | 18,5 / 178,9 | 3,190 / 7,135 | 1,083 / 5,287 | **0,699** / **2,150** | 0,932 / 17,502 | 0,931 / 2,362 |

SpMV, różne pasmo: A pasmowa 500 000 × 500 000, półszerokość pasma k (te same długości wierszy co wyżej)

| k (niezer / wiersz) | CPU (mój / gpunode3) | COO | CSR scalar | CSR vector | CSC | cuSPARSE CSR |
|---|---|---|---|---|---|---|
| 1 (3) | 0,6 / 5,9 | 0,014 / 0,101 | **0,010** / **0,073** | 0,149 / 0,559 | **0,010** / 0,086 | 0,018 / 0,104 |
| 4 (9) | 1,7 / 14,8 | 0,103 / 0,270 | **0,019** / **0,169** | 0,148 / 0,606 | 0,024 / 0,194 | 0,066 / 0,211 |
| 8 (17) | 3,4 / 22,2 | 0,297 / 0,711 | 0,132 / 0,381 | 0,304 / 0,641 | 0,133 / 0,519 | **0,126** / **0,357** |
| 16 (33) | 5,3 / 38,4 | 0,835 / 1,999 | 0,247 / 1,314 | 0,363 / 0,830 | 0,267 / 3,688 | **0,237** / **0,634** |
| 32 (65) | 11,2 / 70,3 | 2,271 / 6,141 | 0,576 / 3,139 | 0,462 / 1,259 | 0,662 / 8,710 | **0,416** / **1,169** |

SpMM, różna gęstość B: A 100 000 × 1000 (1M niezer) × B 1000 × 1000

| B: niezer / wiersz (wypełnienie C) | CPU (mój / gpunode3) | COO | CSR scalar | CSR vector | CSC | cuSPARSE (rzadkie C) |
|---|---|---|---|---|---|---|
| 1 (1%) | 30 / 104 | 1,46 / 5,57 | 1,05 / 3,31 | 0,98 / 2,87 | 1,03 / 3,13 | **0,23** / **0,83** |
| 10 (10%) | 48 / 159 | 1,95 / 7,26 | 4,79 / 15,60 | **1,82** / 7,44 | 3,90 / 14,34 | 2,09 / **3,28** |
| 100 (63%) | 78 / 412 | 2,93 / **12,68** | 21,35 / 103,68 | **2,49** / 28,88 | 5,77 / 115,04 | 33,70 / 75,95 |

SpMM, różne pasmo: A i B pasmowe 10 000 × 10 000

| k (wypełnienie C) | CPU (mój / gpunode3) | COO | CSR scalar | CSR vector | CSC | cuSPARSE (rzadkie C) |
|---|---|---|---|---|---|---|
| 1 (0,05%) | 23 / 68 | 0,72 / 1,97 | 0,68 / 1,76 | 0,65 / 1,79 | 0,71 / 1,88 | **0,13** / **0,43** |
| 8 (0,3%) | 25 / 74 | 0,97 / 3,18 | 0,73 / 2,22 | 0,66 / 1,89 | 0,86 / 2,39 | **0,25** / **0,97** |
| 32 (1,3%) | 37 / 164 | 1,88 / 7,96 | 2,39 / 14,10 | **0,95** / **2,34** | 2,60 / 4,81 | 4,64 / 9,87 |

Przykładowe macierze od prowadzącego (`data/MC2.csv`, `MR2.csv`, `RND1.csv`, `RND2.csv`), ok. 1000 × 1000

| iloczyn (niezera w pliku C) | CPU (mój / gpunode3) | COO | CSR scalar | CSR vector | CSC | cuSPARSE (rzadkie C) |
|---|---|---|---|---|---|---|
| MC2·MR2 (1 048 576, całe C) | 0,36 / 2,59 | **0,013** / **0,049** | 0,280 / 1,230 | 0,014 / 0,053 | 0,031 / 0,141 | 0,525 / 2,449 |
| MR2·MC2 (1) | 0,10 / 0,42 | **0,008** / 0,036 | 0,172 / 0,742 | 0,191 / 0,759 | **0,008** / **0,033** | 0,127 / 0,390 |
| RND1·RND2 (96 726, 9%) | 0,19 / 0,98 | 0,021 / 0,083 | 0,081 / 0,247 | **0,012** / **0,050** | 0,015 / 0,061 | 0,175 / 0,470 |

MC2 ma niezera tylko w kolumnie 2, a MR2 tylko w wierszu 2. MC2·MR2 to więc kolumna razy wiersz: dwie macierze
po 1024 niezera dają C w pełni gęste (każdy element 3,75), skrajny przypadek zagęszczania wyniku. CSR scalar jest
tu ok. 20× wolniejszy od CSR vector, bo każdy wątek sam zapisuje cały wiersz C (1024 elementy), a sąsiednie wątki
piszą 4 KB od siebie. MR2·MC2 to wiersz razy kolumna: wszystkie 1024 iloczyny trafiają do jednego elementu
C[2][2] = 3840. CSR scalar i CSR vector liczą jedyny niepusty wiersz A jednym wątkiem albo jednym warpem, a COO
i CSC rozkładają iloczyny na 1024 warpy i są ok. 20× szybsze, mimo że wszystkie robią `atomicAdd` do tego samego
adresu. To ogólna reguła (ta sama co u Bella i Garlanda): COO i CSC dzielą pracę po niezerach, więc każdy dostaje
po równo, a CSR po wierszach, więc długi wiersz trafia do jednego wątku albo warpu. Przy nierównej pracy (kilka
długich wierszy, reszta krótka albo pusta) wygrywa podział po niezerach, przy równej, jak w naszych macierzach
losowych i pasmowych, CSR, bo nie płaci za `atomicAdd`. W RND1·RND2 3 elementy C znoszą się do zera, więc plik
wyniku ma 96 726 niezer, a cuSPARSE pokazuje 96 729 (liczy niezera strukturalne).

Pliki wyników tych trzech iloczynów (polecenia w punkcie 7) wyszły na RTX 5070 i na T4 identyczne co do bajtu
(sprawdzone `md5sum`). Niezależnie od programu sprawdziliśmy je też dokładnym rachunkiem na ułamkach w Pythonie:
MC2·MR2 to 1 048 576 elementów równych 3,75, MR2·MC2 to jedno C[2][2] = 3840, a RND1·RND2 zgadza się co do
każdego z 96 726 elementów.

Najważniejsze obserwacje:

1. Najlepszy nasz kernel jest 20-120× szybszy od CPU. To więcej niż stosunek przepustowości pamięci (ok. 6×),
   bo wersja CPU jest jednowątkowa. Za to kopiowanie trwa dłużej niż liczenie: wysłanie A (CSR) na GPU trwa
   20-100 razy dłużej niż samo SpMV, a pobranie gęstego C (400 MB) to ok. 180 ms na RTX i 390 ms na T4 przy
   kernelu rzędu milisekund. GPU opłaca się, gdy dane zostają na karcie na wiele operacji.
2. Z naszych kerneli przy krótkich wierszach najlepsze są te z wątkiem na wiersz albo kolumnę (CSR scalar,
   a na RTX równie dobry CSC, patrz punkt 3), przy długich CSR vector. Granica leży w okolicy rozmiaru warpu
   (kilkanaście-kilkadziesiąt niezer na wiersz), na T4 wcześniej niż na RTX: niełączone odczyty CSR scalar ratuje
   cache, a T4 ma go 12× mniej. Przy 3 niezerach CSR vector jest 5× (na T4 6,5×) wolniejszy od CSR scalar,
   bo 29 z 32 wątków nie ma pracy.
   To ten sam wniosek, który Bell i Garland pokazali w 2009 roku.
3. `atomicAdd` kosztuje, a ile, zależy od tego, jak są rozłożone. COO jest najwolniejszy przy długich wierszach
   na RTX (wszystkie wątki warpu dodają do tego samego y[i]). CSC na T4 jest najwolniejszy ze wszystkich (17,5 ms
   przy 2,2 ms CSR vector): ma niełączone odczyty jak CSR scalar i `atomicAdd` rozrzucone po całym y. Na RTX
   CSC jest na równi z CSR scalar. Najpewniej to zasługa L2: na RTX x i y (po 2 MB) wygodnie mieszczą się
   w 48 MB, więc i odczyty, i `atomicAdd` trafiają w cache; na T4 x i y razem zajmują cały 4 MB L2, a przez cache
   przechodzi jeszcze strumień `col` i `val`.
4. Macierz pasmowa jest szybsza od losowej przy tej samej liczbie niezer: przy dłuższych wierszach (17-65 niezer)
   zwykle 1,2-2,5×, bo sąsiednie wiersze czytają prawie te same elementy x, więc trafiają w cache. Przy bardzo
   wąskim pasmie różnica sięga kilku razy: cała macierz mieści się w 48 MB L2 karty RTX i program pokazuje ponad
   100% przepustowości teoretycznej (czyta z cache, nie z pamięci). Wyjątkiem jest CSR vector przy krótkich
   wierszach: trwa mniej więcej tyle samo co dla losowej (0,15-0,30 ms na RTX), bo nie czeka na pamięć, tylko na
   własny narzut (puste wątki, redukcja).
5. SpMM: cuSPARSE wygrywa, gdy iloczynów jest mało, my - gdy jest ich dużo (przy B 100 / wiersz jesteśmy 13×
   szybsi na RTX). Nasze kernele mają stałą podłogę ok. 0,7 ms na RTX (wyzerowanie i zapis 400 MB gęstego C),
   ale każdy iloczyn jest tani, bo jego miejsce w C znamy od razu. cuSPARSE nie ma podłogi, ale każdy iloczyn
   musi scalić z rzadkim wierszem wyniku, więc jego czas rośnie szybciej. Dlatego przegrywa nawet przy prawie
   pustym C, jeśli iloczynów jest dużo (pasmo k = 32: C wypełnione w 1,3%, a cuSPARSE 4,6 ms przy naszych 0,95 ms).
6. Najlepszy z naszych kerneli SpMM zależy od karty: na RTX zawsze CSR vector, a na T4 przy losowej B z 10 i 100
   niezerami w wierszu COO (przy 10 minimalnie, przy 100 2,3× szybszy od CSR vector). Najpewniej to znowu L2.
   CSR vector robi zwykłe `+=`, więc najpierw czyta C i czeka na dane; `atomicAdd` w COO, którego wyniku nie używamy, idzie do pamięci
   bez czekania. Czekanie jest tanie tylko wtedy, gdy wiersze C, do których piszą aktywne warpy, są w cache.
   Przy losowej B warp dotyka prawie całego wiersza C (4 KB), a na T4 naraz pracuje ok. 1280 warpów, czyli
   ok. 5 MB, więcej niż 4 MB L2. Przy pasmowej B warp dotyka tylko wąskiego okna, a przy B z 1 niezerem tylko
   kilku komórek; wtedy wszystko mieści się w L2 i na T4 CSR vector też jest najlepszy z naszych (przy k = 1
   na równi z CSR scalar), tak jak przewiduje to wyjaśnienie. Na RTX (48 MB L2) mieści się zawsze. Nie
   sprawdzaliśmy tego profilerem.
7. T4 jest 2-3,5× wolniejsza od RTX w kernelach z odczytami łączonymi (CSR vector przy długich wierszach, COO,
   cuSPARSE), czyli trochę więcej niż stosunek przepustowości pamięci (672 / 320 GB/s, ok. 2,1×), a w kernelach
   z rozrzuconym dostępem (CSR scalar, CSC) zwykle 4-19×. Te drugie żyją z cache, a L2 na T4 jest 12× mniejszy.

---

## 7. Instrukcja użytkownika

### Kompilacja

Wymagania: karta NVIDIA, CUDA Toolkit (`nvcc`; cuSPARSE jest częścią toolkitu), `make`, g++. Nic nie jest
pobierane z internetu.

```bash
make                                        # kompiluje pod kartę, na której jest uruchamiany (-arch=native)
make NVCC=/usr/local/cuda-12.6/bin/nvcc     # gdy nvcc nie ma w PATH
```

### Wywołanie

Program uruchamiamy z katalogu projektu (ścieżki do `data/`):

```bash
./sparrow                                                    # wszystkie testy (ok. 25 s na RTX, 1 min na T4)
./sparrow operation format matrix_type n m param p [paramB]  # jedno uruchomienie na losowych danych
./sparrow spmv format file A_file x_file y_file              # y = A·x z plików, wynik do y_file
./sparrow spmm format file A_file B_file C_file              # C = A·B z plików, wynik do C_file
```

| argument | znaczenie |
|---|---|
| `operation` | `spmv` (y = A·x) albo `spmm` (C = A·B) |
| `format` | `coo`, `csr`, `csc` albo `all`: które kernele (i cuSPARSE na tym samym formacie) |
| `matrix_type` | `random`: `param` to gęstość, 0 < d ≤ 1; `banded`: `param` to półszerokość pasma k ≥ 0 (niezera tam, gdzie \|i - j\| ≤ k) |
| `n m` | A ma n wierszy i m kolumn |
| `p` | SpMM: B ma wymiary m × p; SpMV: nieużywane, podać 0 |
| `paramB` | tylko SpMM, opcjonalnie: gęstość albo pasmo B (domyślnie takie jak A) |
| `A_file`, `x_file`, `B_file` | pliki z danymi (format niżej) |
| `y_file`, `C_file` | plik na wynik (tworzony albo nadpisywany), w tym samym formacie; trafia do niego wynik naszego kernela sprawdzony z CPU (ostatniego z wybranych: COO, CSR vector albo CSC) |

### Przykłady

```bash
./sparrow spmv all banded 200000 200000 2 0
./sparrow spmm csr random 100000 1000 0.01 1000 0.1
./sparrow spmv all file data/example_A.csv data/example_x.csv y.csv   # y.csv taki jak data/example_y.csv
./sparrow spmm all file data/example_A.csv data/example_B.csv C.csv   # C.csv taki jak data/example_C.csv
```

Mały przykład z wynikami policzonymi ręcznie (A z punktu 2; wiersz i macierzy C to suma wierszy B
ważonych niezerami wiersza i macierzy A, np. wiersz 0: 1·(1, 2, 0) − 3·(2, 0, −1) = (−5, 2, 3)):

```
x = (1, 2, 3, 4)                     y = A·x = (-11, 6, 9.5, 0, 18)

    [ 1.0  2.0   .  ]                          [ -5   2   3 ]
B = [  .   1.0   .  ]                          [  0   0   2 ]
    [  .    .   1.0 ]                C = A·B = [ 1.5  7   0 ]
    [ 2.0   .  -1.0 ]                          [  0   0   0 ]
                                               [ 10  -1  -5 ]
```

Przy błędnym wywołaniu program wypisuje, co jest nie tak, i poprawną składnię.

### Przykładowe macierze od prowadzącego

Leżą w `data/` bez zmian (`MC2.csv`, `MR2.csv`, `RND1.csv`, `RND2.csv`). Iloczyny, o które prosił prowadzący
(MC2·MR2 w obie strony i RND1·RND2), z wynikami zapisanymi do `results/`:

```bash
mkdir -p results
./sparrow spmm all file data/MC2.csv data/MR2.csv results/MC2_MR2.csv
./sparrow spmm all file data/MR2.csv data/MC2.csv results/MR2_MC2.csv
./sparrow spmm all file data/RND1.csv data/RND2.csv results/RND1_RND2.csv
```

Te same trzy iloczyny są też na początku pełnego testu (`./sparrow`), ale tam wynik nie jest zapisywany do
pliku, tylko sprawdzany z CPU. Czasy i opis wyników są w punkcie 6.

### Zapis wyników do `results/`

Program pisze wszystko na standardowe wyjście, więc wynik pełnego testu zapisuje się przekierowaniem. Tak
powstały pliki w repozytorium:

```bash
mkdir -p results
./sparrow > results/rtx5070.txt     # komputer domowy, RTX 5070
./sparrow > results/t4.txt          # gpunode3, Tesla T4
```

Pliki `.csv` z wynikami (polecenia wyżej) nie są w repozytorium (`.gitignore`), bo każdy może je odtworzyć
jednym poleceniem; ten z MC2·MR2 ma ok. 18 MB.

### Typy danych i limity rozmiaru

- Indeksy są typu `int` (32 bity), więc wierszy, kolumn i niezer może być najwyżej ok. 2,1 mld. Wartości są typu
  `float` (ok. 7 cyfr znaczących). Adresy w gęstym C (`i * p + j`) liczone są w 64 bitach (`size_t`), bo n·p
  łatwo przekracza zakres `int`.
- W kernelach „warp na wiersz” (albo na niezero) numer warpu liczony jest z numeru bloku i numeru warpu w bloku,
  a nie z globalnego numeru wątku: ten jest 32 razy większy i przy ponad 67M wierszy nie mieściłby się w `int`.
- Program odrzuca z komunikatem dane generowane z ponad 200M niezer (A we wszystkich trzech formatach to ok. 28 B
  na niezero, czyli ok. 6 GB na CPU i na GPU) i gęste C z ponad 250M elementów (1 GB, a na CPU trzymamy kilka
  jego kopii: wynik CPU, wynik GPU, skala tolerancji). Limit C dotyczy też danych z plików.

### Format plików

Tekstowy, liczby rozdzielone przecinkami, indeksy od 0 (format podany przez prowadzącego):

```
macierz (COO)                                  wektor
5, 4, 7        <- wiersze, kolumny, niezera    4         <- liczba elementów
0, 0, 1.0000   <- wiersz, kolumna, wartość     1.0000    <- kolejne elementy, zera też
0, 3, -3.0000                                  2.0000
...                                            ...
```

Niezera macierzy muszą być posortowane po wierszu, a w wierszu po kolumnie, tak jak nasze COO. Spacje po
przecinkach i końce linii z Windowsa (CRLF) nie przeszkadzają. Plik niespełniający tych warunków (albo
z indeksem spoza macierzy) jest odrzucany z komunikatem, w którym jest numer złej linii.

Wynik jest zapisywany w tym samym formacie, z 4 miejscami po przecinku. Do pliku z C trafiają tylko
elementy, które w tym zapisie nie są zerem (C liczymy jako gęste, więc z iloczynów, które się zniosły,
zostaje np. 1e-8 zamiast 0).

### Co wypisuje program

Jedno uruchomienie wypisuje opis danych, czasy etapów (generowanie lub wczytanie, konwersje, CPU,
kopiowanie na GPU i z powrotem, zapis wyniku do pliku), wynik sprawdzenia każdego wariantu z CPU, a na końcu
tabelę: czas, GFLOP/s, GB/s, % przepustowości teoretycznej i przyspieszenie względem CPU. Mały wynik jest
wypisywany w całości także na ekran.

### Poprawność i obsługa błędów

Wynik każdego wariantu porównywany jest z CPU. GPU sumuje w innej kolejności, a `float` zaokrągla, więc
dopuszczamy małą różnicę, liczoną względem sumy wartości bezwzględnych składników (a nie samego wyniku, który
może wyjść bliski zera, gdy składniki się znoszą). Wartości są typu `float` (ok. 7 cyfr znaczących), więc przy
wynikach rzędu tysięcy 4. miejsce po przecinku jest już na granicy dokładności. Każde wywołanie CUDA
i cuSPARSE jest sprawdzane; przy błędzie program wypisuje, gdzie wystąpił, zwalnia całą pamięć GPU i kończy
działanie.

---

## 8. Struktura projektu

```
sparrow/
├── Makefile
├── README.md
├── data/        example_A, x, B.csv - mały przykład, example_y, C.csv - jego wyniki policzone ręcznie,
│                MC2, MR2, RND1, RND2.csv - przykładowe macierze od prowadzącego
├── docs/        preliminary-documentation.pdf - dokumentacja wstępna
├── results/     rtx5070.txt, t4.txt - pełne wypisy ./sparrow na obu kartach (źródło liczb z punktu 6)
└── src/
```

Pliki w `src/` czyta się jak drogę danych: wygeneruj lub wczytaj → policz na CPU → skopiuj na GPU → nasze
kernele i cuSPARSE → porównaj i zmierz → zapisz wynik.

| rola | pliki |
|---|---|
| dane: formaty, konwersje, generator, pliki | `sparse_formats`, `matrix_generator`, `file_io` |
| CPU: wynik referencyjny | `spmv_cpu`, `spmm_cpu` |
| GPU: kopiowanie i nasze kernele | `cpu_gpu_transfer`, `spmv_gpu`, `spmm_gpu` |
| biblioteka do porównania | `spmv_cusparse`, `spmm_cusparse` |
| obsługa: zasoby GPU i błędy, pomiary, linia poleceń | `gpu_resources`, `benchmark`, `main` |

---

## 9. Podsumowanie

Poprawność: każdy wariant jest porównywany z CPU przy każdym uruchomieniu. Pełny test (`./sparrow`) to 127
sprawdzeń na 21 zestawach danych, w tym przykładowe macierze prowadzącego i przypadki brzegowe (pusty wiersz,
macierze niekwadratowe, C całe gęste albo z jednym niezerem), i wszystkie przechodzą na RTX 5070 i na T4
(`results/rtx5070.txt`, `results/t4.txt`). `compute-sanitizer` nie pokazuje błędów pamięci ani wycieków.

Wydajność: nasze kernele to wersje podstawowe, a nie optymalne. SpMV jest zrobione według pracy Bella i Garlanda,
a SpMM to ta sama logika przeniesiona na rzadką macierz B. Na RTX najlepsze nasze warianty SpMV wykorzystują
55-85% przepustowości pamięci, cuSPARSE do 95%; na T4 przy losowych macierzach mniej (ok. 30-45%, zarówno nasze,
jak i cuSPARSE), przy pasmowych do ok. 80%. Słabe strony są znane: COO robi `atomicAdd` na każde niezero, CSR vector marnuje
wątki przy krótkich wierszach, a macierze nieregularne, z kilkoma bardzo długimi wierszami, najpewniej znacznie
lepiej obsłużyłby cuSPARSE. W SpMM CSR scalar to celowo wersja naiwna (pętle z CPU), a naturalnym następnym
krokiem po CSR vector byłby blok na wiersz: warpy dzielą wiersz A, wątki wiersz B, a wiersz C jest składany
w pamięci współdzielonej. Próbę dorównania cuSPARSE zostawiamy na później :)

Czemu cuSPARSE nie jest od nas dużo szybszy: SpMV jest ograniczone przepustowością pamięci, więc wszyscy
dochodzimy do tej samej ściany i różnica może wynieść najwyżej kilkadziesiąt procent. Nasze macierze są regularne
(podobne długości wierszy), czyli to łatwy przypadek, w którym proste kernele działają dobrze. Przy bardzo
krótkich wierszach ogólny algorytm biblioteki ma nawet większy narzut niż nasz CSR scalar. W SpMM wygrywamy tylko
wtedy, gdy iloczynów jest dużo, bo cuSPARSE liczy trudniejsze zadanie (rzadki wynik); gdy jest ich mało, cuSPARSE
jest kilka razy szybszy.

---

## 10. Źródła

- K. Kaczmarski, *Procesory graficzne w zastosowaniach obliczeniowych*, slajdy do wykładu, MiNI PW,
  semestr zimowy 2026/2027.
- N. Bell, M. Garland, *Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented Processors*,
  SC'09, 2009.
- W. Hwu, D. Kirk, I. El Hajj, *Programming Massively Parallel Processors*, wyd. 5, rozdz. *Sparse matrix
  computation*.
- NVIDIA, *cuSPARSE Library*: https://docs.nvidia.com/cuda/cusparse/
