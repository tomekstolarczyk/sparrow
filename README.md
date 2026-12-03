# sparrow 🐦

Mnożenie macierzy rzadkiej przez wektor (SpMV, y = A·x) i przez drugą macierz rzadką (SpMM, C = A·B)
na GPU w CUDA, w formatach COO, CSR i CSC. Każdy wynik jest sprawdzany z wersją na CPU, mierzony
i porównany z biblioteką NVIDII cuSPARSE.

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
  co najmniej 0,40 ms, a CSR vector trwał 0,64 ms, więc wykorzystał 62%.

Osobno mierzone są etapy: generowanie lub wczytanie danych, konwersje formatów, kopiowanie na GPU, kernel,
kopiowanie wyniku.

---

## 2. Formaty

Każdy format to kilka osobnych tablic (*Structure of Arrays*): wątki czytające kolejne elementy trafiają
w kolejne adresy. Ten sam układ ma cuSPARSE, więc dostaje on nasze tablice bez kopiowania. Indeksy `int`,
wartości `float`.

Przykład: `data/example_A.mtx` (5 × 4, 7 niezer, wiersz 4 pusty):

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
  prawdopodobieństwem 0,9¹⁰ ≈ 35%), a gęste C liczy się w jednym przebiegu.
- cuSPARSE w SpMM to funkcja SpGEMM, która daje rzadkie C, bo `cusparseSpMM` z dokumentacji wymaga gęstej B.
- GFLOP/s w SpMM liczone są z liczby iloczynów a_ik·b_kj, a nie z 2·nnz·p (tamten wzór był dla gęstej B).
- Dane można wczytać z pliku w formacie Matrix Market.
- Wywołanie jak w dokumentacji, plus tryb `file`, opcjonalny `paramB` i uruchomienie bez argumentów
  (wszystkie testy).

---

## 6. Wyniki

Karty: RTX 5070 (48 SM, 672 GB/s, L2 48 MB, CUDA 13.0, komputer domowy) i Tesla T4 (40 SM, 320 GB/s, L2 4 MB,
CUDA 12.6, gpunode3). CPU: na każdej maszynie jeden wątek (wersja sekwencyjna). Wszystkie liczby pochodzą
z `./sparrow` bez argumentów, wszystkie wyniki przeszły sprawdzenie z CPU.

> **Uwaga do porównania z cuSPARSE.** To, że w części przypadków jesteśmy szybsi, nie znaczy, że pokonaliśmy
> bibliotekę. Nasze macierze są regularne (wszystkie wiersze mają podobną liczbę niezer), czyli to łatwy
> przypadek, w którym proste kernele działają dobrze, a w SpMV wszyscy dochodzimy do tego samego sufitu
> przepustowości pamięci. Na macierzach nieregularnych, z kilkoma bardzo długimi wierszami, różnica byłaby
> najpewniej wyraźna na korzyść biblioteki: u nas taki wiersz liczy jeden warp (w CSR scalar jeden wątek),
> a cuSPARSE dzieli pracę według liczby niezer. W SpMM naszą przewagę daje gęste C: cuSPARSE liczy trudniejsze
> zadanie (rzadki wynik o nieznanym z góry rozmiarze).

> W README są tylko czasy. Pełne wyniki każdego wariantu (czas, GFLOP/s, GB/s, % peak, przyspieszenie
> względem CPU i czasy wszystkich etapów) program wypisuje sam po uruchomieniu `./sparrow`.

Czasy jednego uruchomienia w ms, w każdej komórce **RTX 5070 / T4**. Pogrubiony jest najkrótszy czas w wierszu,
osobno dla każdej karty. Dla orientacji: najlepsze warianty wykorzystują na RTX 60-90% przepustowości
teoretycznej (losowa, 65 niezer / wiersz: nasz CSR vector 62%; pasmo k = 32: nasz CSR vector 83%, cuSPARSE 92%),
na T4 ok. 65-80%.

SpMV, różna gęstość: A losowa 500 000 × 500 000

| niezer / wiersz | CPU (mój / gpunode3) | COO | CSR scalar | CSR vector | CSC | cuSPARSE CSR |
|---|---|---|---|---|---|---|
| 3 | 3,2 / 10,4 | 0,037 / 0,214 | **0,034** / 0,164 | 0,161 / 1,033 | 0,036 / **0,162** | 0,056 / 0,165 |
| 9 | 4,7 / 20,7 | 0,139 / 0,387 | 0,110 / **0,332** | 0,180 / 0,699 | **0,109** / 0,535 | 0,147 / 0,348 |
| 17 | 6,7 / 38,5 | 0,412 / 1,560 | 0,246 / 0,972 | 0,282 / 0,807 | **0,216** / 2,034 | 0,276 / **0,632** |
| 33 | 10,7 / 68,8 | 1,213 / 3,151 | 0,536 / 2,363 | **0,413** / **1,232** | 0,479 / 6,516 | 0,522 / 1,240 |
| 65 | 18,6 / 132,7 | 3,105 / 6,633 | 0,986 / 5,253 | **0,637** / **2,075** | 0,908 / 17,503 | 0,937 / 2,340 |

SpMV, różne pasmo: A pasmowa 500 000 × 500 000, półszerokość pasma k (te same długości wierszy co wyżej)

| k (niezer / wiersz) | CPU (mój / gpunode3) | COO | CSR scalar | CSR vector | CSC | cuSPARSE CSR |
|---|---|---|---|---|---|---|
| 1 (3) | 0,6 / 3,3 | 0,014 / 0,101 | **0,010** / **0,073** | 0,165 / 0,564 | **0,010** / 0,085 | 0,019 / 0,104 |
| 4 (9) | 1,6 / 8,7 | 0,103 / 0,270 | **0,017** / **0,169** | 0,170 / 0,611 | 0,027 / 0,194 | 0,069 / 0,212 |
| 8 (17) | 3,2 / 13,0 | 0,279 / 0,711 | **0,123** / 0,382 | 0,286 / 0,644 | 0,126 / 0,522 | 0,125 / **0,357** |
| 16 (33) | 5,2 / 22,9 | 0,788 / 2,000 | 0,238 / 1,306 | 0,343 / 0,825 | 0,251 / 3,687 | **0,227** / **0,635** |
| 32 (65) | 11,0 / 40,8 | 2,328 / 5,517 | 0,594 / 3,136 | 0,478 / 1,258 | 0,685 / 8,692 | **0,428** / **1,166** |

SpMM, różna gęstość B: A 100 000 × 1000 (1M niezer) × B 1000 × 1000

| B: niezer / wiersz (wypełnienie C) | CPU (mój / gpunode3) | COO | CSR scalar | CSR vector | CSC | cuSPARSE (rzadkie C) |
|---|---|---|---|---|---|---|
| 1 (1%) | 30 / 76 | 1,51 / 4,11 | 1,06 / 3,21 | 1,03 / 2,77 | 1,07 / 3,04 | **0,23** / **0,73** |
| 10 (10%) | 46 / 130 | 1,79 / 5,15 | 4,46 / 15,25 | **1,68** / 7,86 | 3,43 / 16,09 | 2,09 / **3,26** |
| 100 (63%) | 76 / 263 | 3,01 / **9,29** | 20,65 / 103,6 | **2,50** / 28,86 | 5,57 / 115,0 | 32,67 / 75,9 |

SpMM, różne pasmo: A i B pasmowe 10 000 × 10 000

| k (wypełnienie C) | CPU (mój / gpunode3) | COO | CSR scalar | CSR vector | CSC | cuSPARSE (rzadkie C) |
|---|---|---|---|---|---|---|
| 1 (0,05%) | 22 / 57 | 0,76 / 1,90 | 0,69 / 1,76 | 0,67 / 1,78 | 0,71 / 1,85 | **0,15** / **0,33** |
| 8 (0,3%) | 24 / 66 | 1,05 / 2,77 | 0,78 / 2,21 | 0,71 / 1,88 | 0,95 / 2,26 | **0,32** / **0,63** |
| 32 (1,3%) | 38 / 109 | 1,84 / 4,49 | 2,36 / 14,04 | **0,95** / **2,35** | 2,55 / 4,84 | 4,54 / 9,87 |

Najważniejsze obserwacje:

1. GPU jest 20-100× szybsze od CPU. To więcej niż stosunek przepustowości pamięci (ok. 6×), bo wersja CPU
   jest jednowątkowa. Za to kopiowanie trwa dłużej niż liczenie: wysłanie A na GPU to ok. 20-30 czasów SpMV,
   a pobranie gęstego C (400 MB) to 180-280 ms przy kernelu rzędu milisekund. GPU opłaca się, gdy dane zostają
   na karcie na wiele operacji.
2. Z naszych kerneli przy krótkich wierszach najlepsze są te z wątkiem na wiersz albo kolumnę (CSR scalar,
   a na RTX równie dobry CSC, patrz punkt 3), przy długich CSR vector. Granica leży w okolicy rozmiaru warpu
   (kilkanaście-kilkadziesiąt niezer na wiersz), na T4 wcześniej niż na RTX: niełączone odczyty CSR scalar ratuje
   cache, a T4 ma go 12× mniej. Przy 3 niezerach CSR vector jest 5× wolniejszy, bo 29 z 32 wątków nie ma pracy.
   To ten sam wniosek, który Bell i Garland pokazali w 2009 roku.
3. `atomicAdd` kosztuje, a ile, zależy od tego, jak są rozłożone. COO jest najwolniejszy przy długich wierszach
   na RTX (wszystkie wątki warpu dodają do tego samego y[i]). CSC na T4 jest najwolniejszy ze wszystkich (17,5 ms
   przy 2,1 ms CSR vector): ma niełączone odczyty jak CSR scalar i `atomicAdd` rozrzucone po całym y. Na RTX
   CSC jest na równi z CSR scalar. Najpewniej to zasługa L2: na RTX x i y (po 2 MB) wygodnie mieszczą się
   w 48 MB, więc i odczyty, i `atomicAdd` trafiają w cache; na T4 x i y razem zajmują cały 4 MB L2, a przez cache
   przechodzi jeszcze strumień `col` i `val`.
4. Macierz pasmowa jest szybsza od losowej przy tej samej liczbie niezer: przy dłuższych wierszach (17-65 niezer)
   zwykle 1,3-2×, bo sąsiednie wiersze czytają prawie te same elementy x, więc trafiają w cache. Przy bardzo
   wąskim pasmie różnica sięga kilku razy: cała macierz mieści się w 48 MB L2 karty RTX i program pokazuje ponad
   100% przepustowości teoretycznej (czyta z cache, nie z pamięci). Wyjątkiem jest CSR vector przy krótkich
   wierszach: trwa tyle samo co dla losowej, bo nie czeka na pamięć, tylko na własny narzut (puste wątki, redukcja).
5. SpMM: cuSPARSE wygrywa, gdy iloczynów jest mało, my - gdy jest ich dużo (przy B 100 / wiersz jesteśmy 13×
   szybsi na RTX). Nasze kernele mają stałą podłogę ok. 0,7 ms na RTX (wyzerowanie i zapis 400 MB gęstego C),
   ale każdy iloczyn jest tani, bo jego miejsce w C znamy od razu. cuSPARSE nie ma podłogi, ale każdy iloczyn
   musi scalić z rzadkim wierszem wyniku, więc jego czas rośnie szybciej. Dlatego przegrywa nawet przy prawie
   pustym C, jeśli iloczynów jest dużo (pasmo k = 32: C wypełnione w 1,3%, a cuSPARSE 4,5 ms przy naszych 0,95 ms).
6. Najlepszy z naszych kerneli SpMM zależy od karty: na RTX zawsze CSR vector, a na T4 przy losowej B z 10 i 100
   niezerami w wierszu COO (przy 100: 3× szybszy od CSR vector). Najpewniej to znowu L2. CSR vector robi zwykłe
   `+=`, więc najpierw czyta C i czeka na dane; `atomicAdd` w COO, którego wyniku nie używamy, idzie do pamięci
   bez czekania. Czekanie jest tanie tylko wtedy, gdy wiersze C, do których piszą aktywne warpy, są w cache.
   Przy losowej B warp dotyka prawie całego wiersza C (4 KB), a na T4 naraz pracuje ok. 1280 warpów, czyli
   ok. 5 MB, więcej niż 4 MB L2. Przy pasmowej B warp dotyka tylko wąskiego okna, a przy B z 1 niezerem tylko
   kilku komórek; wtedy wszystko mieści się w L2 i na T4 CSR vector też jest najlepszy z naszych (przy k = 1
   na równi z CSR scalar), tak jak przewiduje to wyjaśnienie. Na RTX (48 MB L2) mieści się zawsze. Nie
   sprawdzaliśmy tego profilerem.
7. T4 jest 2-3,5× wolniejsza od RTX w kernelach z odczytami łączonymi (CSR vector przy długich wierszach, COO,
   cuSPARSE), czyli trochę więcej niż stosunek przepustowości pamięci (672 / 320 GB/s, ok. 2,1×), a w kernelach
   z rozrzuconym dostępem (CSR scalar, CSC) 4-19×. Te drugie żyją z cache, a L2 na T4 jest 12× mniejszy.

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
./sparrow operation format file A_file [B_file]              # jedno uruchomienie na danych z plików
```

| argument | znaczenie |
|---|---|
| `operation` | `spmv` (y = A·x) albo `spmm` (C = A·B) |
| `format` | `coo`, `csr`, `csc` albo `all`: które kernele (i cuSPARSE na tym samym formacie) |
| `matrix_type` | `random`: `param` to gęstość, 0 < d ≤ 1; `banded`: `param` to półszerokość pasma k ≥ 0 (niezera tam, gdzie \|i - j\| ≤ k); `file`: macierze z plików |
| `n m` | A ma n wierszy i m kolumn |
| `p` | SpMM: B ma wymiary m × p; SpMV: nieużywane, podać 0 |
| `paramB` | tylko SpMM, opcjonalnie: gęstość albo pasmo B (domyślnie takie jak A) |
| `A_file`, `B_file` | pliki Matrix Market; B tylko dla SpMM; w SpMV z pliku x = (1, 2, 3, ...) |

### Przykłady

```bash
./sparrow spmv all banded 200000 200000 2 0
./sparrow spmm csr random 100000 1000 0.01 1000 0.1
./sparrow spmv all file data/example_A.mtx                    # y = (-11, 6, 9.5, 0, 18), jak w komentarzu pliku
./sparrow spmm all file data/example_A.mtx data/example_B.mtx # C policzone ręcznie w komentarzu pliku B
```

Przy błędnym wywołaniu program wypisuje, co jest nie tak, i poprawną składnię. Zbyt duże dane (ponad 200M
niezer albo gęste C ponad 250M elementów) są odrzucane z komunikatem.

### Format pliku

Matrix Market *coordinate* (tekstowy COO, indeksy od 1):

```
%%MatrixMarket matrix coordinate real general
% komentarze
5 4 7          <- wiersze, kolumny, liczba niezer
1 1 1.0        <- wiersz, kolumna, wartość
...
```

Obsługiwane są wartości `real` i `integer`, macierz zapisana w całości (`general`). Wpisy muszą być
posortowane po wierszu, a w wierszu po kolumnie, tak jak nasze COO. Plik niespełniający tych warunków
(albo z indeksem spoza macierzy) jest odrzucany z komunikatem.

### Co wypisuje program

Jedno uruchomienie wypisuje opis danych, czasy etapów (generowanie lub wczytanie, konwersje, CPU,
kopiowanie na GPU i z powrotem), wynik sprawdzenia każdego wariantu z CPU, a na końcu tabelę: czas, GFLOP/s,
GB/s, % przepustowości teoretycznej i przyspieszenie względem CPU. Mały wynik jest wypisywany w całości.

### Poprawność i obsługa błędów

Wynik każdego wariantu porównywany jest z CPU. GPU sumuje w innej kolejności, a `float` zaokrągla, więc
dopuszczamy małą różnicę, liczoną względem sumy wartości bezwzględnych składników (a nie samego wyniku, który
może wyjść bliski zera, gdy składniki się znoszą). Każde wywołanie CUDA i cuSPARSE jest sprawdzane; przy
błędzie program wypisuje, gdzie wystąpił, zwalnia całą pamięć GPU i kończy działanie.

---

## 8. Struktura projektu

```
sparrow/
├── Makefile
├── README.md
├── data/        example_A.mtx, example_B.mtx - małe przykłady z wynikami policzonymi ręcznie
├── docs/        preliminary-documentation.pdf - dokumentacja wstępna
└── src/
```

Pliki w `src/` czyta się jak drogę danych: wygeneruj lub wczytaj → policz na CPU → skopiuj na GPU → nasze
kernele i cuSPARSE → porównaj i zmierz.

| rola | pliki |
|---|---|
| dane: formaty, konwersje, generator, wczytywanie | `sparse_formats`, `matrix_generator`, `matrix_market_reader` |
| CPU: wynik referencyjny | `spmv_cpu`, `spmm_cpu` |
| GPU: kopiowanie i nasze kernele | `gpu_transfer`, `spmv_gpu`, `spmm_gpu` |
| biblioteka do porównania | `spmv_cusparse`, `spmm_cusparse` |
| obsługa: zasoby GPU i błędy, pomiary, linia poleceń | `gpu_resources`, `benchmark`, `main` |

---

## 9. Podsumowanie

Poprawność: każdy wariant jest porównywany z CPU przy każdym uruchomieniu. Pełny test (`./sparrow`) to 112
sprawdzeń na kilkunastu macierzach, w tym przypadki brzegowe (pusty wiersz, macierze niekwadratowe), i wszystkie
przechodzą na RTX 5070 i na T4. `compute-sanitizer` nie pokazuje błędów pamięci ani wycieków.

Wydajność: nasze kernele to wersje podstawowe, a nie optymalne. SpMV jest zrobione według pracy Bella i Garlanda,
a SpMM to ta sama logika przeniesiona na rzadką macierz B. Najlepsze warianty wykorzystują 60-85% przepustowości
pamięci, cuSPARSE do ok. 90%. Słabe strony są znane: COO robi `atomicAdd` na każde niezero, CSR vector marnuje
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
- NIST, *Matrix Market Exchange Formats*: https://math.nist.gov/MatrixMarket/formats.html
