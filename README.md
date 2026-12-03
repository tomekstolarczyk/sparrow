# sparrow 🐦

Mnożenie macierzy rzadkiej przez wektor (SpMV, y = A·x) i przez drugą macierz rzadką (SpMM, C = A·B)
na GPU w CUDA, w formatach COO, CSR i CSC. Każdy wynik jest sprawdzany z wersją na CPU, mierzony
i porównany z biblioteką NVIDII cuSPARSE.

1. [Problem](#1-problem)
2. [Co jest inaczej niż w dokumentacji wstępnej](#2-co-jest-inaczej-niż-w-dokumentacji-wstępnej)
3. [Struktura projektu](#3-struktura-projektu)
4. [Instrukcja użytkownika](#4-instrukcja-użytkownika)
5. [Formaty](#5-formaty)
6. [Kernele SpMV](#6-kernele-spmv)
7. [Kernele SpMM](#7-kernele-spmm)
8. [Testy na plikach z data/](#8-testy-na-plikach-z-data)
9. [Testy na danych generowanych](#9-testy-na-danych-generowanych)
10. [Podsumowanie](#10-podsumowanie)
11. [Źródła](#11-źródła)

---

## 1. Problem

W SpMV na jedno niezero przypadają 2 działania i 12 B odczytu (wartość, indeks kolumny, element x). O czasie
decyduje więc pamięć, a nie obliczenia (*memory-bound*):

> czas ≈ ile bajtów naprawdę przenosimy / jak sprawnie wykorzystujemy przepustowość

W macierzy gęstej adresy wynikają z kodu (`i * n + j`), w rzadkiej z danych (`x[col[e]]`) i stąd cała trudność.

**Ile bajtów:**
- **rozmiar formatu:** COO to 12 B na niezero, CSR i CSC 8 B, bo zamiast tablicy `row` jest krótkie `row_ptr`;
- **cache:** element x, który leży już w L2, nie idzie z pamięci drugi raz. Stąd macierze pasmowe są szybsze
  od losowych i stąd „ponad 100%” przepustowości, gdy cała macierz mieści się w L2.

**Jak sprawnie:**
- **odczyty łączone (coalescing):** pamięć oddaje dane kawałkami po 32 B, więc warp czytający sąsiednie adresy
  wykorzystuje cały kawałek, a czytający porozrzucane marnuje większość;
- **podział pracy:** wątki bez pracy nie pytają pamięci, a warp czeka na wątek z najdłuższym wierszem;
- **`atomicAdd`:** dodawania do tego samego y[i] idą po kolei.

Czas kernela mierzymy przez `cudaEvent` (średnia ze 100 uruchomień SpMV i 20 SpMM, po rozgrzewce).
% przepustowości teoretycznej (*% peak*) = najkrótszy możliwy czas (najmniejsza liczba bajtów / przepustowość
karty) / zmierzony czas.

---

## 2. Co jest inaczej niż w dokumentacji wstępnej

Dokumentacja wstępna: [docs/dokumentacja_wstepna.pdf](docs/dokumentacja_wstepna.pdf).

- **Druga macierz jest rzadka**, więc SpMM jest napisane od nowa: 4 warianty z punktu 7 zamiast bloków 32 × 8
  z gęstą B.
- **C jest gęste**, bo iloczyn rzadkich macierzy szybko się zagęszcza (A 1% × B 10% daje C wypełnione w 63%,
  MC2·MR2 całe C), a gęste C liczy się w jednym przebiegu. Do pliku trafia w formacie COO. Koszt: pamięć
  rośnie z n·p, więc bardzo duże i bardzo rzadkie C się nie zmieści.
- **cuSPARSE w SpMM to SpGEMM** (rzadkie C), bo `cusparseSpMM` wymaga gęstej B.
- **GFLOP/s w SpMM** liczone z liczby iloczynów a_ik·b_kj, a nie z 2·nnz·p (wzór dla gęstej B).
- **Dane i wynik w plikach tekstowych** (tryb `file`, format niżej), do tego opcjonalny `paramB`
  i uruchomienie bez argumentów (wszystkie testy).

### Format plików

Tekstowy, liczby rozdzielone przecinkami, indeksy od 0. Wynik jest zapisywany w tym samym formacie,
z 4 miejscami po przecinku.

```
macierz (COO)                                  wektor
5, 4, 7        <- wiersze, kolumny, niezera    4         <- liczba elementów
0, 0, 1.0000   <- wiersz, kolumna, wartość     1.0000    <- kolejne elementy, zera też
0, 3, -3.0000                                  2.0000
...                                            ...
```

Niezera muszą być posortowane po wierszu, a w wierszu po kolumnie. Spacje i końce linii z Windowsa (CRLF)
nie przeszkadzają. Zły plik jest odrzucany z komunikatem z numerem linii. Do pliku z C trafiają tylko
elementy, które z 4 miejscami po przecinku nie są zerem.

---

## 3. Struktura projektu

```
sparrow/
├── Makefile
├── README.md
├── data/        example_A, x, B.csv - mały przykład, example_y, C.csv - jego wyniki policzone ręcznie,
│                MC2, MR2, RND1, RND2.csv - macierze testowe
├── docs/        dokumentacja_wstepna.pdf - dokumentacja wstępna,
│                dokumentacja_finalna.pdf - ten dokument w PDF
├── results/     rtx5070.txt, t4.txt - pełne wypisy ./sparrow na obu kartach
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

## 4. Instrukcja użytkownika

### Na gpunode3

Sprawdzone na gpunode3 (Tesla T4, CUDA 12.6): `make` działa bez żadnych zmian, a pełny test przechodzi
(wypis w `results/t4.txt`). Po skopiowaniu paczki na gpunode3:

```bash
unzip nazwa_paczki.zip                  # rozpakowuje się do katalogu sparrow/
cd sparrow
make
./sparrow                               # wszystkie testy
```

### Kompilacja w ogólności

Wymagania: karta NVIDIA, CUDA Toolkit (`nvcc`; cuSPARSE jest częścią toolkitu), `make`, g++. Nic nie jest
pobierane z internetu.

```bash
make                                        # kompiluje pod kartę, na której jest uruchamiany (-arch=native)
make NVCC=/usr/local/cuda-12.6/bin/nvcc     # gdy nvcc nie ma w PATH
```

### Wywołanie

Z katalogu projektu (ścieżki do `data/`):

```bash
./sparrow                                                    # wszystkie testy (punkty 8 i 9)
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
| `A_file`, `x_file`, `B_file` | pliki z danymi (format w punkcie 2) |
| `y_file`, `C_file` | plik na wynik (tworzony albo nadpisywany): wynik naszego kernela sprawdzony z CPU |

Przykłady:

```bash
./sparrow spmv all banded 200000 200000 2 0
./sparrow spmm csr random 100000 1000 0.01 1000 0.1
./sparrow spmm all file data/RND1.csv data/RND2.csv C.csv
./sparrow > wynik.txt                                        # zapis całego wypisu do pliku
```

Przy błędnym wywołaniu program wypisuje, co jest nie tak, i poprawną składnię.

### Co wypisuje program

Opis danych, czasy etapów (generowanie lub wczytanie, konwersje, CPU, kopiowanie na GPU i z powrotem, zapis
do pliku), wynik sprawdzenia każdego wariantu z CPU i tabelę: czas, GFLOP/s, GB/s, % przepustowości
teoretycznej, przyspieszenie względem CPU.

### Poprawność, błędy, limity

- Wynik każdego wariantu jest porównywany z CPU z małą tolerancją (GPU sumuje w innej kolejności). Wartości
  to `float` (ok. 7 cyfr), więc przy wynikach rzędu tysięcy 4. miejsce po przecinku jest na granicy dokładności.
- Każde wywołanie CUDA i cuSPARSE jest sprawdzane; przy błędzie program wypisuje, gdzie wystąpił, zwalnia
  całą pamięć GPU i kończy działanie.
- Program odrzuca z komunikatem generowane A albo B z ponad 200M niezer (ok. 6 GB) i gęste C z ponad 250M
  elementów (1 GB, także dla danych z plików), żeby za duże dane nie wywróciły go w połowie.

---

## 5. Formaty

Każdy format to kilka osobnych tablic (*Structure of Arrays*). Ten sam układ ma cuSPARSE, więc dostaje nasze
tablice bez kopiowania. Indeksy `int`, wartości `float`. Przykład: `data/example_A.csv` (5 × 4, wiersz 3 pusty):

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

---

## 6. Kernele SpMV

| wariant | podział pracy | plus | minus |
|---|---|---|---|
| COO | wątek na niezero, `atomicAdd(&y[row], val * x[col])` | praca podzielona idealnie równo, niezależnie od długości wierszy | każde niezero to `atomicAdd`; przy długim wierszu wiele wątków czeka na ten sam y[i] |
| CSR scalar | wątek na wiersz, ta sama pętla co na CPU | bez `atomicAdd` (każdy wątek pisze swój y[i]); świetny dla krótkich wierszy | sąsiednie wątki czytają odległe adresy (brak coalescingu); warp czeka na najdłuższy wiersz |
| CSR vector | warp na wiersz: wątek l bierze niezera l, l+32, l+64..., na końcu suma 32 wyników przez `__shfl_down_sync` | warp czyta 32 sąsiednie niezera naraz, bez `atomicAdd` | przy wierszu krótszym niż 32 większość wątków nie ma pracy |
| CSC | wątek na kolumnę: czyta x[c] raz i dla każdego niezera kolumny robi `atomicAdd` do y[row] | x czytane raz i po kolei | `atomicAdd` i odczyty niełączone; mało wątków, gdy kolumn jest mało |

Bloki po 256 wątków. W COO i CSC y jest zerowane przed każdym uruchomieniem, a zerowanie wlicza się do czasu.

---

## 7. Kernele SpMM

A i B rzadkie, C gęste. Liczymy algorytmem [Gustavsona](https://doi.org/10.1145/355791.355796): wiersz i
macierzy C to suma wierszy B ważonych niezerami wiersza i macierzy A, C[i][:] = Σ_k a_ik · B[k][:]. To SpMV,
w którym zamiast liczby x[k] jest cały rzadki wiersz k macierzy B. Kto niesie cały wiersz B (albo kolumnę A),
dostaje warp, a 32 wątki dzielą go jak w CSR vector.

| wariant | podział pracy | plus | minus |
|---|---|---|---|
| COO | warp na niezero a_ik; wątki dzielą wiersz k macierzy B, szukany binarnie (COO nie ma `row_ptr`) | równy podział pracy, najwięcej warpów | `atomicAdd` do C i wyszukiwanie w B |
| CSR scalar | wątek na wiersz i, pętle jak na CPU | prosty, bez `atomicAdd` | jeden wątek liczy cały wiersz C: brak coalescingu, mało wątków |
| CSR vector | warp na wiersz i; kolejne a_ik po kolei, wątki dzielą wiersz k macierzy B | odczyty łączone, bez `atomicAdd` (wiersz i pisze tylko ten warp) | krótkie wiersze B zostawiają wątki bez pracy |
| CSC | warp na niezero b_kj, liczymy kolumnami: C[:,j] = Σ_k b_kj · A[:,k]; wątki dzielą kolumnę k macierzy A | lustro COO, równy podział pracy | `atomicAdd` i zapisy w dół kolumny C, rozrzucone po wierszach |

---

## 8. Testy na plikach z data/

Czasy w tej i następnej sekcji to RTX 5070 w ms; pogrubiony jest najkrótszy czas w wierszu. Te same testy
na Tesli T4 (gpunode3) są opisane w obserwacjach w punkcie 9, a pełne wypisy z obu kart leżą w `results/`.

### Mały przykład

A z punktu 5, x = (1, 2, 3, 4), B 4 × 3, wyniki policzone ręcznie. Wiersz C to suma wierszy B ważonych
niezerami wiersza A, np. wiersz 0: 1·(1, 2, 0) − 3·(2, 0, −1) = (−5, 2, 3).

```
                                     y = A·x = (-11, 6, 9.5, 0, 18)
    [ 1.0  2.0   .  ]                          [ -5   2   3 ]
B = [  .   1.0   .  ]                          [  0   0   2 ]
    [  .    .   1.0 ]                C = A·B = [ 1.5  7   0 ]
    [ 2.0   .  -1.0 ]                          [  0   0   0 ]
                                               [ 10  -1  -5 ]
```

```bash
./sparrow spmv all file data/example_A.csv data/example_x.csv y.csv    # y.csv = data/example_y.csv
./sparrow spmm all file data/example_A.csv data/example_B.csv C.csv    # C.csv = data/example_C.csv
```

### MC2, MR2, RND1, RND2

```bash
mkdir -p results
./sparrow spmm all file data/MC2.csv data/MR2.csv results/MC2_MR2.csv
./sparrow spmm all file data/MR2.csv data/MC2.csv results/MR2_MC2.csv
./sparrow spmm all file data/RND1.csv data/RND2.csv results/RND1_RND2.csv
```

| iloczyn (niezera w pliku C) | CPU | COO | CSR scalar | CSR vector | CSC | cuSPARSE |
|---|---|---|---|---|---|---|
| MC2·MR2 (1 048 576, całe C) | 0,36 | **0,013** | 0,280 | 0,014 | 0,031 | 0,525 |
| MR2·MC2 (1) | 0,10 | **0,008** | 0,172 | 0,191 | **0,008** | 0,127 |
| RND1·RND2 (96 726, 9%) | 0,19 | 0,021 | 0,081 | **0,012** | 0,015 | 0,175 |

- **MC2·MR2** (kolumna razy wiersz): dwie macierze po 1024 niezera dają C w całości gęste, każdy element 3,75.
  CSR scalar jest 20× wolniejszy od CSR vector, bo jeden wątek pisze cały wiersz C.
- **MR2·MC2** (wiersz razy kolumna): wszystkie 1024 iloczyny trafiają do jednego C[2][2] = 3840. CSR liczy ten
  jeden wiersz jednym wątkiem albo warpem, a COO i CSC rozkładają go na 1024 warpy i są ok. 20× szybsze, mimo
  `atomicAdd` do jednego adresu. Przy nierównych wierszach wygrywa podział po niezerach.
- **RND1·RND2:** w 3 polach C iloczyny się znoszą i suma wychodzi 0, więc plik ma 96 726 niezer. cuSPARSE
  w wypisie podaje 96 729, bo liczy każde pole, do którego trafił jakiś iloczyn, także te z sumą 0.

Pliki wyników z RTX 5070 i T4 są identyczne co do bajtu, a niezależny rachunek na ułamkach w Pythonie zgadza
się z nimi co do każdego elementu.

---

## 9. Testy na danych generowanych

Karty: RTX 5070 (48 SM, 672 GB/s, L2 48 MB, CUDA 13.0) i Tesla T4 na gpunode3 (40 SM, 320 GB/s, L2 4 MB,
CUDA 12.6). CPU jednowątkowe. W tabelach RTX 5070; pełne wypisy (GFLOP/s, GB/s, % peak, wszystkie etapy):
`results/rtx5070.txt` i `results/t4.txt`. Wszystkie 127 sprawdzeń przechodzi na obu kartach.

cuSPARSE uruchamiamy na naszych tablicach w każdym formacie (w wypisie: cuSPARSE COO, CSR, CSC); w tabelach
SpMV jest wersja na CSR. W SpMM cuSPARSE to SpGEMM, który daje rzadkie C.

> **Uwaga do porównania z cuSPARSE.** Nasze macierze są regularne (podobne długości wierszy), czyli to łatwy
> przypadek dla prostych kerneli, a w SpMV wszyscy dochodzimy do tej samej ściany przepustowości. Na macierzach
> z kilkoma bardzo długimi wierszami wygrałby najpewniej cuSPARSE, który dzieli pracę według liczby niezer.

**SpMV, A losowa 500 000 × 500 000**

| niezer / wiersz | CPU | COO | CSR scalar | CSR vector | CSC | cuSPARSE |
|---|---|---|---|---|---|---|
| 3 | 3,5 | 0,039 | **0,035** | 0,167 | 0,036 | 0,057 |
| 9 | 5,0 | 0,143 | 0,111 | 0,179 | **0,109** | 0,152 |
| 17 | 6,6 | 0,367 | 0,223 | 0,258 | **0,205** | 0,250 |
| 33 | 10,5 | 1,101 | 0,491 | **0,374** | 0,433 | 0,478 |
| 65 | 18,5 | 3,190 | 1,083 | **0,699** | 0,932 | 0,931 |

**SpMV, A pasmowa 500 000 × 500 000, półszerokość pasma k**

| k (niezer / wiersz) | CPU | COO | CSR scalar | CSR vector | CSC | cuSPARSE |
|---|---|---|---|---|---|---|
| 1 (3) | 0,6 | 0,014 | **0,010** | 0,149 | **0,010** | 0,018 |
| 4 (9) | 1,7 | 0,103 | **0,019** | 0,148 | 0,024 | 0,066 |
| 8 (17) | 3,4 | 0,297 | 0,132 | 0,304 | 0,133 | **0,126** |
| 16 (33) | 5,3 | 0,835 | 0,247 | 0,363 | 0,267 | **0,237** |
| 32 (65) | 11,2 | 2,271 | 0,576 | 0,462 | 0,662 | **0,416** |

**SpMM, A 100 000 × 1000 (1M niezer) × B losowa 1000 × 1000**

| B: niezer / wiersz (wypełnienie C) | CPU | COO | CSR scalar | CSR vector | CSC | cuSPARSE |
|---|---|---|---|---|---|---|
| 1 (1%) | 30 | 1,46 | 1,05 | 0,98 | 1,03 | **0,23** |
| 10 (10%) | 48 | 1,95 | 4,79 | **1,82** | 3,90 | 2,09 |
| 100 (63%) | 78 | 2,93 | 21,35 | **2,49** | 5,77 | 33,70 |

**SpMM, A i B pasmowe 10 000 × 10 000**

| k (wypełnienie C) | CPU | COO | CSR scalar | CSR vector | CSC | cuSPARSE |
|---|---|---|---|---|---|---|
| 1 (0,05%) | 23 | 0,72 | 0,68 | 0,65 | 0,71 | **0,13** |
| 8 (0,3%) | 25 | 0,97 | 0,73 | 0,66 | 0,86 | **0,25** |
| 32 (1,3%) | 37 | 1,88 | 2,39 | **0,95** | 2,60 | 4,64 |

**Obserwacje**

1. **GPU vs CPU.** Najlepszy nasz kernel jest 20-100× szybszy od CPU, ale kopiowanie trwa dłużej niż liczenie:
   wysłanie A (CSR) na GPU to 20-100 czasów SpMV, a pobranie gęstego C (400 MB) ok. 180 ms. GPU opłaca się, gdy
   dane zostają na karcie na wiele operacji.
2. **Scalar vs vector.** Przy krótkich wierszach wygrywa wątek na wiersz (CSR scalar, tu też CSC), przy długich
   CSR vector: przy 3 niezerach CSR vector jest 5× wolniejszy, bo 29 z 32 wątków nie ma pracy. Granica leży
   w okolicy rozmiaru warpu: 17-33 niezer na wiersz dla macierzy losowych, 33-65 dla pasmowych (ten sam
   wniosek co u Bella i Garlanda).
3. **Pasmo.** Przy 17-65 niezerach na wiersz macierz pasmowa jest zwykle 1,2-2,2× szybsza od losowej, bo sąsiednie wiersze czytają te same
   elementy x z cache. Przy k ≤ 4 cała mieści się w 48 MB L2 i program pokazuje ponad 100% peak.
4. **SpMM vs cuSPARSE.** Gdy iloczynów jest mało, cuSPARSE jest 2,5-5× szybszy; gdy dużo, wygrywamy my (B 100
   na wiersz: 13×). Nasze kernele mają podłogę ok. 0,7 ms (zerowanie 400 MB gęstego C), ale iloczyn jest tani,
   bo jego miejsce w C znamy od razu. cuSPARSE każdy iloczyn scala z rzadkim wierszem wyniku, więc przegrywa
   nawet przy C wypełnionym w 1,3% (k = 32: 4,64 ms przy naszych 0,95 ms).
5. **T4 (gpunode3).** Wszystko jest wolniejsze, a różnice między kartami biorą się głównie z 12× mniejszego L2
   (4 MB zamiast 48 MB):
   - kernele z odczytami łączonymi (CSR vector przy długich wierszach, cuSPARSE) są ok. 2-3,5× wolniejsze, czyli
     trochę więcej niż stosunek przepustowości (2,1×);
   - te z rozrzuconym dostępem tracą dużo więcej: CSC przy 65 niezerach na wiersz trwa 17,5 ms przy 2,2 ms
     CSR vector, a granica scalar / vector przesuwa się na 9-17 niezer;
   - w SpMM z losową B (10 i 100 na wiersz) najlepszy z naszych jest COO, przy 100 2,3× szybszy od CSR vector.
     Najpewniej CSR vector, który robi `+=` (czyta C), czeka na wiersze C niemieszczące się w L2, a `atomicAdd`
     w COO idzie do pamięci bez czekania (nie sprawdzaliśmy tego profilerem);
   - na macierzach z `data/` najszybsze są te same warianty co na RTX.

---

## 10. Podsumowanie

**Poprawność.** `./sparrow` to 127 sprawdzeń z CPU na 21 zestawach danych, w tym pliki z `data/` i przypadki
brzegowe (pusty wiersz, macierze niekwadratowe, C całe gęste albo z jednym niezerem). Wszystkie przechodzą
na RTX 5070 i na T4, a `compute-sanitizer` nie pokazuje błędów pamięci ani wycieków.

**Wydajność.** Kernele to wersje podstawowe: SpMV według Bella i Garlanda, SpMM to ta sama logika na rzadkiej B.
Najlepsze nasze SpMV wykorzystują na RTX ok. 55-85% przepustowości pamięci, cuSPARSE do 95%. Ponieważ SpMV jest
memory-bound, cuSPARSE na regularnych macierzach nie może być od nas dużo szybszy. W SpMM wygrywamy, gdy
iloczynów jest dużo, a przegrywamy, gdy jest ich mało.

---

## 11. Źródła

- K. Kaczmarski, *Procesory graficzne w zastosowaniach obliczeniowych*, slajdy do wykładu, MiNI PW,
  semestr zimowy 2026/2027.
- N. Bell, M. Garland, *Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented Processors*,
  SC'09, 2009.
- F. G. Gustavson, *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted Transposition*,
  ACM TOMS 4(3), 1978: https://doi.org/10.1145/355791.355796
- W. Hwu, D. Kirk, I. El Hajj, *Programming Massively Parallel Processors*, wyd. 5, rozdz. *Sparse matrix
  computation*.
- NVIDIA, *cuSPARSE Library*: https://docs.nvidia.com/cuda/cusparse/
