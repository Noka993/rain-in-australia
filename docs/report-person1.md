# Część 1 — przygotowanie danych, inżynieria cech i Model 1

Zakres odpowiedzialności: jakość danych wejściowych, skrypty przetwarzania,
konstrukcja cech, podział zbioru oraz pierwszy model klasyfikacyjny wraz z
doborem hiperparametrów. Wszystkie liczby w tekście pochodzą z artefaktów w
`reports/` i można je odtworzyć komendami z sekcji 12.

## 1. Zbiór danych

Wykorzystano publiczny zbiór *Rain in Australia* (Kaggle,
`jsphyg/weather-dataset-rattle-package`, plik `weatherAUS.csv`, 14 MB).

| Parametr | Wartość |
| --- | --- |
| Liczba obserwacji (surowe) | 145 460 |
| Liczba kolumn | 23 |
| Liczba stacji meteorologicznych | 49 |
| Zakres dat | 2007-11-01 … 2017-06-25 (3 436 dni) |
| Braki w zmiennej celu `RainTomorrow` | 3 267 (2,2%) |
| Obserwacje po czyszczeniu | 142 193 (0 duplikatów) |
| Klasa pozytywna (`Yes`) | 31 877 = **22,42%** |
| Accuracy klasyfikatora „zawsze No” | **77,58%** |

Niezbalansowanie klas jest na tyle duże, że accuracy nie może być metryką
główną — model zwracający zawsze `No` osiąga 77,6%.

## 2. Analiza braków danych

| Kolumna | % braków | Uwagi |
| --- | --- | --- |
| Sunshine | 47,7 | 19 z 49 stacji nigdy jej nie raportuje |
| Evaporation | 42,8 | |
| Cloud3pm | 40,2 | |
| Cloud9am | 37,7 | |
| Pressure9am / Pressure3pm | 9,9 / 9,8 | |
| WindDir9am / WindGustDir / WindGustSpeed | 7,0 / 6,6 / 6,5 | |
| pozostałe | ≤ 2,5 | |

Kluczowe spostrzeżenie: **39 443 wiersze (27,7%) nie mają jednocześnie
wszystkich czterech „ciężkich” kolumn** (Evaporation, Sunshine, Cloud9am,
Cloud3pm). Usunięcie niekompletnych wierszy oznaczałoby utratę ponad ćwiartki
danych i wyeliminowanie stacji o najsłabszej instrumentacji — dlatego braki są
imputowane, a nie odrzucane.

Rozkład klas a `RainToday`: dla `Yes` jutrzejszy deszcz występuje w 46,4%
przypadków, dla `No` w 15,2%, dla braków w 48,1%. Częstość klasy pozytywnej
zależy też od stacji (6,8% Woomera … 36,5% Portland) i miesiąca (19,3% styczeń …
26,9% lipiec).

## 3. Wartości odstające

Policzono płoty 1,5 IQR (`reports/eda_tables.md`, `reports/figures/fig_outliers.png`):

| Kolumna | p50 | p99 | max | Płot IQR | Poza płotem |
| --- | --- | --- | --- | --- | --- |
| Rainfall | 0,0 | 37,4 | 371,0 | −1,2 … 2,0 | 25 228 powyżej |
| Evaporation | 4,8 | 18,4 | 145,0 | −4,6 … 14,6 | 1 954 powyżej |
| Sunshine | 8,5 | 13,4 | 14,5 | −3,6 … 19,1 | 0 |
| WindGustSpeed | 39,0 | 81,0 | 135,0 | 5,5 … 73,5 | 3 006 powyżej |
| WindSpeed3pm / 9am | — | — | 40 / 40 | — | 2 458 / 1 739 powyżej |
| Pressure9am | 1017,6 | 1029,6 | 1041,0 | 1002,9 … 1032,9 | 865 poniżej, 309 powyżej |
| Humidity3pm | 51,0 | 92,0 | 100,0 | −3,0 … 109,0 | 0 |

**Decyzja: nie obcinamy i nie usuwamy wartości odstających.** `Rainfall` jest
zero-inflacyjny (63% zer), więc IQR wynosi 0, a płot degeneruje się do 2 mm —
25 228 „odstających” obserwacji to zwykłe dni z deszczem, a dni z ulewnym
deszczem są dokładnie klasą, którą przewidujemy. Cztery nieujemne, skośne
kolumny przechodzą przez `log1p` przed standaryzacją; drzewa są niewrażliwe na
transformacje monotoniczne, a k-NN korzysta z wag odległościowych (k=75), które
tłumią wpływ pojedynczych skrajnych sąsiadów.

## 4. Czyszczenie danych

1. Usunięcie 3 267 wierszy bez `RainTomorrow` (niemożliwe do etykietowania,
   `stratify` wymaga zdefiniowanej klasy).
2. Usunięcie duplikatów — w tym zbiorze nie występują.
3. Nadanie `row_id` po czyszczeniu, aby każdy wiersz dało się prześledzić
   między zbiorem uczącym i walidacyjnym.
4. Bez `dropna` na cechach — patrz sekcja 2.

## 5. Imputacja i kodowanie

Cała imputacja, skalowanie i kodowanie odbywa się **wewnątrz pipeline'u**
(`models/preprocessor.joblib`), dopasowanego wyłącznie na 70% uczącym:

* `GroupMedianImputer`: mediana w grupie `Location × Month` (tylko grupy z
  minimum 30 obserwacjami) → mediana stacji → mediana miesiąca → mediana
  globalna. Łańcuch jest konieczny, bo 19 stacji nie raportuje Sunshine i sama
  grupa `Location × Month` pozostawiłaby całe stacje z NaN.
* Zmienne kategoryczne (`Location`, kierunki wiatru, `RainToday`, `Season`) —
  `OneHotEncoder(handle_unknown="ignore")`.
* Kolumny liczbowe — `SimpleImputer(median)` + `StandardScaler`; cztery kolumny
  skośne dodatkowo `log1p`.
* Różnice cech są liczone **przed** imputacją, z surowych składników: mediana
  różnicy nie równa się różnicy median, a wiersz z jednym brakującym składnikiem
  nadal niesie informację.

Wynik: 31 kolumn wejściowych → **126** cech po transformacji, bez NaN i bez
wartości nieskończonych.

## 6. Inżynieria cech

Skonstruowano osiem cech (`docs/feature_spec.md`):

| Cecha | Wzór |
| --- | --- |
| `TempRange` | `MaxTemp − MinTemp` |
| `PressureChange` | `Pressure3pm − Pressure9am` |
| `HumidityChange` | `Humidity3pm − Humidity9am` |
| `TempChange3pm9am` | `Temp3pm − Temp9am` |
| `WindSpeedDiff` | `WindSpeed3pm − WindSpeed9am` |
| `Month` | miesiąc z `Date` |
| `Season` | pora roku (12–2 lato, 3–5 jesień, 6–8 zima, 9–11 wiosna) |
| `MissingHeavy` | liczba braków spośród czterech „ciężkich” kolumn (0–4) |

Surowych składników nie usuwamy — bezwzględny poziom `Pressure9am` niesie
informację, drzewa nie cierpią na współliniowość, a dla k-NN duplikaty to 5 z
126 wymiarów. Zamiast tego zmierzono ablację (gradient boosting, domyślne
parametry, ten sam podział):

| Wariant | ROC AUC | Average precision |
| --- | --- | --- |
| pełny pipeline | 0,8907 | 0,7495 |
| bez 5 różnic | 0,8883 | 0,7449 |
| mediana globalna zamiast grupowania | 0,8909 | 0,7501 |
| bez `RainToday` | 0,8907 | 0,7495 |

Różnice dają +0,0024 AUC. Imputacja grupowa nie jest lepsza od globalnej
(zostaje ze względu na wymóg projektu). `RainToday` jest redundantne wobec
ciągłego `Rainfall` — model nie dzieli się na tej kolumnie.

## 7. Podział zbioru

* 70% uczący / 30% walidacyjny, `train_test_split(..., stratify=y,
  random_state=42)`.
* **99 535** wierszy uczących, **42 658** walidacyjnych, udział klasy
  pozytywnej 22,42% w obu zbiorach.
* Zapisane artefakty dla pozostałych osób: `data/processed/train.csv`,
  `data/processed/val.csv`, `models/preprocessor.joblib`,
  `models/feature_names.json` (patrz `docs/handoff.md`).
* Zbiór walidacyjny nie jest używany do dopasowania żadnego parametru —
  ani imputacji, ani skalowania, ani progu decyzyjnego.

## 8. Model 1 — k-NN

Wybór: k-NN z metryką euklidesową, wagi odległościowe, `algorithm="brute"`
(126 wymiarów — drzewa KD nie dają przewagi), po obowiązkowej standaryzacji.
Bez standaryzacji `Rainfall` (σ ≈ 12, max 371) zdominowałby metrykę, a 49
kolumn one-hot `Location` wniosłoby ~40% odległości.

Dobór hiperparametrów: `GridSearchCV`, `StratifiedKFold(3)`, siatka
k ∈ {15, 31, 49, 75, 101} × waga `distance`, metryka p=2; dobór po ROC AUC na
zbiorze uczącym. Wybrano **k=75, p=2**. (Metryka miejska p=1 dawała +0,0006 AUC,
ale predykcja była 8× wolniejsza, więc odrzucono ją świadomie.)

Wyniki na zbiorze walidacyjnym (42 658 wierszy):

| Metryka | Wartość |
| --- | --- |
| ROC AUC | **0,8808** |
| Average precision | 0,7241 |
| Accuracy | 0,8502 |
| F1 (klasa `Yes`) | 0,5700 |
| Precyzja / czułość (`Yes`, próg 0,5) | 0,799 / 0,443 |
| CV ROC AUC (3-fold, 70%) | 0,8752 |

Model dobrze szereguje przypadki, ale przy progu 0,5 jest konserwatywny —
precyzja 0,80 przy czułości 0,44. Próg można przesunąć na podstawie
prawdopodobieństw out-of-fold, jeśli zależy nam na większej czułości.

## 9. Model pomocniczy — drzewo decyzyjne

Drzewo (`max_depth=10`, `min_samples_leaf=100`, `class_weight="balanced"`),
dobrane tą samą procedurą (CV AUC 0,8507):

| Metryka | Wartość |
| --- | --- |
| ROC AUC | 0,8533 |
| Average precision | 0,6792 |
| Accuracy | 0,7783 |
| F1 | 0,6068 |
| Precyzja / czułość | 0,504 / 0,763 |

Drzewo ma gorszy ranking (AUC), ale lepszą czułość i F1 przy progu 0,5; daje
też czytelne `feature_importances_`. k-NN pozostaje modelem nr 1, drzewo jest
punktem odniesienia i materiałem do wniosków o nieliniowości.

Dla kontekstu: gradient boosting (domyślne parametry, ten sam podział) osiąga
AUC 0,8905, AP 0,7494, F1 0,6362 — jest to model referencyjny dla kolejnych
osób, nie część Modelu 1.

## 10. Wnioski i ograniczenia

1. Jakość danych jest głównym wyzwaniem: 27,7% wierszy nie ma kompletu
   pomiarów, a 19 stacji nie raportuje Sunshine; bez łańcucha fallbacków
   imputacja grupowa zawodzi.
2. Inżynieria cech daje niewielki, ale powtarzalny zysk (+0,0024 AUC dla
   różnic); większy wpływ ma dobór modelu i standaryzacja.
3. k-NN jest kosztowny predykcyjnie (62 s dla 42 tys. wierszy przy p=1, 7,5 s
   przy p=2) i wymaga trzymania całego zbioru uczącego w pamięci.
4. Podział jest losowy, nie chronologiczny — wiersze z 2017 r. mogą uczyć
   model oceniany na 2009 r. Wymóg projektu zakłada stratyfikację; podział
   czasowy pozostaje pracą przyszłą.
5. Dwie kolumny są imputowane dla 40–48% obserwacji, więc ich wkład jest
   częściowo syntetyczny.
6. Wyniki oparte są na jednym ziarnie (`random_state=42`); brak estymacji
   wariancji między ziarnami.

## 11. Wkład w raport i skrypty

* `src/rain_in_australia/` — `data.py` (czyszczenie, podział), `features.py`
  (cechy, imputacja, pipeline), `dataset.py` (`rain-build`), `eda.py`
  (`rain-eda`), `train.py` (`rain-train`).
* `tests/` — 32 testy jednostkowe na danych syntetycznych.
* `docs/` — specyfikacja cech, opis zbioru, kontrakt przekazania danych.

## 12. Reprodukcja

```bash
.venv/bin/rain-build
.venv/bin/rain-eda
.venv/bin/rain-train --model knn --tune --plots        # ~2 min
.venv/bin/rain-train --model decision-tree --tune --plots
.venv/bin/rain-train --model gradient-boosting         # referencja, ~3 s
.venv/bin/pytest
```
