"""Build the Person 1 slide deck from the report figures.

Usage: .venv/bin/python slides/make_deck.py
Output: slides/rain-in-australia-slides.pptx (16:9, Polish text).
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
OUT = ROOT / "slides" / "rain-in-australia-slides.pptx"

NAVY = RGBColor(0x1F, 0x2D, 0x3D)
ACCENT = RGBColor(0xD9, 0x6B, 0x1E)
GREY = RGBColor(0x6B, 0x72, 0x80)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG = RGBColor(0xF7, 0xF8, 0xFA)

W, H = Inches(13.333), Inches(7.5)


def _metrics() -> dict[str, dict]:
    return {
        model: json.loads((ROOT / "reports" / f"metrics_{model}.json").read_text())
        for model in ("knn", "decision-tree", "gradient-boosting")
    }


def _blank(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = BG
    return slide


def _title(slide, text: str, subtitle: str | None = None) -> None:
    bar = slide.shapes.add_shape(1, 0, 0, Inches(0.16), H)
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()

    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), W - Inches(1.2), Inches(1.1))
    frame = box.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(30)
    run.font.bold = True
    run.font.color.rgb = NAVY
    run.font.name = "DejaVu Sans"
    if subtitle:
        sub = slide.shapes.add_textbox(Inches(0.62), Inches(1.25), W - Inches(1.2), Inches(0.4))
        r = sub.text_frame.paragraphs[0].add_run()
        r.text = subtitle
        r.font.size = Pt(14)
        r.font.color.rgb = GREY
        r.font.name = "DejaVu Sans"


def _rich(paragraph, text: str, size: int, color: RGBColor = NAVY) -> None:
    """Split '**bold**' markers into runs."""
    for index, chunk in enumerate(text.split("**")):
        if not chunk:
            continue
        run = paragraph.add_run()
        run.text = chunk
        run.font.size = Pt(size)
        run.font.bold = index % 2 == 1
        run.font.color.rgb = ACCENT if index % 2 == 1 else color
        run.font.name = "DejaVu Sans"


def _bullets(slide, items, left=Inches(0.65), top=Inches(1.75),
             width=Inches(6.1), height=Inches(5.2), size=18) -> None:
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    first = True
    for level, text in items:
        paragraph = frame.paragraphs[0] if first else frame.add_paragraph()
        first = False
        paragraph.level = level
        paragraph.space_after = Pt(6 if level == 0 else 3)
        _rich(paragraph, ("• " if level == 0 else "–  ") + text,
              18 if level == 0 else 15,
              NAVY if level == 0 else GREY)


def _figure(slide, name: str, left, top, max_w, max_h) -> None:
    path = FIGURES / name
    if not path.exists():
        raise SystemExit(f"missing figure {path}; run rain-eda first")
    with Image.open(path) as image:
        w, h = image.size
    scale = min(max_w / w, max_h / h)
    width, height = int(w * scale), int(h * scale)
    slide.shapes.add_picture(
        str(path),
        Emu(int(left + (max_w - width) / 2)),
        Emu(int(top + (max_h - height) / 2)),
        width=Emu(width),
        height=Emu(height),
    )


def _table(slide, rows, left, top, width, col_widths=None, size=13) -> None:
    shape = slide.shapes.add_table(len(rows), len(rows[0]), left, top, width,
                                   Inches(0.42 * len(rows)))
    table = shape.table
    if col_widths:
        for column, share in enumerate(col_widths):
            table.columns[column].width = Emu(int(width * share))
    for row_index, row in enumerate(rows):
        for column, value in enumerate(row):
            cell = table.cell(row_index, column)
            cell.text = ""
            paragraph = cell.text_frame.paragraphs[0]
            run = paragraph.add_run()
            run.text = str(value)
            run.font.size = Pt(size)
            run.font.name = "DejaVu Sans"
            run.font.bold = row_index == 0
            run.font.color.rgb = WHITE if row_index == 0 else NAVY
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if row_index == 0 else WHITE
            cell.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT


def build() -> Path:
    metrics = _metrics()
    knn = metrics["knn"]["validation"]
    tree = metrics["decision-tree"]["validation"]
    hgb = metrics["gradient-boosting"]["validation"]
    data = json.loads((ROOT / "reports" / "dataset.json").read_text())
    eda = json.loads((ROOT / "reports" / "eda_summary.json").read_text())

    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # 1 — title
    slide = _blank(prs)
    box = slide.shapes.add_textbox(Inches(0.9), Inches(2.0), W - Inches(1.8), Inches(2.4))
    frame = box.text_frame
    frame.word_wrap = True
    title_run = frame.paragraphs[0].add_run()
    title_run.text = "Rain in Australia"
    title_run.font.size = Pt(54)
    title_run.font.bold = True
    title_run.font.color.rgb = NAVY
    title_run.font.name = "DejaVu Sans"
    second = frame.add_paragraph()
    run = second.add_run()
    run.text = "Przygotowanie danych, inżynieria cech i Model 1"
    run.font.size = Pt(26)
    run.font.color.rgb = ACCENT
    run.font.name = "DejaVu Sans"
    footer = slide.shapes.add_textbox(Inches(0.9), Inches(5.6), W - Inches(1.8), Inches(1.0))
    text = footer.text_frame.paragraphs[0].add_run()
    text.text = ("Osoba 1 · klasyfikacja binarna RainTomorrow\n"
                 f"{data['rows_total']:,} obserwacji · {eda['locations']} stacji · "
                 "70/30 stratified split")
    text.font.size = Pt(15)
    text.font.color.rgb = GREY
    text.font.name = "DejaVu Sans"

    # 2 — dataset
    slide = _blank(prs)
    _title(slide, "Zbiór danych", "Kaggle: jsphyg/weather-dataset-rattle-package")
    _bullets(slide, [
        (0, "**145 460** obserwacji × 23 kolumny, 49 stacji, 10 lat"),
        (0, "Zakres dat: 2007-11-01 … 2017-06-25"),
        (0, "**3 267** wierszy bez `RainTomorrow` usunięto → **142 193**"),
        (0, "Duplikaty: 0"),
        (0, "Klasa pozytywna: **31 877 (22,42%)**"),
        (1, "klasyfikator „zawsze No” ma 77,58% accuracy"),
        (0, "Podział 70/30 ze stratyfikacją: 99 535 / 42 658"),
        (0, "Dane surowe i przetworzone poza repozytorium; odtwarzalne jedną komendą"),
    ])
    _table(slide, [
        ["Parametr", "Wartość"],
        ["Wiersze surowe", "145 460"],
        ["Wiersze modelowane", "142 193"],
        ["Kolumny wejściowe", "31"],
        ["Cechy po transformacji", f"{data['features_transformed']}"],
        ["Udział klasy Yes", "22,42%"],
    ], Inches(7.1), Inches(2.0), Inches(5.4), [0.6, 0.4])

    # 3 — missingness
    slide = _blank(prs)
    _title(slide, "Braki danych", "Cztery kolumny koncentrują 80% problemu")
    _figure(slide, "fig_missingness.png", Inches(0.5), Inches(1.7), Inches(5.6), Inches(5.4))
    _bullets(slide, [
        (0, "Sunshine **47,7%**, Evaporation **42,8%**"),
        (0, "Cloud3pm 40,2%, Cloud9am 37,7%"),
        (0, "Pressure9am/3pm ~9,9%"),
        (0, "Pozostałe kolumny ≤ 2,5%"),
        (0, "**27,7% wierszy** nie ma kompletu czterech kolumn"),
        (1, "→ dropna usunąłby 39 443 obserwacji"),
        (0, "Kolumny „ciężkie” są imputowane, nie odrzucane"),
    ], left=Inches(6.5), width=Inches(6.3))

    # 4 — missingness by station
    slide = _blank(prs)
    _title(slide, "Braki zależą od stacji", "Dlaczego samo Location × Month nie wystarcza")
    _figure(slide, "fig_missingness_heatmap.png", Inches(0.4), Inches(1.6), Inches(4.6), Inches(5.6))
    _bullets(slide, [
        (0, "**19 z 49 stacji** nigdy nie raportuje Sunshine"),
        (0, "Evaporation: 15 stacji na 100% braków"),
        (0, "Mediana w grupie Location × Month jest dla nich niezdefiniowana"),
        (0, "Stąd łańcuch fallbacków:"),
        (1, "Location × Month (n ≥ 30)"),
        (1, "→ mediana stacji"),
        (1, "→ mediana miesiąca"),
        (1, "→ mediana globalna"),
    ], left=Inches(5.4), width=Inches(7.4))

    # 5 — cleaning + outliers
    slide = _blank(prs)
    _title(slide, "Czyszczenie i wartości odstające", "Płoty 1,5 IQR — raportowane, nie egzekwowane")
    _figure(slide, "fig_outliers.png", Inches(0.4), Inches(1.6), Inches(5.9), Inches(3.3))
    _figure(slide, "fig_missing_pattern.png", Inches(0.5), Inches(5.15), Inches(4.8), Inches(2.0))
    _bullets(slide, [
        (0, "Rainfall zero-inflacyjny (63% zer) → płot 2 mm"),
        (1, "25 228 „odstających” to zwykłe dni z deszczem"),
        (0, "Ulewy to **klasa, którą przewidujemy** — obcinanie niszczy sygnał"),
        (0, "log1p tylko na 4 nieujemnych, skośnych kolumnach"),
        (0, "Drzewa odporne na transformacje monotoniczne"),
        (0, "k-NN: standaryzacja + wagi odległościowe (k=75)"),
        (0, "Płoty raportowane w EDA, nie egzekwowane"),
    ], left=Inches(6.5), width=Inches(6.4), top=Inches(1.75))

    # 6 — class balance
    slide = _blank(prs)
    _title(slide, "Niezbalansowanie klas", "Dlaczego accuracy nie jest metryką główną")
    _figure(slide, "fig_class_balance.png", Inches(0.6), Inches(1.8), Inches(6.0), Inches(4.6))
    _bullets(slide, [
        (0, "110 316 × No, 31 877 × Yes"),
        (0, "Reguła „zawsze No” = **77,58% accuracy**"),
        (0, "Model z AUC 0,88 i F1 0,57 jest lepszy, choć ma 85% accuracy"),
        (0, "Ranking modeli: **ROC AUC**, **average precision**, F1, precyzja/czułość"),
        (0, "Próg decyzyjny 0,5 jawnie raportowany"),
    ], left=Inches(6.9), width=Inches(5.9))

    # 7 — features table
    slide = _blank(prs)
    _title(slide, "Inżynieria cech", "Pięć wymaganych różnic + trzy cechy kalendarzowe/jakościowe")
    _table(slide, [
        ["Cecha", "Wzór", "Uzasadnienie"],
        ["TempRange", "MaxTemp − MinTemp", "dobowa amplituda"],
        ["PressureChange", "Pressure3pm − Pressure9am", "spadek ciśnienia w ciągu dnia"],
        ["HumidityChange", "Humidity3pm − Humidity9am", "przyrost wilgotności"],
        ["TempChange3pm9am", "Temp3pm − Temp9am", "tempo nagrzewania"],
        ["WindSpeedDiff", "WindSpeed3pm − WindSpeed9am", "zmiana prędkości wiatru"],
        ["Month", "miesiąc z Date", "sezonowość"],
        ["Season", "pora roku", "one-hot, brak skoku 12→1"],
        ["MissingHeavy", "liczba braków z 4 kolumn", "proxy instrumentacji stacji"],
    ], Inches(0.7), Inches(1.85), Inches(11.9), [0.22, 0.37, 0.41], size=13)
    note = slide.shapes.add_textbox(Inches(0.7), Inches(6.3), Inches(11.9), Inches(0.8))
    _rich(note.text_frame.paragraphs[0],
          "Różnice liczone **przed imputacją**, z surowych składników; surowe kolumny zostają "
          "(ablacja: +0,0024 AUC).", 13, GREY)

    # 8 — derived distributions
    slide = _blank(prs)
    _title(slide, "Cechy pochodne a klasa", "Rozkłady warunkowe dla RainTomorrow")
    _figure(slide, "fig_distributions_by_class.png", Inches(0.5), Inches(1.7), Inches(7.6), Inches(4.0))
    _figure(slide, "fig_raintoday.png", Inches(8.3), Inches(1.9), Inches(4.6), Inches(3.8))
    note = slide.shapes.add_textbox(Inches(0.7), Inches(6.0), Inches(11.9), Inches(1.0))
    _rich(note.text_frame.paragraphs[0],
          "RainToday: 46,4% vs 15,2% — ale model nie dzieli się na tej kolumnie, bo Rainfall "
          "niesie tę samą informację (ablacja bez zmian).", 14, GREY)

    # 9 — model 1
    slide = _blank(prs)
    _title(slide, "Model 1 — k-NN", "k = 75, wagi odległościowe, p = 2")
    _figure(slide, "fig_knn_k_curve.png", Inches(0.5), Inches(1.8), Inches(6.2), Inches(4.2))
    _bullets(slide, [
        (0, "Standaryzacja obowiązkowa: Rainfall σ ≈ 12, max 371"),
        (1, "bez niej metryka zdominowana przez jedną kolumnę"),
        (0, "49 kolumn one-hot Location wnosi realny sygnał (6,8% … 36,5%)"),
        (0, "CV: 3-fold stratified na 70% → AUC 0,8752"),
        (0, "p=1 dawało +0,0006 AUC, ale predykcja 8× wolniejsza"),
        (0, "Trening leniwy: fit ≈ 0 s, predykcja 7,5 s / 42 658 wierszy"),
    ], left=Inches(7.0), width=Inches(5.8))

    # 10 — results
    slide = _blank(prs)
    _title(slide, "Wyniki Modelu 1", "Zbiór walidacyjny: 42 658 wierszy, 22,42% klasy Yes")
    _figure(slide, "fig_roc_pr_knn.png", Inches(0.5), Inches(1.8), Inches(4.4), Inches(3.4))
    _figure(slide, "fig_confusion_knn.png", Inches(5.1), Inches(1.8), Inches(3.9), Inches(3.4))
    _table(slide, [
        ["Metryka", "Wartość"],
        ["ROC AUC", f"{knn['roc_auc']:.4f}"],
        ["Average precision", f"{knn['average_precision']:.4f}"],
        ["Accuracy", f"{knn['accuracy']:.4f}"],
        ["F1 (Yes)", f"{knn['f1']:.4f}"],
        ["Precyzja / czułość", f"{knn['precision']:.3f} / {knn['recall']:.3f}"],
    ], Inches(9.3), Inches(1.9), Inches(3.6), [0.55, 0.45], size=13)
    note = slide.shapes.add_textbox(Inches(0.7), Inches(5.6), Inches(11.9), Inches(1.2))
    _rich(note.text_frame.paragraphs[0],
          "Model dobrze szereguje, ale przy progu 0,5 jest konserwatywny: precyzja 0,80, "
          "czułość 0,44. Próg można przesunąć na podstawie prawdopodobieństw out-of-fold.",
          14, GREY)

    # 11 — comparison
    slide = _blank(prs)
    _title(slide, "Porównanie modeli", "Ten sam podział, ten sam preprocessing, te same foldy")
    _table(slide, [
        ["Model", "CV AUC", "AUC", "AP", "Accuracy", "F1"],
        ["k-NN (k=75, p=2)", f"{metrics['knn']['cv_best_auc']:.4f}", f"{knn['roc_auc']:.4f}",
         f"{knn['average_precision']:.4f}", f"{knn['accuracy']:.4f}", f"{knn['f1']:.4f}"],
        ["Drzewo (depth 10)", f"{metrics['decision-tree']['cv_best_auc']:.4f}",
         f"{tree['roc_auc']:.4f}", f"{tree['average_precision']:.4f}",
         f"{tree['accuracy']:.4f}", f"{tree['f1']:.4f}"],
        ["Gradient boosting (ref.)", "—", f"{hgb['roc_auc']:.4f}",
         f"{hgb['average_precision']:.4f}", f"{hgb['accuracy']:.4f}", f"{hgb['f1']:.4f}"],
    ], Inches(0.7), Inches(1.9), Inches(11.9), [0.28, 0.14, 0.14, 0.14, 0.15, 0.15], size=14)
    _bullets(slide, [
        (0, "k-NN: najlepszy ranking, konserwatywny próg — F1 0,57, czułość 0,44"),
        (0, "Drzewo: gorszy AUC, ale czułość **0,763** i F1 0,607 — lepsze przy progu 0,5"),
        (0, "Ablacje: bez 5 różnic −0,0024 AUC; imputacja grupowa ≈ globalna; RainToday nieużywane"),
        (0, "Gradient boosting: 3 s vs ~2 min strojenia k-NN — kompromis czas/jakość"),
    ], top=Inches(4.3), width=Inches(11.9), height=Inches(2.4))

    # 12 — limitations + handoff
    slide = _blank(prs)
    _title(slide, "Ograniczenia i przekazanie danych", "Co dalej mogą zrobić Osoba 2 i Osoba 3")
    _bullets(slide, [
        (0, "Podział losowy, nie chronologiczny (wymóg projektu)"),
        (0, "40–48% wartości w dwóch kolumnach jest imputowane"),
        (0, "Pojedyncze ziarno — brak estymacji wariancji"),
        (0, "Location: 49 kategorii, ryzyko przeuczenia przy małych stacjach"),
        (0, "k-NN trzyma cały zbiór uczący w pamięci"),
    ], top=Inches(1.7), width=Inches(6.0), height=Inches(3.2))
    box = slide.shapes.add_textbox(Inches(6.9), Inches(1.7), Inches(5.9), Inches(4.6))
    frame = box.text_frame
    frame.word_wrap = True
    heading = frame.paragraphs[0]
    run = heading.add_run()
    run.text = "Artefakty dla zespołu"
    run.font.size = Pt(18)
    run.font.bold = True
    run.font.color.rgb = NAVY
    run.font.name = "DejaVu Sans"
    for line in (
        "data/processed/train.csv  (99 535 × 32)",
        "data/processed/val.csv  (42 658 × 32)",
        "models/preprocessor.joblib  (126 cech)",
        "models/feature_names.json",
        "docs/handoff.md  — kontrakt użycia",
    ):
        paragraph = frame.add_paragraph()
        paragraph.space_before = Pt(4)
        _rich(paragraph, "• " + line, 13, NAVY)
    note = frame.add_paragraph()
    note.space_before = Pt(10)
    _rich(note, "Zasada: **nigdy nie dopasowuj preprocessora na val**", 13, GREY)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print(f"wrote {build()}")
