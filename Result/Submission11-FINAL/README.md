# Submission11: Notebook v7 FINAL (27 Okt 2026, ± 17.00–20.15 WIB)

- Notebook yang dikumpulkan. Colab A100, run bersih dari nol (± 3 jam 20 menit).
- TF-IDF + IndoBERT-large-p1 ×3 + XLM-R-large ×3, bobot S5 (= L1), lalu **full-data refit** (section 9.2).
- CV 5-fold: **S5 0.93418 (nested 0.92572)**, per fold 0.914 / 0.939 / 0.917 / 0.943 / 0.938 · S4 0.9345 · S6 0.93389.
- Refit vs 5-fold: 0,34% sel berbeda; baris tanpa label 4,5% → 4,9%.
- `submission_file.csv` = FULL100 (refit) → entri Kaggle 11; `submission_S5.csv` = 5-fold → entri 12. LB: **refit 0.93202**, 5-fold 0.93029 (refit +0,0017; replikasi kedua efek refit setelah +0,0023 di Submission9). Keduanya dipilih sebagai submisi final di Kaggle.

Isi folder: notebook ter-run (versi beku), `cv_summary.json`, `cv_per_topic.csv`, `transformer_history.csv`, `submission_S4/S5/S6/file.csv`.
Bobot (36 `.pth`) dan zip light ada di Drive `ACTION2026_v7_backup/`.
