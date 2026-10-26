# Submission7: L1 dari resume 10 run (26 Okt 2026)

- Entri Kaggle 7 (`submission_L1.csv`, LB **0.93074**, terbaik per 26 Okt).
- Notebook resume dari cache Submission5 + XLM-R-large seed 7 & 2026 (Colab A100, ± 1 jam), ditambah sel `9.5` (post-smoothing) dan `9.7` (kandidat bobot tetap).
- L1 = TF-IDF 0,2 + rata 6 run large (IndoBERT-large ×3, XLM-R-large ×3): CV 0.93476, nested 0.92843. Detail: `Experiments/README.md` (E32, E34).
- Catatan: notebook ini **bukan** notebook pengumpulan (model lama dimuat dari cache). Konfigurasi L1 dijalankan bersih di notebook v6 → `Result/Submission8/`.

Isi folder (dari Drive `ACTION2026_eksperimen_A/`): notebook ter-run, `cv_summary.json`, `fixed_weight_candidates.csv`, `post_smoothing_ablation.csv`, `submission_L1.csv` (+ submisi kandidat lain bila perlu).
