# Submission9: Notebook eksperimen refit + ASL (26–27 Okt 2026)

- Entri Kaggle 9 (`submission_FULL100.csv`, LB **0.93245**) dan 10 (`submission_L1_fold.csv`, LB **0.93019**, pembanding 5-fold dari run yang sama).
- Rencana awal: resume dari cache 10 run, tetapi `RESUME_ZIP_ID` gagal sehingga **semua 10 run dilatih ulang dari nol** (jadi replikasi independen ketiga L1: CV 0.93549, nested 0.93034).
- Sel 9.9 (refit 100% train): FULL50 mengubah 0,19% sel, FULL100 0,37%; persentase positif per label tidak bergeser. **Refit +0,0023 LB vs pasangan 5-fold-nya → dipakai di v7.**
- Sel 9.10 (Asymmetric Loss, XLM-R-large s42): CV 0.92370 vs BCE 0.93051 (−0,0068), nested −0,0063, membaik 1/5 fold → **ditolak**.

Isi folder: notebook ter-run, `cv_summary.json`, `full_refit_experiment.csv`, `asl_experiment.csv`, `submission_FULL100.csv`, `submission_L1_fold.csv`.
