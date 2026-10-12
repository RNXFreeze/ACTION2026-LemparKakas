# ACTION 2026: Data Mining Competition (Workspace Tim Lempar Kakas, ITB)

**Tim:** Muhammad Raihan Nazhim Oktana (13523021) · Hanif Kalyana Aditya (13523041) · Ferdin Arsenarendra Purtadi (13523117)

| Path | Isi |
|---|---|
| `Spesifikasi/Spesifikasi_Lomba_ACTION2026.md` | Ringkasan lengkap aturan, metric, format submisi, berkas akhir, kriteria nilai, leaderboard snapshot |
| `EDA/EDA_ACTION2026.md` + `EDA/figures/` | Temuan EDA, rancangan cleaning (urutan & alasannya), gambar siap pakai untuk Technical Report |
| `Analysis/Analysis_ACTION2026.md` | Alasan pemilihan model, hasil training/CV, analisis kesalahan, **changelog eksperimen**, penjelasan wilayah abu-abu (§8) |
| `ACTION2026_DataMining_LemparKakas_Colab.ipynb` | **Notebook utama (Google Colab)**: data via gdown → `/content/dataset`, output → `/content/output` + zip |
| `ACTION2026_DataMining_LemparKakas_Local.ipynb` | Versi lokal (path `Data/` → `outputs/`, batch 8 untuk GPU 6 GB). Kode identik, hanya beda load data, path & batch |
| `Colab/` | Hasil run Colab pertama (E12, notebook versi awal), arsip pembanding |
| `Abu-Abu/` | **Ide post-context yang disimpan** (notebook varian siap pakai + rencana, kriteria, template pertanyaan ke panitia). Belum dipakai |
| `Data/` | `train.csv`, `test.csv`, `sample_submission.csv`, `data.zip` (jangan disebarkan, Aturan 2.3) |

## Struktur notebook (gaya template Gemastik)
`1. Import Library` → `2. Load Datasets` → `3. Configurations` → `4. EDA` → `5. Data Cleaning` → `6. K-Fold` → `7. Training Loop` (TF-IDF + IndoBERTweet) → `8. Evaluation & Confusion Matrix` (blend + threshold) → `9. Inference` → `10. Submission` (+ save artifacts & zip)

**Percobaan pertama = 100% tanpa wilayah abu-abu:** data test hanya dipakai untuk inferensi. Tidak ada post-context / agregasi prediksi test, dan kosakata Caesar decoder hanya dari train.

## Cara run (Colab)
1. Upload `ACTION2026_DataMining_LemparKakas_Colab.ipynb`, pilih Runtime GPU (L4 ± 35 menit), lalu **Runtime > Restart and run all**.
2. Download `/content/ACTION2026_DataMining_LemparKakas_output.zip` (berisi `submission_file.csv` + semua artefak) **sebelum runtime mati**.
3. Catat skor CV (sel 8.1) dan LB ke `Analysis/Analysis_ACTION2026.md` §6 (baris E17).

## Riwayat hasil training (Mean Column-wise Macro F1, OOF non-X)
| Run | Notebook | TF-IDF | IndoBERTweet | Blend | Final | LB | Catatan |
|---|---|---|---|---|---|---|---|
| E12 (12 Okt, Colab L4, 31,8 menit) | Versi awal (**abu-abu**: kosakata Caesar train+test + LR stacker post-context 9-label) | 0.8409 | 0.9214 | 0.9219 | **0.8958** ❌ | – | Stacker post-context **menurunkan** skor; submission run ini sebaiknya tidak dipakai. Detail: Analysis E12–E14, `Abu-Abu/Rencana_Abu_Abu.md` |
| E17 / Submission1 (12 Okt, Colab L4, ± 35 menit) | Notebook utama (**tanpa abu-abu**, kode identik template) | 0.8409 | 0.9179 | 0.9193 (TF-IDF 0.15) | **0.9193** (std fold 0.029) | **0.91875** (rank 6) | Artefak: `Result/Submission1/`. Selisih CV–LB hanya −0,0006 |

## Parameter yang sering diubah (`CFG`)
| Parameter | Default | Keterangan |
|---|---|---|
| `transformer_models` | `["indolem/indobertweet-base-uncased"]` | Tambah `"indobenchmark/indobert-base-p1"` untuk ensemble 2 backbone |
| `epochs` / `lr` | `3` / `3e-5` | Eksperimen berikutnya: `2` / `2e-5` (Analysis E14) |
| `resume` | `False` | `True` = lanjutkan fold yang sudah tersimpan di `output_dir` |

## Berkas pengumpulan akhir
- `submission_file.csv`
- `ACTION2026_DataMining_<JudulLaporan>_LemparKakas.PDF` (≤ 15 hal, ≤ 8 MB, + Surat Orisinalitas bermeterai + Turnitin)
- `ACTION2026_DataMining_LemparKakas.zip`, berisi notebook **yang sudah Restart & Run-All** (rename menjadi `ACTION2026_DataMining_LemparKakas.ipynb`) + isi `output_dir`
