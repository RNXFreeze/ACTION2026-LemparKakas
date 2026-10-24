# ACTION 2026: Data Mining Competition (Workspace Tim Lempar Kakas, ITB)

**Tim:** Muhammad Raihan Nazhim Oktana (13523021) · Hanif Kalyana Aditya (13523041) · Ferdin Arsenarendra Purtadi (13523117)

| Path | Isi |
|---|---|
| `Spesifikasi/Spesifikasi_Lomba_ACTION2026.md` | Ringkasan lengkap aturan, metric, format submisi, berkas akhir, kriteria nilai, leaderboard snapshot |
| `EDA/EDA_ACTION2026.md` + `EDA/figures/` | Temuan EDA, rancangan cleaning (urutan & alasannya), gambar siap pakai untuk Technical Report |
| `Analysis/Analysis_ACTION2026.md` | Alasan pemilihan model, hasil training/CV, analisis kesalahan, **changelog eksperimen**, rencana percobaan (§7), penjelasan wilayah abu-abu (§8) |
| `ACTION2026_DataMining_LemparKakas_Colab.ipynb` | **Notebook utama v5 (Google Colab)**: TF-IDF + IndoBERTweet + IndoBERT-p1 (2 seed) + XLM-R-base + **IndoBERT-large (3 seed)** + **XLM-R-large**, 2 epoch (epoch terakhir), kamus bahasa daerah, bobot blend S6 (paling rata di antara yang hampir seri). Data via gdown → `/content/dataset`, output → `/content/output` |
| `ACTION2026_DataMining_LemparKakas_Local.ipynb` | Versi lokal (path `Data/` → `outputs/`, batch 8). Kode identik, hanya beda load data, path & batch. Model large (IndoBERT-large, XLM-R-large) **tidak muat** di GPU 6 GB: hapus run itu bila dijalankan lokal |
| `Result/Submission1/` – `Result/Submission3/` | Notebook ter-run + CV + submission tiap submisi (v2, v3, v4) |
| `Abu-Abu/` | **Ide post-context yang disimpan** (notebook varian berbasis v2 + rencana, kriteria, template pertanyaan ke panitia). Belum dipakai |
| `Data/` | `train.csv`, `test.csv`, `sample_submission.csv`, `data.zip`. **Tidak di-commit** (`.gitignore`, Aturan 2.3) |

## Struktur notebook (gaya template Gemastik)
`1. Import Library` → `2. Load Datasets` → `3. Configurations` → `4. EDA` → `5. Data Cleaning` → `6. K-Fold` → `7. Training Loop` (TF-IDF + Transformer multi-seed/multi-backbone) → `8. Evaluation & Confusion Matrix` (kandidat S4/S5/S6 + threshold) → `9. Inference` → `10. Submission` (+ save artifacts & zip)

**Tanpa wilayah abu-abu:** data test hanya dipakai untuk inferensi. Tidak ada post-context / agregasi prediksi test, dan kosakata Caesar decoder hanya dari train.

## Cara run (Colab)
v5 memakai resep & kamus baru, jadi **wajib mode Full**: biarkan `RESUME_ZIP_ID = ""` (zip Submission2/3 akan ditolak oleh pengaman `cleaning_signature.txt`).

| Konfigurasi | Waktu (A100) | Waktu (L4) |
|---|---|---|
| **Default** (8 run, lihat sel 3) | ± 2 jam 40 menit | ± 5,5 jam |
| Hemat: hapus baris `xlm-roberta-large` dan IndoBERT-large seed `2026` | ± 1 jam 50 menit | ± 4 jam |

Lalu **Runtime > Restart and run all**, dan download **sebelum runtime mati**:
- `/content/ACTION2026_DataMining_LemparKakas_output_light.zip` (tanpa `.pth`): semua `submission_*.csv`, CV, OOF. Bisa dipakai sebagai `RESUME_ZIP_ID` untuk run v5 berikutnya (misalnya menambah seed).
- Zip full (dengan `.pth`, ± 20 GB) hanya dibuat bila `save_full_zip = True`. Pakai **hanya untuk run final** pengumpulan.

Catat tabel kandidat (sel 8.1) dan LB ke `Analysis/Analysis_ACTION2026.md` §6.

## Kandidat ensemble (otomatis di sel 8.1)
| Kandidat | Isi | Bobot |
|---|---|---|
| S4 | TF-IDF + semua backbone | Aturan v4 (shortlist 30 CV terbaik → robust score tertinggi). Pembanding saja |
| S5 | TF-IDF + semua run Transformer | Rata: TF-IDF 0.2, sisanya dibagi rata per run |
| **S6** (final) | TF-IDF + semua backbone | **Paling rata** (entropi maksimum) di antara kombinasi grid 0.1 yang CV-nya ≤ 0,003 di bawah CV terbaik |

`submission_file.csv` = **S6** (`CFG.final_candidate`). Alasan: uji nested penuh (Analysis E26) menunjukkan aturan ini paling jujur (0.92356) dibanding aturan v4 (0.91530).

> **Catatan membaca CV v5:** v5 selalu memakai epoch terakhir (tidak memilih epoch terbaik dari data validasi), jadi CV-nya lebih jujur dan **lebih rendah** dari CV v4. Bandingkan lewat nested-threshold CV dan LB.

## Riwayat hasil training (Mean Column-wise Macro F1, OOF non-X)
| Run | Notebook | TF-IDF | IndoBERTweet | Blend | Final | LB | Catatan |
|---|---|---|---|---|---|---|---|
| E12 (12 Okt, Colab L4, 31,8 menit) | Versi awal (**abu-abu**: kosakata Caesar train+test + LR stacker post-context 9-label) | 0.8409 | 0.9214 | 0.9219 | **0.8958** ❌ | – | Stacker post-context **menurunkan** skor; submission run ini sebaiknya tidak dipakai. Detail: Analysis E12–E14, `Abu-Abu/Rencana_Abu_Abu.md` |
| E17 / Submission1 (12 Okt, Colab L4, ± 35 menit) | Notebook v2 (**tanpa abu-abu**) | 0.8409 | 0.9179 | 0.9193 (TF-IDF 0.15) | **0.9193** (std fold 0.029) | **0.91875** (rank 6) | Artefak: `Result/Submission1/`. Selisih CV–LB hanya −0,0006 |
| E19 / Submission2 (13 Okt, Colab L4, ± 2 jam 15 menit) | Notebook v3 (P1 + P2 + P4) | 0.8409 | 0.9207 (rata-rata 3 seed) · IndoBERT-p1 0.9193 | S1 0.9198 · S2 0.9205 | **S3 0.92437** (std fold 0.015) | **0.92482** (rank 10) | Artefak: `Result/Submission2/`. Selisih CV–LB +0,0005 |
| E24 / Submission3 (14 Okt, Colab A100, resume-light, ± 1 jam) | Notebook v4 (T1 + T2 + T3) | 0.8409 | 0.9207 (rata-rata 3 seed) · IndoBERT-p1 0.9193 · XLM-R 0.9143 · **IndoBERT-large 0.9278** | S3 0.92433 · S5 0.92771 (LB 0.92502) | **S4 0.93129** (std fold 0.014, nested 0.92642) | **0.92732** (rank 8) | Artefak: `Result/Submission3/`. Bobot S4: TF-IDF 0.2 / IndoBERTweet 0 / IndoBERT-p1 0.2 / XLM-R 0.3 / IndoBERT-large 0.3. `submission_S1/S2.csv` di folder ini adalah sisa dari zip resume Submission2 (abaikan). Selisih CV–LB **−0,0040** |
| E27 / Submission4 | Notebook v5 (U1–U7, mode Full) | … | … | … | … | … | Isi setelah run Colab. CV v5 lebih jujur (epoch terakhir), bandingkan lewat nested & LB |

## Parameter yang sering diubah
| Parameter | Default | Keterangan |
|---|---|---|
| `RESUME_ZIP_ID` (sel 2, Colab) | `""` | ID Google Drive file `output_light.zip` **v5** dari run sebelumnya, untuk melewati model yang sudah dilatih |
| `regional_slang` (sel 3) | `True` | Kamus bahasa Jawa/Sunda (64 kata yang muncul ≥ 3× di train). Mengubah teks input (wajib mode Full bila diganti) |
| `save_full_zip` (sel 3) | `False` | `True` = buat zip lengkap dengan `.pth` (± 20 GB). Hanya untuk run final |
| `CFG.transformer_runs` | 8 run (lihat sel 3) | Daftar `{"model", "seed"}`, opsional `"epochs"` / `"lr"` per run. Model sama dengan seed berbeda otomatis dirata-rata |
| `CFG.blend_tie` | `0.003` | Toleransi "hampir seri" untuk bobot S6 |
| `CFG.final_candidate` | `"S6"` | Kandidat yang ditulis ke `submission_file.csv` |
| `CFG.resume` | `True` | Fold yang file `.npy`-nya sudah ada di `output_dir` dilewati. Runtime baru = `output_dir` kosong = full run |

## Berkas pengumpulan akhir
- `submission_file.csv`
- `ACTION2026_DataMining_<JudulLaporan>_LemparKakas.PDF` (≤ 15 hal, ≤ 8 MB, + Surat Orisinalitas bermeterai + Turnitin)
- `ACTION2026_DataMining_LemparKakas.zip`, berisi notebook **yang sudah Restart & Run-All** (rename menjadi `ACTION2026_DataMining_LemparKakas.ipynb`) + isi `output_dir` dari run final
