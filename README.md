# ACTION 2026: Data Mining Competition (Workspace Tim Lempar Kakas, ITB)

**Tim:** Muhammad Raihan Nazhim Oktana (13523021) · Hanif Kalyana Aditya (13523041) · Ferdin Arsenarendra Purtadi (13523117)

| Path | Isi |
|---|---|
| `Spesifikasi/Spesifikasi_Lomba_ACTION2026.md` | Ringkasan lengkap aturan, metric, format submisi, berkas akhir, kriteria nilai, leaderboard snapshot |
| `EDA/EDA_ACTION2026.md` + `EDA/figures/` | Temuan EDA, rancangan cleaning (urutan & alasannya), gambar siap pakai untuk Technical Report |
| `Analysis/Analysis_ACTION2026.md` | Alasan pemilihan model, hasil training/CV, analisis kesalahan, **changelog eksperimen**, rencana percobaan (§7), penjelasan wilayah abu-abu (§8) |
| `ACTION2026_DataMining_LemparKakas_Colab.ipynb` | **Notebook utama v4 (Google Colab)**: TF-IDF + IndoBERTweet 3 seed + IndoBERT-base-p1 + **XLM-RoBERTa-base** + **IndoBERT-large-p1**, pemilihan bobot robust (S3/S4/S5), opsi resume & kamus bahasa daerah. Data via gdown → `/content/dataset`, output → `/content/output` + 2 zip |
| `ACTION2026_DataMining_LemparKakas_Local.ipynb` | Versi lokal (path `Data/` → `outputs/`, batch 8). Kode identik, hanya beda load data, path & batch. IndoBERT-large **tidak muat** di GPU 6 GB: hapus run itu bila dijalankan lokal |
| `Result/Submission1/`, `Result/Submission2/` | Notebook ter-run + CV + submission tiap submisi (v2 dan v3) |
| `Abu-Abu/` | **Ide post-context yang disimpan** (notebook varian berbasis v2 + rencana, kriteria, template pertanyaan ke panitia). Belum dipakai |
| `Data/` | `train.csv`, `test.csv`, `sample_submission.csv`, `data.zip`. **Tidak di-commit** (`.gitignore`, Aturan 2.3) |

## Struktur notebook (gaya template Gemastik)
`1. Import Library` → `2. Load Datasets` → `3. Configurations` → `4. EDA` → `5. Data Cleaning` → `6. K-Fold` → `7. Training Loop` (TF-IDF + Transformer multi-seed/multi-backbone) → `8. Evaluation & Confusion Matrix` (kandidat S1/S2/S3 + threshold) → `9. Inference` → `10. Submission` (+ save artifacts & zip)

**Tanpa wilayah abu-abu:** data test hanya dipakai untuk inferensi. Tidak ada post-context / agregasi prediksi test, dan kosakata Caesar decoder hanya dari train.

## Cara run (Colab)
Pilih salah satu mode:

| Mode | Cara | Waktu (L4) |
|---|---|---|
| **Resume-light** (hemat, untuk eksperimen) | Upload `Result/Submission2/ACTION2026_DataMining_LemparKakas_output_light.zip` ke Google Drive (share "Anyone with the link"), isi ID-nya di `RESUME_ZIP_ID` (sel 2). Model yang sudah ada dilewati, hanya **XLM-R + IndoBERT-large** yang dilatih | ± 2 jam 40 menit |
| **Full** (dari nol, untuk notebook final pengumpulan) | Biarkan `RESUME_ZIP_ID = ""` | ± 4 jam 50 menit |

Lalu **Runtime > Restart and run all**, dan download **sebelum runtime mati**:
- `/content/ACTION2026_DataMining_LemparKakas_output_light.zip` (tanpa `.pth`): semua `submission_*.csv`, CV, OOF.
- `/content/ACTION2026_DataMining_LemparKakas_output_full.zip` (dengan `.pth`, bisa > 8 GB): wajib disimpan untuk zip pengumpulan akhir **dari run final**.

Catat tabel kandidat (sel 8.1) dan LB ke `Analysis/Analysis_ACTION2026.md` §6.

> `regional_slang = True` mengubah teks input, jadi **wajib mode Full** (notebook otomatis menolak resume bila cleaning berbeda, lewat `cleaning_signature.txt`).

## Kandidat ensemble (otomatis di sel 8.1)
| Kandidat | Isi | Bobot |
|---|---|---|
| S3 | TF-IDF + IndoBERTweet (3 seed) + IndoBERT-base-p1 | Dicari (setara Submission2) |
| S4 | TF-IDF + semua backbone (+ XLM-R + IndoBERT-large) | Dicari |
| S5 | TF-IDF + semua run Transformer | **Rata**: TF-IDF 0.2, sisanya dibagi rata per run |

Bobot "dicari" memakai grid 0.1, shortlist 30 kombinasi CV terbaik, lalu dipilih yang **robust score**-nya tertinggi (rata-rata CV dan nested-threshold CV). `submission_file.csv` = kandidat dengan robust score tertinggi.

## Riwayat hasil training (Mean Column-wise Macro F1, OOF non-X)
| Run | Notebook | TF-IDF | IndoBERTweet | Blend | Final | LB | Catatan |
|---|---|---|---|---|---|---|---|
| E12 (12 Okt, Colab L4, 31,8 menit) | Versi awal (**abu-abu**: kosakata Caesar train+test + LR stacker post-context 9-label) | 0.8409 | 0.9214 | 0.9219 | **0.8958** ❌ | – | Stacker post-context **menurunkan** skor; submission run ini sebaiknya tidak dipakai. Detail: Analysis E12–E14, `Abu-Abu/Rencana_Abu_Abu.md` |
| E17 / Submission1 (12 Okt, Colab L4, ± 35 menit) | Notebook v2 (**tanpa abu-abu**) | 0.8409 | 0.9179 | 0.9193 (TF-IDF 0.15) | **0.9193** (std fold 0.029) | **0.91875** (rank 6) | Artefak: `Result/Submission1/`. Selisih CV–LB hanya −0,0006 |
| E19 / Submission2 (13 Okt, Colab L4, ± 2 jam 15 menit) | Notebook v3 (P1 + P2 + P4) | 0.8409 | 0.9207 (rata-rata 3 seed) · IndoBERT-p1 0.9193 | S1 0.9198 · S2 0.9205 | **S3 0.92437** (std fold 0.015) | **0.92482** (rank 10) | Artefak: `Result/Submission2/`. Selisih CV–LB +0,0005 |
| E24 / Submission3 | Notebook v4 (T1 + T2 + T3) | … | … | … | … | … | Isi setelah run Colab |

## Parameter yang sering diubah
| Parameter | Default | Keterangan |
|---|---|---|
| `RESUME_ZIP_ID` (sel 2, Colab) | `""` | ID Google Drive file `output_light.zip` dari run sebelumnya, untuk melewati model yang sudah dilatih |
| `recipe_p3` (sel 3) | `False` | `True` = 2 epoch, LR 2e-5, layer-wise LR decay 0,9 untuk semua run |
| `regional_slang` (sel 3) | `False` | `True` = tambah kamus bahasa Jawa/Sunda (64 kata yang muncul ≥ 3× di train). Wajib mode Full |
| `CFG.transformer_runs` | 6 run (lihat sel 3) | Daftar `{"model", "seed"}`, opsional `"epochs"` / `"lr"` per run (mis. `{"model" : "indolem/indobertweet-base-uncased" , "seed" : 42 , "epochs" : 2}`). Model sama dengan seed berbeda otomatis dirata-rata |
| `CFG.resume` | `True` | Fold yang file `.npy`-nya sudah ada di `output_dir` dilewati. Runtime baru = `output_dir` kosong = full run |

## Berkas pengumpulan akhir
- `submission_file.csv`
- `ACTION2026_DataMining_<JudulLaporan>_LemparKakas.PDF` (≤ 15 hal, ≤ 8 MB, + Surat Orisinalitas bermeterai + Turnitin)
- `ACTION2026_DataMining_LemparKakas.zip`, berisi notebook **yang sudah Restart & Run-All** (rename menjadi `ACTION2026_DataMining_LemparKakas.ipynb`) + isi `output_dir` dari run final
