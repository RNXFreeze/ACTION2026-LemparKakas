# ACTION 2026: Data Mining Competition (Workspace Tim Lempar Kakas, ITB)

**Tim:** Muhammad Raihan Nazhim Oktana (13523021) · Hanif Kalyana Aditya (13523041) · Ferdin Arsenarendra Purtadi (13523117)

**Deadline penyisihan: Kamis, 29 Oktober 2026, 23.59 WIB.** Status terkini dan pembagian tugas ada di bagian [Status & To-Do](#status--to-do-per-27-okt-malam).

| Path | Isi |
|---|---|
| `Spesifikasi/Spesifikasi_Lomba_ACTION2026.md` | Ringkasan aturan, metric, format submisi, berkas akhir, kriteria nilai |
| `Spesifikasi/QnA_Panitia.md` | **Jawaban resmi panitia** (data eksternal, batas zip 100 MB, post-context boleh, pseudo-label dilarang, dll.). Baca ini sebelum mencoba ide baru |
| `EDA/EDA_ACTION2026.md` + `EDA/figures/` | Temuan EDA, rancangan cleaning, gambar untuk Technical Report |
| `Analysis/Analysis_ACTION2026.md` | Alasan pemilihan model, hasil, analisis kesalahan, **changelog eksperimen E0–E40** |
| `Experiments/README.md` + `Experiments/cells/` | Eksperimen 26–27 Okt (post-context, ablasi, kandidat bobot tetap, refit, ASL): sel kode + hasil + keputusan |
| `ACTION2026_DataMining_LemparKakas_Colab.ipynb` | **Notebook utama v7 (FINAL, Google Colab)**: TF-IDF + IndoBERT-large-p1 (3 seed) + XLM-R-large (3 seed), bobot rata (S5), 2 epoch (epoch terakhir), kamus bahasa daerah, **+ full-data refit (section 9.2)**, backup otomatis ke Google Drive |
| `ACTION2026_DataMining_LemparKakas_Local.ipynb` | Versi lokal lama (v5). Model large **tidak muat** di GPU 6 GB |
| `Result/SubmissionN/` | Notebook ter-run + CV + file submisi tiap submisi (lihat tabel penomoran di bawah) |
| `Abu-Abu/` | Ide wilayah abu-abu. `cell_9_8_pseudo_label.py` = **DILARANG panitia, tidak pernah dijalankan** |
| `Data/` | `train.csv`, `test.csv`, `sample_submission.csv`. **Tidak di-commit** |

## Penomoran folder `Result/` vs entri Kaggle
Nomor folder = nomor entri Kaggle **pertama** yang memakai output run tersebut.

| Entri Kaggle | File yang disubmit | LB public | Folder |
|---|---|---|---|
| 1 | submission_file.csv | 0.91875 | `Result/Submission1/` |
| 2 | submission_file.csv | 0.92482 | `Result/Submission2/` |
| 3, 4 | S4 (submission_file), S5 – notebook v4 | 0.92732, 0.92502 | `Result/Submission3/` |
| 5, 6 | S6, S4 – notebook v5 (run ulang 26 Okt, 8 run) | 0.92835, 0.92854 | `Result/Submission5/` |
| 7 | L1 – resume 10 run (eksperimen) | 0.93074 | `Result/Submission7/` |
| 8 | submission_file.csv – notebook v6 (L1, 5-fold) | 0.93052 | `Result/Submission8/` |
| 9, 10 | FULL100, L1_fold – notebook eksperimen refit/ASL (10 run dilatih ulang penuh) | **0.93245**, 0.93019 | `Result/Submission9/` |
| 11, 12 | submission_file.csv (refit) & submission_S5.csv (5-fold) – **notebook v7 final** | **0.93202**, 0.93029 | `Result/Submission11/` |

## Struktur notebook
`0. Mount Google Drive` → `1. Import Library` → `2. Load Datasets` → `3. Configurations` → `4. EDA` → `5. Data Cleaning` → `6. K-Fold` → `7. Training Loop` (TF-IDF + Transformer multi-seed) → `8. Evaluation & Confusion Matrix` (kandidat S4/S5/S6 + threshold) → `9.1 Inference (5-Fold)` → **`9.2 Full-Data Refit`** (6 run large + TF-IDF dilatih ulang pada 100% train; menjadi `submission_file.csv`) → `10. Submission` (+ save artifacts & zip, `10.3` backup ke Drive, `10.4` salin `.pth` ke Drive)

**Tanpa wilayah abu-abu:** data test hanya dipakai untuk inferensi. Tidak ada post-context, tidak ada pseudo-label, kosakata Caesar decoder hanya dari train. Refit hanya memakai train.csv.

## Cara run (Colab)
1. Runtime **A100 + High-RAM** (bukan T4: XLM-R-large tidak muat).
2. Jalankan sel `0. Mount Google Drive` sendiri dulu dan izinkan aksesnya (supaya Run all tidak tertahan popup).
3. Pastikan `RESUME_ZIP_ID = ""` (sel 2), lalu **Run all**.
4. Cek output sel 3: harus tertulis `Final Candidate : S5` dan **6 baris `Run :`**.
5. Hasil otomatis tersalin ke Drive `MyDrive/ACTION2026_v7_backup/` (zip light, semua CSV/JSON) dan bobot ke `.../pth/` (36 file: 30 model fold + 6 model refit). Setelah selesai, **download notebook (.ipynb) dan bekukan** (jangan diedit/dijalankan ulang).

| Konfigurasi | Waktu (A100) |
|---|---|
| v7 final (6 run large × 5 fold + refit 6 run) | ± 3 jam 20 menit |

**Resume:** isi `RESUME_ZIP_ID` dengan ID Google Drive `output_light.zip` dari run dengan **cleaning yang sama** (signature `6d55df163b53905ea690f08d81608bc5`), dan file itu harus di-share "Anyone with the link" (kalau tidak, `gdown` gagal diam-diam dan semua model dilatih ulang). Run yang file `.npy`-nya sudah ada akan dilewati, termasuk model refit (`FULL_*.npy`).

## Kandidat ensemble (sel 8.1) dan submisi final
| Kandidat | Isi | Bobot |
|---|---|---|
| S4 | TF-IDF + semua backbone | Pencarian bobot (aturan v4). Pembanding saja, nested-nya optimis |
| **S5** | TF-IDF + semua run Transformer | **TF-IDF 0.2, sisanya rata per run. Tanpa pencarian bobot** → nested CV = estimasi jujur. Dengan 6 run large, S5 = kandidat "L1". Threshold final diambil dari OOF S5 |
| S6 | TF-IDF + semua backbone | Paling rata di antara kombinasi yang CV-nya ≤ 0,003 dari terbaik. Bobotnya berubah antar-run |

**`submission_file.csv` = FULL100**: rumus bobot S5 diterapkan pada model refit 100% train, dengan threshold dari OOF S5. `submission_S5.csv` = versi 5-fold (pembanding & cadangan). Alasan: `Experiments/README.md` (E34, E37).

## Riwayat hasil (Mean Column-wise Macro F1, OOF non-X)
| Run | Notebook | Final | Nested | LB | Catatan |
|---|---|---|---|---|---|
| E17 / Submission1 (12 Okt) | v2 | 0.9193 | – | 0.91875 | TF-IDF + IndoBERTweet |
| E19 / Submission2 (13 Okt) | v3 | 0.92437 | 0.9084 | 0.92482 | + multi-seed IndoBERTweet, IndoBERT-p1 |
| E24 / Submission3 (14 Okt) | v4 | S4 0.93129 | 0.92642 | 0.92732 (S5: 0.92502) | + XLM-R-base, IndoBERT-large. CV optimis (epoch dipilih dari validasi) |
| E27 (± 15 Okt) | v5 | S6 0.93188 | 0.92179 | – | Run pertama v5; output tidak tersimpan, tidak pernah disubmit |
| E29 / Submission5 (26 Okt) | v5 | S6 0.93137 | 0.92060 | 0.92835 (S4: 0.92854) | Run ulang v5, 8 run |
| E32–E34 / Submission7 (26 Okt) | resume 10 run | L1 0.93476 | 0.92843 | 0.93074 | + XLM-R-large seed 7 & 2026; kandidat bobot tetap |
| E36 / Submission8 (27 Okt) | v6 | S5 (= L1) 0.93477 | 0.92774 | 0.93052 | Run final pertama, 5-fold saja |
| E37 / Submission9 (27 Okt) | eksperimen refit/ASL | L1 0.93549 | 0.93034 | FULL100 **0.93245**, L1_fold 0.93019 | Refit +0,0023 vs pasangan 5-fold-nya; ASL ditolak |
| **E39 / Submission11 (27 Okt)** | **v7 (final)** | S5 0.93418 | 0.92572 | **0.93202** (5-fold: 0.93029) | 5-fold + refit; refit mengubah 0,34% sel |

## Status & To-Do (per 27 Okt malam)
**Selesai:** konfigurasi final ditetapkan (L1 + full-data refit, notebook v7) dan **run final v7 selesai** (backup di Drive `ACTION2026_v7_backup/`). Post-context, ASL, IndoBERT-large-p2 (E40), dan pseudo-label diuji/ditanyakan dan tidak dipakai. **Eksperimen ditutup.** Ablasi backbone & cleaning selesai.

**Rabu 28 Okt 07.00 (jadwal submit):**
- [ ] Submit `submission_file.csv` v7 (refit) dan `submission_S5.csv` v7 (5-fold). Simpan 1 slot
- [ ] Checkbox **Select** di Kaggle: **kedua submisi v7** (refit + 5-fold), keduanya dihasilkan notebook yang dikumpulkan
- [ ] Download notebook v7 ter-run → `Result/Submission11/`; notebook root = v7 dengan output dibersihkan (*Edit > Clear all outputs*)
- Kamis: simpan 1–2 slot untuk verifikasi bila perlu. **Tidak ada eksperimen baru.**

**Laporan & berkas (Rabu–Kamis):**
- [ ] Technical Report (≤ 15 halaman **termasuk** sampul, pustaka, lampiran; template resmi; Bahasa Indonesia baku). Bab Analisis Hasil memakai tabel di `Experiments/README.md` dan `Analysis/Analysis_ACTION2026.md`
- [ ] Surat orisinalitas bermeterai + Turnitin
- [ ] Zip `ACTION2026_DataMining_LemparKakas.zip` (≤ 100 MB): notebook v7 ter-run yang di-rename `ACTION2026_DataMining_LemparKakas.ipynb` + isi zip light v7 + README run ulang (`.md`) berisi tautan folder Drive bobot `.pth`. **Cek ukuran akhir < 100 MB**
- [ ] `submission_file.csv` yang dikumpulkan = milik run v7
- [ ] Upload paling lambat **Kamis siang**

## Lokasi backup (Google Drive, minta akses ke Hanif)
| Folder | Isi |
|---|---|
| `ACTION2026_v5_backup/` (+ `pth/`, 40 file) | Run ulang v5 8 run (Submission5) |
| `ACTION2026_Eksperimen_Run1_10run/` | Resume 10 run (Submission7): zip light 10 run, hasil sel 9.5 & 9.7, `submission_L1.csv` |
| `ACTION2026_Eksperimen_Run2_8run/` | Resume 8 run: hasil sel 9.5 & 9.6 (ablasi) |
| `ACTION2026_Eksperimen_Run3_Refit_ASL/` (sesuaikan nama) | Notebook refit/ASL (Submission9): hasil sel 9.9 & 9.10, `submission_FULL100.csv`, `submission_L1_fold.csv` |
| `ACTION2026_Eksperimen_Run4_p2/` | Eksperimen IndoBERT-large-p2 (E40): `p2_experiment.csv` |
| `ACTION2026_final_backup/` + `ACTION2026_v6_backup/pth/` | Run v6 (Submission8). Catatan: sel 10.3 v6 masih menulis ke nama folder lama |
| **`ACTION2026_v7_backup/`** (+ `pth/`, 36 file) | **Run final v7 (Submission11)** |

## Berkas pengumpulan akhir
- `submission_file.csv` (dari run v7, bukan dari run lain)
- `ACTION2026_DataMining_<JudulLaporan>_LemparKakas.PDF` (≤ 15 hal, ≤ 8 MB) + Surat Orisinalitas bermeterai + Turnitin
- `ACTION2026_DataMining_LemparKakas.zip` (≤ 100 MB)
