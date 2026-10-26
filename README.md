# ACTION 2026: Data Mining Competition (Workspace Tim Lempar Kakas, ITB)

**Tim:** Muhammad Raihan Nazhim Oktana (13523021) · Hanif Kalyana Aditya (13523041) · Ferdin Arsenarendra Purtadi (13523117)

**Deadline penyisihan: Kamis, 29 Oktober 2026, 23.59 WIB.** Status terkini dan pembagian tugas ada di bagian [Status & To-Do](#status--to-do-per-26-okt-malam).

| Path | Isi |
|---|---|
| `Spesifikasi/Spesifikasi_Lomba_ACTION2026.md` | Ringkasan aturan, metric, format submisi, berkas akhir, kriteria nilai |
| `Spesifikasi/QnA_Panitia.md` | **Jawaban resmi panitia** (data eksternal, batas zip 100 MB, post-context boleh, pseudo-label dilarang, dll.). Baca ini sebelum mencoba ide baru |
| `EDA/EDA_ACTION2026.md` + `EDA/figures/` | Temuan EDA, rancangan cleaning, gambar untuk Technical Report |
| `Analysis/Analysis_ACTION2026.md` | Alasan pemilihan model, hasil, analisis kesalahan, **changelog eksperimen E0–E37** |
| `Experiments/README.md` + `Experiments/cells/` | Eksperimen 26 Okt (post-context, ablasi, kandidat bobot tetap, refit, ASL): sel kode siap tempel + hasil + keputusan |
| `ACTION2026_DataMining_LemparKakas_Colab.ipynb` | **Notebook utama v6 (FINAL, Google Colab)**: TF-IDF + IndoBERT-large-p1 (3 seed) + XLM-R-large (3 seed), bobot rata (S5), 2 epoch (epoch terakhir), kamus bahasa daerah, backup otomatis ke Google Drive |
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
| 7 | L1 – resume 10 run (eksperimen) | **0.93074** | `Result/Submission7/` |
| 8 | submission_file.csv – notebook v6 final | (menunggu) | `Result/Submission8/` (setelah run final) |

## Struktur notebook
`0. Mount Google Drive` → `1. Import Library` → `2. Load Datasets` → `3. Configurations` → `4. EDA` → `5. Data Cleaning` → `6. K-Fold` → `7. Training Loop` (TF-IDF + Transformer multi-seed) → `8. Evaluation & Confusion Matrix` (kandidat S4/S5/S6 + threshold) → `9. Inference` → `10. Submission` (+ save artifacts & zip, `10.3` backup ke Drive, `10.4` salin `.pth` ke Drive)

**Tanpa wilayah abu-abu:** data test hanya dipakai untuk inferensi. Tidak ada post-context, tidak ada pseudo-label, kosakata Caesar decoder hanya dari train.

## Cara run (Colab)
1. Runtime **A100 + High-RAM** (bukan T4: XLM-R-large tidak muat).
2. Jalankan sel `0. Mount Google Drive` sendiri dulu dan izinkan aksesnya (supaya Run all tidak tertahan popup).
3. Pastikan `RESUME_ZIP_ID = ""` (sel 2), lalu **Run all**.
4. Cek output sel 3: harus tertulis `Final Candidate : S5` dan **6 baris `Run :`**.
5. Hasil otomatis tersalin ke Drive `MyDrive/ACTION2026_final_backup/` (zip light, semua CSV/JSON) dan bobot ke `.../pth/` (30 file). Setelah selesai, **download notebook (.ipynb) dan bekukan** (jangan diedit/dijalankan ulang).

| Konfigurasi | Waktu (A100) | Waktu (L4) |
|---|---|---|
| v6 final (6 run large) | ± 2 jam 35 menit | ± 5 jam 20 menit |

**Resume:** isi `RESUME_ZIP_ID` dengan ID Google Drive `output_light.zip` dari run dengan **cleaning yang sama** (signature `6d55df163b53905ea690f08d81608bc5`). Run yang file `.npy`-nya sudah ada akan dilewati. Zip Submission2/3 akan ditolak oleh pengaman `cleaning_signature.txt` (itu disengaja).

## Kandidat ensemble (otomatis di sel 8.1)
| Kandidat | Isi | Bobot |
|---|---|---|
| S4 | TF-IDF + semua backbone | Pencarian bobot (aturan v4). Pembanding saja, nested-nya optimis |
| **S5** (final) | TF-IDF + semua run Transformer | **TF-IDF 0.2, sisanya rata per run. Tanpa pencarian bobot** → nested CV = estimasi jujur. Dengan 6 run large, S5 = kandidat "L1" |
| S6 | TF-IDF + semua backbone | Paling rata di antara kombinasi yang CV-nya ≤ 0,003 dari terbaik. Bobotnya berubah antar-run |

Alasan pindah dari S6 ke S5/L1: lihat `Experiments/README.md` (E31–E34).

## Riwayat hasil (Mean Column-wise Macro F1, OOF non-X)
| Run | Notebook | Final | Nested | LB | Catatan |
|---|---|---|---|---|---|
| E17 / Submission1 (12 Okt) | v2 | 0.9193 | – | 0.91875 | TF-IDF + IndoBERTweet |
| E19 / Submission2 (13 Okt) | v3 | 0.92437 | 0.9084 | 0.92482 | + multi-seed IndoBERTweet, IndoBERT-p1 |
| E24 / Submission3 (14 Okt) | v4 | S4 0.93129 | 0.92642 | 0.92732 (S5: 0.92502) | + XLM-R-base, IndoBERT-large. CV optimis (epoch dipilih dari validasi) |
| E27 (± 15 Okt) | v5 | S6 0.93188 | 0.92179 | – | Run pertama v5; output tidak tersimpan, tidak pernah disubmit |
| E29 / Submission5 (26 Okt) | v5 | S6 0.93137 | 0.92060 | 0.92835 (S4: 0.92854) | Run ulang v5, 8 run, A100 ± 2 jam 40 menit |
| E32–E34 / Submission7 (26 Okt) | resume 10 run | L1 0.93476 | 0.92843 | **0.93074** | + XLM-R-large seed 7 & 2026; kandidat bobot tetap |
| E36 / Submission8 | **v6 (final)** | … | … | … | Isi setelah run final |

## Status & To-Do (per 26 Okt malam)
**Selesai:** konfigurasi final ditetapkan (L1, notebook v6); post-context diuji & ditolak; ablasi backbone & cleaning; jawaban QnA panitia dikumpulkan.

**Sedang berjalan / menunggu:**
- [ ] Run final v6 (Colab A100, mulai 26 Okt malam) → download notebook ter-run ke `Result/Submission8/`
- [ ] Eksperimen refit 100% train (`cell_9_9`) dan Asymmetric Loss (`cell_9_10`) di notebook resume 10 run → keputusan Selasa pagi (aturan di `Experiments/README.md`)

**Jadwal submit Kaggle (3/hari, reset 07.00 WIB):**
- Selasa: `submission_file.csv` run final v6, `submission_FULL50.csv`, lalu `submission_ASL_replace.csv` (bila ASL lolos aturan CV) atau `submission_FULL100.csv`
- Rabu: hasil run final ulang (bila refit/ASL dipakai) + maksimal 1 eksperimen yang CV-nya jelas naik
- Kamis: simpan 1–2 slot untuk verifikasi `submission_file.csv` yang benar-benar dikumpulkan
- Checkbox **Select** di Kaggle: sementara `submission_L1.csv`; pindahkan ke submisi run final

**Laporan & berkas (Selasa–Rabu):**
- [ ] Technical Report (≤ 15 halaman **termasuk** sampul, pustaka, lampiran; template resmi; Bahasa Indonesia baku). Bab Analisis Hasil memakai tabel di `Experiments/README.md` dan `Analysis/Analysis_ACTION2026.md`
- [ ] Surat orisinalitas bermeterai + Turnitin
- [ ] Zip `ACTION2026_DataMining_LemparKakas.zip` (≤ 100 MB): notebook final yang di-rename `ACTION2026_DataMining_LemparKakas.ipynb` + isi zip light run final (± 75 MB) + README run ulang (`.md`) berisi tautan folder Drive bobot `.pth`
- [ ] Upload paling lambat **Kamis siang**

## Lokasi backup (Google Drive, minta akses ke Hanif)
| Folder | Isi | Link |
|---|---|---|
| `ACTION2026_v5_backup/` (+ `pth/`, 40 file) | Run ulang v5 8 run (Submission5): zip light, CSV, bobot | [Link v5](https://drive.google.com/drive/folders/1jssbK4jc4C7H-748ohgvsc1yoynFPMSy?usp=sharing) |
| `ACTION2026_Eksperimen_Run1_10run/` | Resume 10 run (Submission7): zip light 10 run, hasil sel 9.5 & 9.7, `submission_L1.csv` | [Link 10 run](https://drive.google.com/drive/folders/1kJn2Ystr4-rrfhzoCHd_Hddfwa59BTl8?usp=sharing) |
| `ACTION2026_Eksperimen_Run2_8run/` | Resume 8 run (Run 2): hasil sel 9.5 & 9.6 (ablasi) | [Link 8 run](https://drive.google.com/drive/folders/1EWoFfCQncTba9F3bDyLocsxNAAysWkkw?usp=sharing) |
| `ACTION2026_v6_backup/` (+ `pth/`, 30 file) | Run final v6 (Submission8) | [Link v6](https://drive.google.com/drive/folders/1DFZS0hSmfSlkyagRt8QbuseqxEqDjgD0?usp=sharing) |


## Berkas pengumpulan akhir
- `submission_file.csv` (dari run final v6, bukan dari run lain)
- `ACTION2026_DataMining_<JudulLaporan>_LemparKakas.PDF` (≤ 15 hal, ≤ 8 MB) + Surat Orisinalitas bermeterai + Turnitin
- `ACTION2026_DataMining_LemparKakas.zip` (≤ 100 MB)
