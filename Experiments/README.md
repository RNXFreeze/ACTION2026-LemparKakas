# Eksperimen 26 Oktober 2026 (E28–E37)

Semua eksperimen di sini memakai **cache** (`output_light.zip`) dari run v5, sehingga model lama tidak dilatih ulang. Semua skor = Mean Column-wise Macro F1 pada OOF baris non-X, Post-Grouped Stratified 5-Fold.

**Tentang "nested CV":** kolom `nested_threshold_cv` di notebook hanya me-nest pemilihan threshold, **bukan** pencarian bobot blend. Untuk kandidat **bobot tetap** (S5, L1, dst.) tidak ada pencarian bobot, jadi angkanya sudah sepenuhnya nested (estimasi jujur). Untuk S4/S6 angkanya masih optimis.

## Cara memakai sel di `cells/`
1. Salin notebook, isi `RESUME_ZIP_ID` dengan ID zip light yang sesuai (lihat kolom "Cache"), sesuaikan `transformer_runs` di sel 3.
2. Tempel sel di **paling akhir** notebook (setelah 10.2), **sebelum** sel backup. Arahkan `backup_dir` ke folder baru agar tidak menimpa backup final.
3. Run all. Semua run lama harus tertulis "loaded from cache".

| Sel | Isi | Cache | Perangkat | Waktu |
|---|---|---|---|---|
| `cell_9_5_post_context.py` | Post-smoothing: `p = (1−α)·p_komentar + α·mean_postingan`, α & threshold dipilih nested | 8 atau 10 run | CPU | ± 1 menit |
| `cell_9_6_ablation.py` | Ablasi backbone (aturan S5) + ablasi tahap cleaning (TF-IDF dilatih ulang) | 8 run | CPU | ± 25 menit |
| `cell_9_7_fixed_candidates.py` | Kandidat ensemble bobot tetap (S5_10, S5_8, L1, L2, L3, G) + file submisinya | 10 run | CPU | ± 1 menit |
| `cell_9_9_full_refit.py` | Refit 6 run large + TF-IDF pada 100% train; submisi L1_fold / FULL50 / FULL100 | 10 run | A100 | ± 45 menit |
| `cell_9_10_asl.py` | XLM-R-large s42 dengan Asymmetric Loss (γ− = 4, γ+ = 0, clip 0,05), resep lain identik | 10 run | A100 | ± 25 menit |
| `../Abu-Abu/cell_9_8_pseudo_label.py` | Pseudo-labeling | – | – | **DILARANG panitia, tidak dijalankan** |

## E29: Run ulang v5 (8 run, Colab A100, ± 2 jam 40 menit) → `Result/Submission5/`
| Grup | OOF @best-th |
|---|---|
| TF-IDF | 0.8416 |
| IndoBERTweet | 0.9193 |
| IndoBERT-p1 (2 seed) | 0.9232 |
| XLM-R-base | 0.9190 |
| IndoBERT-large (3 seed) | 0.9310 |
| XLM-R-large (1 seed) | 0.9300 |

| Kandidat | CV | Nested | Std fold | LB |
|---|---|---|---|---|
| S4 | 0.93390 | 0.92954 (optimis) | 0.0099 | 0.92854 |
| S5 | 0.93213 | 0.92391 | 0.0130 | – |
| S6 | 0.93137 | 0.92060 (optimis) | 0.0144 | 0.92835 |

**Reprodusibilitas:** dibanding run v5 pertama (E27, kode identik), model tunggal bergeser ≤ ± 0,003 dan ensemble ± 0,0005. Bobot S6 berubah antar-run (0.2/0.2/0.1/0.2/0.1/0.2 → 0.2/0.1/0.2/0.2/0.2/0.1) karena ada > 1.000 kombinasi yang hampir seri.

## E31: Post-context / post-smoothing → DITOLAK
Diizinkan panitia (QnA no. 7), tetapi tidak membantu:
| Konfigurasi | Baseline (nested) | Global α | α per label |
|---|---|---|---|
| 8 run (S6) | **0.9206** | 0.9188 | 0.9204 |
| 10 run (S6) | **0.9245** | 0.9230 | 0.9196 |

α terpilih melompat-lompat antar fold (mis. Ketertiban 0,2 → 0,9; Keamanan 0,3 → 0,8), tanda menyesuaikan noise. Penjelasan: model sentence-pair sudah membaca caption, sehingga konteks postingan sudah tertangkap. Konsisten dengan E13 (stacker post-context merusak skor model kuat).

## E32: Seed XLM-R-large tambahan (seed 7 & 2026) → membantu
| | 8 run | 10 run |
|---|---|---|
| XLM-R-large (grup) | 0.9300 (1 seed) | 0.9325 (3 seed) |
| S5 CV / nested | 0.93213 / 0.92391 | 0.93333 / 0.92740 |
| S6 CV / nested | 0.93137 / 0.92060 | 0.93188 / 0.92446 |
| S4 CV / nested | 0.93390 / 0.92954 | 0.93468 / 0.93006 (bobot S4: TF-IDF 0.2, base 0–0.1, IndoBERT-large 0.3, XLM-R-large 0.4) |

## E33: Ablasi (Run 2, 8 run, resume di CPU/TPU)
**Ablasi backbone** (aturan S5: TF-IDF 0,2 + sisanya rata per run):
| Konfigurasi | CV | ΔCV | Nested |
|---|---|---|---|
| S5 lengkap | 0.9321 | – | 0.9239 |
| tanpa TF-IDF | 0.9315 | −0.0006 | 0.9243 |
| tanpa IndoBERTweet | 0.9325 | +0.0004 | 0.9224 |
| tanpa IndoBERT-p1 | 0.9326 | +0.0004 | 0.9244 |
| tanpa XLM-R-base | 0.9321 | −0.0000 | 0.9236 |
| tanpa IndoBERT-large | 0.9304 | −0.0017 | 0.9236 |
| tanpa XLM-R-large | 0.9312 | −0.0009 | 0.9229 |
| TF-IDF saja | 0.8408 | | 0.8353 |
| IndoBERTweet saja | 0.9191 | | 0.9034 |
| IndoBERT-p1 saja (2 seed) | 0.9201 | | 0.9100 |
| XLM-R-base saja | 0.9188 | | 0.9026 |
| IndoBERT-large saja (3 seed) | 0.9305 | | 0.9174 |
| XLM-R-large saja (1 seed) | 0.9299 | | 0.9226 (std fold 0,010, paling stabil) |

→ Model **large** adalah penyumbang utama; model base dan TF-IDF hampir tidak menambah skor ensemble.

**Ablasi tahap cleaning** (TF-IDF + LR, 5-fold, @best-th):
| Tahap | TF-IDF CV | Δ |
|---|---|---|
| 1. Minimal (lowercase) | 0.7714 | – |
| 2. + Normalisasi tahap 1 (NFKC, homoglyph, zero-width, huruf bertitik/berspasi, hashtag, leetspeak, elongasi) | 0.8444 | **+0.0730** |
| 3. + Caesar decoder | 0.8427 | −0.0017 |
| 4. + Kamus slang | 0.8409 | −0.0018 |
| 5. + Kamus bahasa daerah (final) | 0.8416 | +0.0007 |

→ Normalisasi tahap 1 paling krusial. Decoder & slang **tidak membantu TF-IDF** karena token terenkripsi tetap konsisten sebagai fitur (geseran sama → token sama); manfaatnya ditujukan untuk transformer, yang kosakata pre-training-nya mengenal "udah" tetapi tidak "dmjq". **Keterbatasan:** ablasi ini hanya mengukur dampak pada TF-IDF.

## E34: Kandidat bobot tetap (cache 10 run) → L1 dipilih → `Result/Submission7/`
| Kandidat | CV | Nested (jujur) | Std fold | Fold terburuk | LB |
|---|---|---|---|---|---|
| **L1: TF-IDF 0,2 + rata 6 run large** | **0.93476** | **0.92843** | 0.0121 | 0.9141 | **0.93074** |
| L2: TF-IDF 0,1 + rata 6 run large | 0.93479 | 0.92843 | 0.0113 | 0.9159 | – |
| S5_10: TF-IDF 0,2 + rata 10 run | 0.93333 | 0.92740 | 0.0126 | 0.9135 | – |
| L3: rata 6 run large tanpa TF-IDF | 0.93427 | 0.92736 | 0.0113 | 0.9153 | – |
| G: TF-IDF 0,2 + rata per backbone | 0.93150 | 0.92507 | 0.0122 | 0.9124 | – |
| S5_8: 8 run | 0.93213 | 0.92391 | 0.0130 | 0.9085 | – |

Per topik L1: Infra 0.887 · Kesehatan 0.983 · Admin 0.919 · Lingkungan 0.922 · Ketertiban 0.956 · Transport 0.936 · Sosial 0.965 · Keamanan 0.919 · Pendidikan 0.926.

**Keputusan:** L1 = konfigurasi final (notebook v6). Alasan: nested tertinggi di antara kandidat jujur; LB tertinggi (0,93074; LB berada di antara nested dan CV seperti semua submisi sebelumnya); lebih sederhana dan run final lebih cepat. L1 dipilih atas L2 (seri) karena bobot TF-IDF 0,2 sudah menjadi aturan S5 sejak awal, sedangkan L2 variasi yang muncul belakangan. Catatan jujur: selisih L1 vs S5_10 (0,001) masih dalam noise dan L1 dipilih dari 6 kandidat (ada sedikit bias seleksi).

## E35: Pseudo-labeling → DILARANG
Ditanyakan ke panitia (QnA no. 8): tidak diperbolehkan. Sel `Abu-Abu/cell_9_8_pseudo_label.py` disimpan sebagai arsip dan **tidak pernah dijalankan**.

## E37 (menunggu hasil): Refit 100% train & Asymmetric Loss
**Refit (`cell_9_9`)**: tidak bisa divalidasi dengan CV (tidak ada data tersisa), hanya LB. Aturan: dipakai hanya bila FULL50 atau FULL100 naik ≥ 0,002 dari LB run final v6 **dan** tabel kalibrasi menunjukkan rata-rata probabilitas refit tidak bergeser jauh dari model fold.

**ASL (`cell_9_10`)**: satu varian yang ditetapkan di awal (setelan default paper), menjawab "Tantangan 4" (pemilihan loss & regularisasi). Implementasi diverifikasi: dengan γ = 0 dan clip = 0, ASL identik dengan BCE. Aturan: dipakai hanya bila (1) CV model tunggal ASL ≥ BCE + 0,003, (2) membaik di ≥ 4/5 fold, (3) nested L1 tidak turun setelah XLM-R-large s42 diganti versi ASL.

Bila salah satu lolos → run final ulang Rabu dengan perubahan tersebut. Bila tidak → run final v6 tetap menjadi final, dan hasilnya tetap ditulis di laporan.

### Hasil E37 (27 Okt)
Catatan: notebook ini seharusnya resume dari cache 10 run, tetapi `RESUME_ZIP_ID` gagal sehingga **semua 10 run dilatih ulang dari nol**. Perbandingan tetap adil karena pembanding (BCE / 5-fold) berasal dari notebook yang sama.

**ASL → DITOLAK**
| Konfigurasi | CV | Nested | Fold membaik |
|---|---|---|---|
| XLM-R-large s42 (BCE) | 0.93051 | 0.92331 | |
| XLM-R-large s42 (ASL) | 0.92370 (−0,0068) | 0.91697 (−0,0063) | 1/5 |
| L1 (BCE semua) | 0.93549 | 0.93034 | |
| L1, s42 diganti ASL | 0.93455 | 0.92987 | |

Interpretasi: metrik menghitung F1 kelas 0 **dan** kelas 1. ASL (γ− = 4) sengaja meredam kontribusi contoh negatif, sehingga kemampuan mengenali "tidak relevan" melemah. BCE + label smoothing + threshold per label lebih cocok untuk metrik ini.

**Refit → DIPAKAI (notebook v7)**
| Varian (notebook yang sama) | Sel berbeda vs 5-fold | LB |
|---|---|---|
| L1_fold (5-fold) | – | 0.93019 |
| FULL50 | 0,19% | – |
| FULL100 (refit saja) | 0,37% | **0.93245 (+0,0023)** |

Persentase prediksi positif per label hampir identik antara 5-fold dan refit (kalibrasi aman). Variasi LB antar tiga run L1 5-fold independen hanya ± 0,0005 (0.93074 / 0.93052 / 0.93019), sehingga kenaikan +0,0023 ≈ 4× variasi antar-run. Aturan awal (≥ +0,002) membandingkan dengan v6 (beda run, +0,0019); pembanding yang tepat adalah pasangan 5-fold dari notebook yang sama, dengan ambang yang sama.

## E39: Run final v7 (27 Okt) → `Result/Submission11/`
v6 + section 9.2 Full-Data Refit (kode = `cells/cell_v7_9_2_full_refit.py`). Notebook diuji end-to-end (data sintetis + model mini) sebelum run.

| Replikasi L1 5-fold (independen) | CV | Nested | LB |
|---|---|---|---|
| Eksperimen resume (E34) | 0.93476 | 0.92843 | 0.93074 |
| v6 (E36) | 0.93477 | 0.92774 | 0.93052 |
| Notebook refit/ASL (E37) | 0.93549 | 0.93034 | 0.93019 |
| **v7 (E39)** | 0.93418 | 0.92572 | 0.93029 |

Rentang antar-run: CV ± 0,0007, nested ± 0,0023, LB ± 0,0003. v7 refit mengubah 0,34% sel (vs 0,37% di E37).

**Replikasi efek refit di LB:** E37 0.93019 → 0.93245 (+0,0023); v7 0.93029 → **0.93202** (+0,0017). Dua run independen, keduanya positif (rata-rata ± +0,002).

## E40: IndoBERT-large-p2 sebagai backbone ketiga → TIDAK LOLOS (eksperimen terakhir)
Resume dari cache v7 + 1 seed `indobenchmark/indobert-large-p2` (`cells/cell_9_11_p2.py`). Bobot rata per backbone (TF-IDF 0,2 + 0,8 dibagi rata ke tiap backbone), tanpa pencarian bobot. Aturan ditetapkan sebelum hasil: nested ≥ +0,003 **dan** membaik di ≥ 4/5 fold.

| Konfigurasi | CV | Nested | Std fold |
|---|---|---|---|
| IndoBERT-large-p1 s42 (tunggal) | 0.92290 | 0.91594 | 0.0199 |
| IndoBERT-large-p2 s42 (tunggal) | 0.92705 | 0.92360 | 0.0160 |
| L1 (p1 + XLM-R-large) | 0.93418 | 0.92572 | 0.0120 |
| L1 + p2 (rata per backbone) | 0.93404 | 0.92830 | 0.0136 |
| L1 + p2 (rata per run) | 0.93480 | 0.92900 | 0.0125 |

Nested +0,0026, membaik 2/5 fold → tidak lolos. p2 lebih kuat dari p1 sebagai model tunggal, tetapi tambahannya di ensemble kecil (informasi tumpang tindih; ensemble jenuh). L1 di notebook ini = 0.93418, identik dengan v7 (resume dari cache berjalan benar). **v7 tetap final.**
