# Rencana Abu-Abu: Post-Context (Disimpan, Belum Dipakai)

> **Status:** submission pertama memakai notebook utama di folder induk, yang **tanpa** wilayah abu-abu (data test hanya untuk inferensi).
> Folder ini menyimpan ide, data eksperimen, dan notebook siap pakai, kalau nanti tim **dan panitia** setuju.

## 1. Isi folder

| File | Isi |
|---|---|
| `ACTION2026_DataMining_LemparKakas_PostContext_Colab.ipynb` | Identik dengan notebook utama, plus post-context di sel **8.1** (pemilihan metode di OOF) dan sel **9** (diterapkan ke test) |
| `ACTION2026_DataMining_LemparKakas_PostContext_Local.ipynb` | Versi lokal dari notebook di atas |
| `Rencana_Abu_Abu.md` | Dokumen ini |

## 2. Ide & cara kerja

Label sangat mengikuti topik postingan (median 93% komentar di satu postingan berlabel sama). Komentar pendek atau sindiran ("hadeuh", "cilok kecap...") sulit ditebak sendirian. Idenya: gabungkan prediksi komentar dengan **rata-rata prediksi semua komentar di postingan yang sama** (caption sama).

Notebook varian menguji 3 kandidat di **OOF train**, lalu memilih yang terbaik secara otomatis:

| Kandidat | Rumus | Catatan |
|---|---|---|
| `none` | `p` | Sama dengan notebook utama |
| `alpha` | `α·p + (1−α)·mean_postingan`, α ∈ {0; 0,1; …; 1} | α = 1 sama dengan `none` |
| `lr_stacker` | Logistic Regression per label dengan 5 fitur **label itu sendiri**: logit p, logit mean postingan, std, rank persentil, log panjang komentar | Versi awal yang memakai fitur ke-9 label terbukti overfit (lihat §3) |

- **Bukan pseudo-labeling:** tidak ada model yang dilatih ulang dengan tebakan test, dan tidak ada label test yang dipakai. Semua parameter (α, koefisien stacker, threshold) dipelajari dari OOF train.
- **Kenapa abu-abu:** saat inferensi, prediksi satu baris test ikut dipengaruhi **input baris test lain** di postingan yang sama (inferensi transduktif). Aturan lomba tidak membahas ini secara eksplisit.

## 3. Hasil yang sudah ada (Mean Column-wise Macro F1, OOF non-X)

| Eksperimen | Tanpa post-context | Dengan post-context | Catatan |
|---|---|---|---|
| TF-IDF + LR (E7) | 0.8409 | **0.8954** (α = 0,1) · 0.8937 (stacker 9-label) | Sangat membantu model yang lemah di level komentar |
| IndoBERTweet + TF-IDF blend, run Colab pertama (E12/E13) | **0.9219** | 0.8958 (stacker 9-label) ❌ | Stacker menghafal pola lintas-topik dari ± 84 postingan train |
| IndoBERTweet + versi baru (`alpha` / `lr_stacker` 5 fitur) | – | **belum diukur** | Jalankan notebook varian, lihat tabel kandidat di sel 8.1 |

> Run Colab pertama (E12) juga memakai kosakata Caesar decoder dari train+test (abu-abu #1). Ide itu **ditinggalkan permanen** karena skor CV identik dengan versi train saja (E11), jadi tidak ada gunanya mengambil risiko.

## 4. Kriteria sebelum dipakai

1. Ada **konfirmasi tertulis dari panitia** lewat jalur privat (bukan forum Discussion publik).
2. Gain OOF **≥ +0,005** dibanding `none`, dan konsisten naik di **≥ 4 dari 5 fold**.
3. Sanity check: persentase komentar test "tanpa label" tidak menyimpang jauh dari train (± 12%). Run E12 hanya 4,5%, tanda prediksi positif berlebihan.
4. Kalau salah satu tidak terpenuhi, tetap pakai notebook utama.

## 5. Template pertanyaan ke panitia

> Halo panitia ACTION 2026, kami dari tim Lempar Kakas ingin konfirmasi teknis. Apakah diperbolehkan, **pada tahap inferensi**, menggabungkan prediksi model untuk satu komentar dengan **rata-rata prediksi model atas komentar lain yang memiliki `Judul_Caption` sama** di `test.csv`? Tidak ada pelatihan ulang menggunakan data test, tidak ada pseudo-labeling, dan tidak ada label test yang dipakai. Seluruh parameter penggabungan dipelajari hanya dari data train (out-of-fold). Terima kasih.

## 6. Teks pengungkapan untuk Technical Report (jika dipakai)

> Pada tahap inferensi kami menerapkan *post-context aggregation*: probabilitas prediksi setiap komentar digabungkan dengan rata-rata probabilitas prediksi komentar lain pada postingan yang sama. Parameter penggabungan dipilih melalui validasi out-of-fold berbasis kelompok postingan pada data latih. Tidak ada pelatihan ulang menggunakan data uji maupun pseudo-label. Penggunaan teknik ini telah dikonfirmasi kepada panitia pada <tanggal>.

## 7. Cara menjalankan

1. Upload `ACTION2026_DataMining_LemparKakas_PostContext_Colab.ipynb` ke Colab (GPU L4), lalu **Restart and run all** (± 35 menit).
2. Lihat tabel kandidat di sel **8.1** dan baris `Post-Context Method`. Kalau yang terpilih `none`, berarti post-context tidak membantu, jadi selesai di situ.
3. Catat hasilnya di `Analysis/Analysis_ACTION2026.md` §6.
4. Submit **hanya** jika kriteria §4 terpenuhi.
