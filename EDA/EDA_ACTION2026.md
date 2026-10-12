# EDA: ACTION 2026 Data Mining Competition

> Semua angka di dokumen ini dihitung langsung dari `Data/train.csv` dan `Data/test.csv` (12 Okt 2026).
> Gambar ada di `EDA/figures/` dan bisa langsung dipakai di Technical Report.
> Kode EDA yang sama ada di notebook, bagian **4. Exploratory Data Analysis**.

---

## 0. TL;DR: 7 Temuan yang Mengubah Strategi

| # | Temuan | Dampak ke pipeline |
|---|---|---|
| 1 | **Test berisi 161 postingan baru. Tidak ada satu pun caption test yang muncul di train** (train hanya punya 105 postingan + 1.554 tweet tanpa caption) | K-Fold acak akan **bocor**. Wajib **GroupKFold per postingan** supaya CV mirip LB |
| 2 | **Label ditentukan oleh topik postingan**: median 93% komentar dalam satu postingan berlabel topik yang sama | Konteks `Judul_Caption` adalah fitur terpenting. Agregasi prediksi per postingan memberi lompatan skor besar |
| 3 | Teks **sengaja diobfuskasi** dengan 8 jenis noise, termasuk **kata terenkripsi Caesar/ROT** (46,6% komentar mengandung ≥ 1 kata terenkripsi) | Wajib pipeline normalisasi berlapis. Tanpanya kata kunci topik (jalan, sampah, BPJS, begal) tidak terbaca |
| 4 | Imbalanced: positif hanya 7,2–13,7% per pilar | Threshold per kolom harus di-tuning; threshold 0,5 tidak optimal |
| 5 | 77,9% baris single-label, 12,3% tanpa label, 9,8% multi-label | Model multi-label (sigmoid per kolom), bukan softmax |
| 6 | Komentar pendek lebih sering "tidak relevan" (≤ 3 kata: 29,6% tanpa label; > 50 kata: 2,6%) | Panjang komentar dipakai sebagai fitur di tahap stacking |
| 7 | Test **tidak punya baris X/Twitter**; semua baris test punya caption | CV dilaporkan khusus pada baris **non-X** agar selaras dengan LB |

---

## 1. Struktur Data

| | train | test | sample_submission |
|---|---|---|---|
| Baris | 23.297 | 34.687 | 34.687 |
| Kolom | 14 | 5 | 10 |
| ID | 1–23.297, unik, urut | 1–34.687, unik, urut | identik dengan test |
| Duplikat `Teks` | 0 | 0 | – |
| `Teks` test yang juga ada di train | – | 0 | – |
| `Judul_Caption` kosong | 1.554 (semuanya X/Twitter) | 0 | – |
| `Tanggal_Upload` | 2013-07 s/d 2026-07, format `M/D/YYYY` | 2018-02 s/d 2026-07 | – |

- Label di train berupa string `Relevan` / `Tidak Relevan`, **tanpa nilai lain atau NaN**, sehingga aman di-mapping ke 1/0.
- ⚠️ Overview Kaggle menyebut test 34.791 baris, padahal file asli berisi **34.687**. Kita **ikuti file**, dan notebook meng-*assert* ini.

---

## 2. Target (9 label biner)

![Prevalensi label](figures/fig01_label_prevalence.png)

| Pilar | Relevan | % |
|---|---|---|
| Ketertiban_Umum | 3.191 | 13,7% |
| Sosial_Bantuan | 2.885 | 12,4% |
| Pendidikan | 2.829 | 12,1% |
| Infrastruktur | 2.803 | 12,0% |
| Keamanan_Kriminalitas | 2.718 | 11,7% |
| Kesehatan | 2.574 | 11,0% |
| Transportasi_LaluLintas | 2.226 | 9,6% |
| Lingkungan_Kebersihan | 1.993 | 8,6% |
| Administrasi_Perizinan | 1.669 | **7,2%** (minoritas) |

### 2.1 Kardinalitas multi-label

![Kardinalitas](figures/fig02_label_cardinality.png)

| Jumlah label per baris | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Baris | 2.868 | 18.166 | 2.077 | 177 | 8 | 1 |

### 2.2 Ko-okurensi antar pilar

![Ko-okurensi](figures/fig03_cooccurrence.png)

Pasangan yang sering muncul bersama (contoh nyata **cross-agency overlap** yang disebut panitia):
- **Infrastruktur ↔ Pendidikan** (20% dua arah): sekolah rusak atau roboh.
- **Transportasi → Ketertiban** (12%) dan **Transportasi → Infrastruktur** (11%): macet akibat parkir liar atau jalan rusak.
- **Administrasi → Sosial** (10%): pendataan DTKS/KK untuk bansos.
- **Sosial → Pendidikan** (7%): KIP/beasiswa.
- **Keamanan → Ketertiban** (7%): tawuran dan premanisme.

### 2.3 Label per sumber

| Source | % tanpa label | % multi-label |
|---|---|---|
| Facebook | 7,2% | 10,1% |
| Instagram | 12,9% | 6,8% |
| TikTok | 17,0% | 9,2% |
| X (Twitter) | 15,5% | 18,0% |
| YouTube | 9,5% | 10,7% |

---

## 3. Temuan Kunci: Data Terkelompok per Postingan

![Postingan per topik](figures/fig08_posts_per_topic.png)

- Train hanya berisi **105 caption unik** (+1 grup X/Twitter tanpa caption, 1.554 tweet). Rata-rata ± 200 komentar per postingan.
- Test berisi **161 caption unik** (median 196 komentar per postingan, min 4, maks 500). **Overlap caption train–test = 0**, bahkan setelah normalisasi.
- Setiap topik hanya diwakili **8–14 postingan** di train, sehingga variasi konteks yang dilihat model sangat terbatas.

![Kemurnian per postingan](figures/fig04_post_purity.png)

- Dalam satu postingan, **median 93% komentar** berlabel topik dominan postingan tersebut. Contoh: komentar "cilok kecap..." di postingan begal → tidak relevan, sedangkan "kalau sudah dapat jabatan lupa dengan dasarnya" di postingan jalan rusak → **Infrastruktur**. Artinya anotator melabeli komentar **dalam konteks postingan**, termasuk komentar sindiran yang tidak menyebut topik sama sekali.
- **Oracle check:** bila kita tahu proporsi label asli per postingan lalu menebak "label mayoritas postingan" untuk semua komentarnya, skor CV = **0,9285**. Ini batas atas pendekatan *murni level-postingan*. Untuk melewati ± 0,93 (rank 1 LB) model juga harus bisa membedakan komentar yang relevan dan tidak relevan **di dalam** postingan.
- Ada postingan yang ambigu: "Hadeuuh" (79% Keamanan), "pengikut SEMUA ORANG 😡" (74% Sosial). Topiknya hanya bisa ditebak dari komentar lain, sehingga agregasi prediksi per postingan membantu.

**Konsekuensi validasi:** dengan K-Fold acak, komentar dari postingan yang sama muncul di train dan val, model cukup "menghafal caption", dan CV jadi terlalu optimis (tidak selaras dengan LB, yang berisiko kena sanksi Aturan 4). Karena itu kita membuat **Post-Grouped Stratified K-Fold**: postingan dibagi ke 5 fold dan diseimbangkan per topik dominan, sementara tweet X dibagi dengan StratifiedKFold biasa. Hasilnya tiap fold berisi ± 21 postingan dan ± 4.600 baris.

---

## 4. Karakteristik Teks

![Panjang komentar](figures/fig07_length.png)

| | Train | Test |
|---|---|---|
| Panjang komentar (median) | 58 karakter / 10 kata | 54 karakter / 9 kata |
| Panjang komentar (maks) | 5.335 karakter | 4.396 karakter |
| Panjang caption (median) | 225 karakter | 292 karakter |
| Panjang caption (maks) | 1.873 karakter | 2.373 karakter |

- **Komentar tanpa label cenderung pendek** (median 6 kata vs 11 kata untuk yang berlabel).

| Panjang komentar | ≤ 3 kata | 4–6 | 7–10 | 11–20 | 21–50 | > 50 |
|---|---|---|---|---|---|---|
| % tanpa label | 29,6% | 17,7% | 11,1% | 6,8% | 6,1% | 2,6% |

![Source](figures/fig06_source.png)

Distribusi Source train dan test mirip, kecuali **X/Twitter yang hanya ada di train**.

---

## 5. Noise & Obfuscation (Tantangan 1) dan Cara Membersihkannya

![Obfuscation](figures/fig05_obfuscation.png)

Data ini **sengaja diserang** supaya pencocokan kata kunci gagal. Noise hampir selalu ditaruh pada **kata kunci topik** (jalan, parkir, sampah, BPJS, begal, sekolah, bansos, ...).

| # | Jenis noise | Contoh asli | Prevalensi (komentar / caption) | Penanganan di notebook (`normalize_stage1` → `clean_stage2`) |
|---|---|---|---|---|
| 1 | Huruf **fullwidth** & font matematika | `ｐａｒｋｉｒ`, `𝗺𝗮𝗰𝗲𝘁` | 8,6% / 42,5% | `unicodedata.normalize("NFKC")` |
| 2 | **Homoglyph Cyrillic** (mirip Latin) | `bеgаl` (е, а Cyrillic), `Наltе`, `BРJS` | 7,7% / 43,6% | Tabel `HOMOGLYPH` Cyrillic/Greek → Latin |
| 3 | **Zero-width space** di antara huruf | `r​u​s​a​k` (U+200B) | 13,0% / 38,0% | Hapus `[​-‏⁠-⁤﻿…]` |
| 4 | **Huruf bertitik** | `j.a.l.a.n`, `p.a.r.k.i.r. .l.i.a.r`, `K.T.P` | 4,5% / 23,7% | Regex gabung huruf tunggal bertitik |
| 5 | **Huruf berspasi** | `b e g a l`, `J a l a n R u s a k` | 4,0% / 24,8% | Regex gabung ≥ 3 huruf tunggal berspasi |
| 6 | **Leetspeak** | `j4l4n ru54k`, `53k0l4h`, `BPJ5`, `f45k35` | 24,8% / 44,7% | Peta `4→a 3→e 1→i 0→o 5→s 7→t 9→g 6→g 8→b`, **hanya** pada token campuran huruf+angka yang bukan satuan/nominal (`Rp2`, `10rb`, `2024` aman) |
| 7 | **Elongasi** | `paraaahhh`, `sosialllll` | 15,3% / 17,7% | Huruf berulang ≥ 3 → 1 |
| 8 | **Kata terenkripsi Caesar/ROT-n** (temuan sendiri, tidak disebut panitia) | `dmjq` = udah (ROT9), `zrarzonx` = menembak (ROT13), `Rjsyjwn` = Menteri (ROT5), `Xneran alroenat` = karena nyebrang | **46,6% komentar**, 6,0% token komentar, 16.566 jenis token | Untuk setiap token tidak umum, coba 25 pergeseran. Ganti bila hasilnya kata **jauh lebih sering** (≥ 5× frekuensi & ≥ 30/15/5 kemunculan untuk panjang 4/5/≥ 6 huruf). Kosakata dibangun dari **train saja** (versi train+test memberi skor CV yang sama, lihat Analysis E11) |

Noise lain yang ikut dibersihkan:
- Emoji (58,9% komentar): dibuang dari input model. Emoji di akhir caption (⚠️ ❗ 🛑 💥 👀) terlihat seperti injeksi acak.
- URL dan `@mention` dibuang, `#Hashtag` dibuka (`#JalanRusak` → `jalan rusak`).
- Reduplikasi `masing2` → `masing masing`, `t4` → `tempat`.
- Slang umum dinormalisasi lewat kamus kecil buatan sendiri (`yg→yang`, `gak→tidak`, `rs→rumah sakit`, `nakes→tenaga kesehatan`, ...). Kamus ini ditulis manual di kode, **bukan data eksternal**.

### 5.1 Contoh sebelum → sesudah

| Asli | Setelah cleaning |
|---|---|
| `Klu dmjq dapat jabatan dmjq lupa dgn qnfne nya 🤦‍♂️` | `kalau sudah dapat jabatan sudah lupa dengan dasar nya` |
| `...tukang ｐａｒｋｉｒ gelap ... krn oknum yg diberi wewenang` | `...tukang parkir gelap ... karena oknum yang diberi wewenang` |
| `Rekaman CCTV, Penampakan Ｂｅｇａｌ Vdglv Tewaskan Kurir...` | `rekaman cctv, penampakan begal sadis tewaskan kurir...` |
| `#SadarDiriAje ＪＰＯ & Наltе rusak ... Xneran alroenat pun lewat` | `sadar diri aje jpo halte rusak ... karena nyebrang pun lewat` |
| `Menteri Kesehatan ... rujukan p​a​s​i​e​n B.P.J.S ... p4513n ... rum4h 54k1t` | `menteri kesehatan ... rujukan pasien bpjs ... pasien ... rumah sakit` |
| `Saya bnujud sempatkan zryvung ... Mall P3l4y4n4n Publ1k (MPP)` | `saya selalu sempatkan melihat ... mall pelayanan publik mpp` |

### 5.2 Efek normalisasi (terukur)

| Metrik | Raw | Clean |
|---|---|---|
| Ukuran kosakata komentar train | 46.482 | 31.469 (−32%) |
| OOV rate komentar test terhadap kosakata train | 8,60% | 6,48% |

*(Angka "Clean" di atas memakai kosakata decoder train+test. Dengan default notebook, yaitu kosakata dari train saja, hanya 0,62% token test yang ter-decode berbeda dan skor CV-nya identik.)*

Normalisasi menyatukan varian obfuscation dari kata yang sama, sehingga kosakata menyusut sepertiga dan kata kunci topik kembali terbaca oleh TF-IDF maupun tokenizer Transformer.

### 5.3 Urutan langkah cleaning (penting, karena urutan memengaruhi hasil)

```
NFKC → homoglyph → hapus zero-width → hapus URL/mention → gabung huruf bertitik
→ gabung huruf berspasi → buka hashtag (split camelCase) → reduplikasi angka-2 → leetspeak
→ lowercase → elongasi → hapus emoji/simbol → [build vocab] → Caesar-decode → slang
```

Alasan urutan:
- Homoglyph dan zero-width harus dibersihkan **sebelum** regex huruf, karena `j​a​l​a​n` baru terbaca sebagai huruf berurutan setelah ZW dibuang.
- Leetspeak dijalankan sebelum Caesar karena ada kata yang terkena keduanya: `1lq0dq9ld` → `ilqodqgld` → `finlandia`.
- Hashtag diproses **sebelum** lowercase supaya `#JalanRusak` masih bisa dipecah di batas camelCase.

---

## 6. Ringkasan Keputusan dari EDA

1. **Input model** = pasangan `caption_bersih [SEP] komentar_bersih`. Caption kosong (X/Twitter) diganti `"tidak ada caption"`.
2. **Validasi** = Post-Grouped Stratified 5-Fold. Skor utama dilaporkan pada baris non-X.
3. **Metric** = Mean column-wise Macro F1, dengan **threshold per kolom** yang dicari pada OOF.
4. **Konteks postingan** = rata-rata prediksi semua komentar dalam postingan yang sama dipakai sebagai fitur tahap kedua (post-context). Ini bukan pseudo-label karena tidak ada pelatihan ulang memakai label tebakan test. **Tidak dipakai di notebook percobaan pertama (dihapus agar tanpa wilayah abu-abu).** Pada run Colab pertama, versi stacker awal juga justru menurunkan skor IndoBERTweet (lihat Analysis E13).
5. **Fitur tambahan stacking** = panjang komentar (komentar pendek lebih sering tidak relevan).
6. **Model** = TF-IDF + Logistic Regression (cepat, kuat di kata kunci) dan Transformer IndoBERTweet (paham slang dan konteks sindiran), lalu ensemble. Detail dan alasan pemilihan ada di `Analysis/Analysis_ACTION2026.md`.
