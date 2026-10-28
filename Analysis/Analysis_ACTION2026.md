# Analysis: Model, Hasil Training & Log Perubahan (ACTION 2026)

> Dokumen ini adalah **catatan analisis tim**: alasan pemilihan model, hasil training/validasi, analisis kesalahan, dan **log perubahan (changelog) setiap eksperimen**. Lanjutkan pencatatan di §6 setiap kali ada eksperimen baru di Colab.
>
> Semua skor = **Mean Column-wise Macro F1** pada **OOF baris non-X**, dengan validasi **Post-Grouped Stratified 5-Fold**. Postingan validasi tidak pernah dilihat saat training, persis seperti kondisi test. Angka "@best-th" berarti threshold sudah di-tuning per label.

---

## 1. Ringkasan Hasil

| Tahap / Model | CV (non-X) | Status |
|---|---|---|
| Semua prediksi = 0 (sanity) | 0.4711 | Terukur |
| **Oracle** "label mayoritas postingan" (memakai label asli) | 0.9285 | Terukur, batas atas pendekatan *murni* level-postingan |
| TF-IDF + Logistic Regression | **0.8409** | Terukur, 5-fold penuh (direproduksi persis oleh notebook) |
| TF-IDF + post-mean blend (α = 0.1) | **0.8954** | Terukur, 5-fold penuh |
| TF-IDF + LR stacker post-context | 0.8937 | Terukur, 5-fold penuh |
| **IndoBERTweet** 5-fold × 3 epoch (run Colab L4, 31,8 menit) | **0.9214** | Terukur (@0.5: 0.9042). Per fold: 0.9178 / 0.9319 / 0.9073 / 0.9433 / 0.9376 |
| **Blend** 0.05 TF-IDF + 0.95 IndoBERTweet | **0.9219** | Terukur (run Colab) |
| Blend + **LR stacker versi awal** (fitur 9 label) | 0.8958 ❌ | Terukur (run Colab). **Turun 0,026**, lihat E13 |
| Blend + post-context **versi baru** (kandidat A/B) | ⏳ | Disimpan di folder `Abu-Abu/`, belum dipakai (keputusan tim) |
| **Submission1**: notebook utama tanpa abu-abu (IndoBERTweet 0.9179 + TF-IDF, bobot 0.85/0.15) | **0.9193** | **LB publik 0.91875 · rank 6** (12 Okt). Selisih CV–LB hanya **−0,0006** |
| **Submission2 (S3)**: TF-IDF + IndoBERTweet 3 seed + IndoBERT-base-p1 (bobot 0.2/0.4/0.4) | **0.92437** | **LB publik 0.92482 · rank 10** (13 Okt, leaderboard ikut naik). Selisih CV–LB **+0,0005** |
| **Submission3 (S4)**: TF-IDF + IndoBERT-p1 + **XLM-R-base** + **IndoBERT-large-p1** (bobot 0.2/0.2/0.3/0.3, IndoBERTweet 0) | **0.93129** | **LB publik 0.92732 · rank 8** (14 Okt). S5 (bobot rata) LB 0.92502. Selisih CV–LB **−0,0040** (nested 0.92642 justru lebih dekat) |
| **Submission5 (S6, v5 run ulang 26 Okt)**: 8 run, epoch tetap, kamus daerah | **0.93137** (nested 0.92060) | **LB 0.92835**; S4 run yang sama LB 0.92854 (E29) |
| Post-smoothing di atas ensemble 8 / 10 run (E31) | 0.9188–0.9204 / 0.9196–0.9230 (nested) | **Ditolak**: baseline 0.9206 / 0.9245 lebih tinggi |
| **Submission7 (L1)**: TF-IDF 0.2 + rata 6 run large (IndoBERT-large 3 seed + XLM-R-large 3 seed), tanpa pencarian bobot (E34) | **0.93476** (nested **0.92843**) | **LB 0.93074** (rank ± 30 per 26 Okt; LB sudah jauh naik sejak 14 Okt). Dipilih sebagai konfigurasi final (notebook v6) |
| Submission8 (v6, L1 5-fold) | 0.93477 (nested 0.92774) | LB 0.93052 |
| Submission9 (refit FULL100 vs L1_fold, run yang sama) | L1 0.93549 (nested 0.93034) | **LB 0.93245** vs 0.93019 (+0,0023) → refit dipakai |
| **Submission11 (v7 FINAL: L1 + full-data refit)** | 0.93418 (nested 0.92572) | **LB refit 0.93202**, 5-fold 0.93029 |

**Leaderboard publik setelah Submission1 (12 Okt):**

| Rank | Tim | Skor | Selisih dari kita |
|---|---|---|---|
| 1 | Sistemhitam | 0.93278 | +0.0140 |
| 2 | Duar | 0.92771 | +0.0090 |
| 3 | Jika Ada Dana Kami Berangkat | 0.92607 | +0.0073 |
| 4 | SIRI Larper | 0.92503 | +0.0063 |
| 5 | coba | 0.92337 | +0.0046 |
| **6** | **Lempar Kakas** | **0.91875** | – |
| 7 | GDR Bantargebang | 0.91334 | −0.0054 |

**Leaderboard publik setelah Submission2 (13 Okt, 20:57):**

| Rank | Tim | Skor | Selisih dari kita |
|---|---|---|---|
| 1 | Sistemhitam | 0.93278 | +0.0080 |
| 2 | Duar | 0.92872 | +0.0039 |
| 3 | SIRI LARPER | 0.92872 | +0.0039 |
| 4 | jangan makan mie sama teh ding | 0.92792 | +0.0031 |
| 5 | SAGARAS | 0.92784 | +0.0030 |
| 6 | kapan ngerjain skripsi kalo gi | 0.92638 | +0.0016 |
| 7 | Jika Ada Dana Kami Berangkat | 0.92607 | +0.0013 |
| 8 | CH kampusku samping padel T_T | 0.92570 | +0.0009 |
| 9 | Terserah Kakak | 0.92506 | +0.0002 |
| **10** | **Lempar Kakas** | **0.92482** | – |

**Leaderboard publik setelah Submission3 (14 Okt, 13:28):**

| Rank | Tim | Skor | Selisih dari kita |
|---|---|---|---|
| 1 | Sistemhitam | 0.93278 | +0.0055 |
| 2 | TUKANGDATA | 0.93223 | +0.0049 |
| 3 | Duar | 0.93186 | +0.0045 |
| 4 | SAGARAS | 0.93076 | +0.0034 |
| 5 | SIRI LARPER | 0.92905 | +0.0017 |
| 6 | coba | 0.92803 | +0.0007 |
| 7 | jangan makan mie sama teh ding | 0.92792 | +0.0006 |
| **8** | **Lempar Kakas** | **0.92732** | – |

**Kesimpulan dari run Colab:**
1. **IndoBERTweet adalah model utama**: CV 0.9214 vs TF-IDF 0.8409 (+0,08). Topik yang paling terbantu justru yang tadinya terlemah: Transportasi +0,158, Administrasi +0,154, Keamanan +0,084.
2. **TF-IDF hampir tidak menambah apa-apa** di blend (bobot 0,05, +0,0005). Model ini tetap dipertahankan sebagai baseline dan pembanding di laporan.
3. **LR stacker versi awal merusak skor** (0.9219 → 0.8958) karena overfit ke pola lintas-topik postingan train (E13). Notebook terbaru sudah memperbaikinya: stacker hanya memakai fitur label sendiri, dan ada pilihan "tanpa post-context" yang otomatis terpilih bila post-context tidak membantu.
4. **Submission1 (notebook aman, tanpa post-context): CV 0.9193 → LB 0.91875, rank 6.** CV dan LB hampir identik, sehingga skema validasi terbukti bisa dipercaya untuk memilih eksperimen berikutnya (§7).

> **Pembaruan 26 Okt (menggantikan kesimpulan 1–2 di atas untuk konfigurasi final):** model utama sekarang **IndoBERT-large-p1 dan XLM-R-large** (masing-masing 3 seed). Ablasi E33 menunjukkan IndoBERTweet, IndoBERT-p1, dan XLM-R-base hampir tidak menambah skor ensemble (ΔCV ≤ ± 0,0005 bila dikeluarkan), sedangkan model large menyumbang paling besar (−0,0017 dan −0,0009 bila dikeluarkan). Konfigurasi final L1 (E34): CV 0.93476, nested 0.92843, LB 0.93074. Rincian: `Experiments/README.md`.

---

## 2. Alasan Pemilihan Model (Kecocokan dengan Karakter Data)

### 2.1 Dari karakter data ke kebutuhan model

| Karakter data (hasil EDA) | Kebutuhan model | Jawaban di pipeline |
|---|---|---|
| Teks media sosial pendek (median 10 kata), slang, singkatan, typo | Model yang paham bahasa informal Indonesia | **IndoBERTweet**, di-pretrain pada ± 409 juta token tweet Indonesia; kosakata WordPiece-nya dibangun dari tweet |
| Obfuscation berat (homoglyph, zero-width, leetspeak, **Caesar/ROT**) | Input yang sudah dinormalisasi; tokenizer tidak boleh melihat `zrarzonx` | Pipeline cleaning 2 tahap (EDA §5); TF-IDF char n-gram sebagai penahan sisa noise |
| Label ditentukan **topik postingan** (median 93% komentar satu postingan berlabel sama), banyak komentar sindiran tanpa kata kunci | Model harus membaca caption **dan** komentar sekaligus, serta interaksi keduanya | **Sentence-pair** `[CLS] caption [SEP] komentar [SEP]`: self-attention menghubungkan token komentar dengan konteks caption |
| **Postingan test 100% baru** (0 dari 161 ada di train), sementara train hanya 105 postingan | Generalisasi ke topik/kasus baru, bukan menghafal caption | Pengetahuan semantik pre-training ("angkot", "puskesmas", "DTKS" otomatis dekat dengan topiknya) + GroupKFold untuk mengukur generalisasi dengan jujur |
| ± 200 komentar per postingan di test | Bukti dari banyak komentar bisa dikumpulkan | **Post-context**: rata-rata/std/rank prediksi di postingan yang sama |
| Multi-label (9,8% baris > 1 label) dengan ko-okurensi kuat (Infra↔Pendidikan 20%) | Satu encoder bersama dan 9 output sigmoid | Head linear 9-output + BCE; stacker per label memakai fitur ke-9 label sekaligus |
| Imbalanced (7–14% positif) dan metric Macro-F1 kelas 0 & 1 | Keputusan biner yang dikalibrasi per kolom | **Threshold tuning per label** di OOF (bukan resampling yang mengubah distribusi) |
| Subjektivitas anotator (5–15% komentar "tidak relevan" di postingan bertopik jelas; konvensi label tidak selalu sesuai deskripsi, lihat §4) | Loss yang tidak terlalu percaya diri pada label | **Label smoothing 0.05** pada BCE |

### 2.2 Kenapa kombinasi ini (dan bukan alternatif lain)

| Opsi | Keputusan | Alasan |
|---|---|---|
| **TF-IDF + Logistic Regression** | ✅ Model 1 | Cepat (± 30–60 detik/fold), kuat pada kata kunci topik, interpretable. Char n-gram tahan sisa typo. Baseline sekaligus sumber keragaman ensemble |
| LightGBM di atas TF-IDF | ❌ | Fitur teks sparse berdimensi 200 ribu lebih cocok untuk model linear. Sebagai stacker pun LightGBM kalah dari LR (0.8826 vs 0.8937, E7) |
| **IndoBERTweet-base** (`indolem/indobertweet-base-uncased`) | ⚪ Dipakai s.d. v5, **dikeluarkan di v6** | Domain pre-training (tweet Indonesia) paling dekat dengan komentar media sosial dan menjadi model utama s.d. Submission2. Di ensemble dengan model large, kontribusinya ± 0 (E33) |
| IndoBERT-base-p1 (`indobenchmark/indobert-base-p1`) | ⚪ Dipakai s.d. v5, **dikeluarkan di v6** | Pre-training Indo4B yang lebih formal; berguna untuk keragaman di v3–v4, tetapi kontribusinya ± 0 setelah ada model large (E33) |
| XLM-R-base (`FacebookAI/xlm-roberta-base`) | ⚪ Dipakai v4–v5, **dikeluarkan di v6** | Kontribusi ± 0 setelah ada XLM-R-large (E33) |
| **IndoBERT-large-p1** (`indobenchmark/indobert-large-p1`, LR 1,5e-5) | ✅ **Model utama v6** (3 seed) | Model tunggal terbaik sejak v4 (0,93 CV); kekhawatiran awal soal overfit ke caption tidak terbukti karena epoch dibatasi 2 dan label smoothing |
| **XLM-R-large** (`FacebookAI/xlm-roberta-large`, LR 1e-5) | ✅ **Model utama v6** (3 seed) | Pre-training CC-100 mencakup Jawa & Sunda; model tunggal paling stabil antar fold (std 0,010); multi-seed menaikkan grupnya 0,9300 → 0,9325 (E32) |
| LLM zero/few-shot (GPT, Claude, Gemini, dll.) untuk melabeli test | ⛔ **Dilarang** | Aturan 3.1 |
| Pseudo-labeling test | ⛔ **Dilarang panitia** | QnA no. 8 (`Spesifikasi/QnA_Panitia.md`): tidak diperbolehkan meskipun label berasal dari model sendiri. Post-context **bukan** pseudo-label (diizinkan, QnA no. 7) |
| K-Fold acak | ⛔ | Bocor topik postingan sehingga CV terlalu optimis dan tidak selaras dengan LB (berisiko sanksi Aturan 4) |

### 2.3 Post-Context: kapan membantu dan kapan tidak

Prediksi per komentar itu "berisik": komentar seperti "cilok kecap..." atau "hadeuh" tidak menyebut topik. Karena label mengikuti topik postingan, **rata-rata prediksi semua komentar di postingan yang sama** menjadi estimator topik postingan yang stabil, ibarat ratusan komentar "memberi suara". Notebook terbaru menguji kandidat berikut dan memilih otomatis yang terbaik di OOF:
- **A. Post-mean blend:** `α·p + (1−α)·mean_postingan` dengan α ∈ {0; 0,1; …; 1,0}. **α = 1,0 berarti tanpa post-context**, jadi hasil seleksi tidak pernah lebih buruk daripada blend biasa.
- **B. LR stacker per label**, hanya dengan 5 fitur **label itu sendiri**: logit p, logit post_mean, post_std, post_rank, log panjang komentar.

**Bukti dari eksperimen:**
- TF-IDF (sinyal per komentar lemah) sangat terbantu: 0.8409 → 0.8954 (α = 0,1).
- IndoBERTweet (sinyal per komentar sudah kuat) justru **turun** dengan LR stacker versi awal yang memakai fitur ke-9 label: 0.9219 → 0.8958. Stacker itu menghafal pola lintas-topik dari ± 84 postingan train, yang tidak berlaku di postingan baru (E13).
- Jadi untuk model kuat, manfaat post-context **belum tentu ada**.
- **Pembaruan 26 Okt (E31):** post-mean blend diuji ulang secara nested di atas ensemble 8 run dan 10 run, dan **tidak membantu** (baseline 0.9206 / 0.9245 vs post-smoothing terbaik 0.9204 / 0.9230; α terpilih tidak stabil antar fold). Panitia menyatakan post-context **diizinkan** (QnA no. 7), tetapi tidak dipakai di pipeline final karena tidak menaikkan skor.

Fitur dihitung **identik** di train (dari OOF; postingan tidak pernah dilihat model) dan di test (dari prediksi model pada komentar test). Tidak ada label test yang dipakai.

---

## 3. Hasil Training & Validasi

### 3.1 TF-IDF + Logistic Regression (5-fold penuh)

| Fold | Macro-F1@0.5 | Macro-F1@best-th |
|---|---|---|
| OOF keseluruhan (non-X) | 0.7855 | **0.8409** |

| Topik | TF-IDF | TF-IDF + post-mean (α=0.1) |
|---|---|---|
| Infrastruktur | 0.800 | 0.831 |
| Kesehatan | 0.975 | 0.978 |
| Administrasi_Perizinan | **0.739** | 0.886 |
| Lingkungan_Kebersihan | 0.860 | 0.899 |
| Ketertiban_Umum | 0.846 | 0.902 |
| Transportasi_LaluLintas | **0.747** | **0.815** |
| Sosial_Bantuan | 0.923 | 0.943 |
| Keamanan_Kriminalitas | 0.812 | 0.876 |
| Pendidikan | 0.866 | 0.929 |
| **Mean** | **0.8409** | **0.8954** |

- Fitur: word 1–2gram komentar (100k) + char_wb 2–5gram komentar (100k) + word 1–2gram caption (fit di caption unik). Total ± 94 ribu fitur aktif per fold. `C = 4`, `class_weight = "balanced"`.
- Selisih @0.5 vs @best-th (0.7855 → 0.8409) membuktikan **threshold tuning wajib** untuk metric ini.
- File model per fold hanya ± 7 MB (`.joblib`), karena atribut `stop_words_` vectorizer dibuang.

### 3.2 IndoBERTweet (sentence-pair)

| Item | Nilai |
|---|---|
| Panjang token rata-rata (caption + komentar) | 85 token · p95 238 · hanya **3,0%** baris terpotong di `max_len = 256` |
| **OOF 5-fold (run Colab L4)** | @0.5 **0.9042** · @best-th **0.9214** |
| Kecepatan | L4 (batch 16 × accum 2): ± 2 menit/epoch, total 31,8 menit. RTX 4050 Laptop (batch 8 × accum 4): ± 9 menit/epoch |
| Memori lokal | Laptop dengan batch 16 → *"bad allocation"* dan freeze (commit memory habis); batch 8 → aman tetapi butuh ± 7 GB commit |

Riwayat per fold (val Macro-F1@best-th; **tebal** = epoch yang disimpan):

| Fold | Epoch 1 | Epoch 2 | Epoch 3 | val loss terendah |
|---|---|---|---|---|
| 1 | **0.9178** | 0.9168 | 0.9147 | epoch 2 |
| 2 | **0.9319** | 0.9308 | 0.9292 | epoch 2 |
| 3 | 0.8964 | 0.9034 | **0.9073** | epoch 1 |
| 4 | **0.9433** | 0.9403 | 0.9380 | epoch 1 |
| 5 | 0.9370 | **0.9376** | 0.9350 | epoch 1 |

Per topik (OOF, @best-th) dibanding TF-IDF:

| Topik | TF-IDF | IndoBERTweet | Δ |
|---|---|---|---|
| Infrastruktur | 0.800 | 0.868 | +0.068 |
| Kesehatan | 0.975 | 0.981 | +0.006 |
| Administrasi_Perizinan | 0.739 | 0.894 | **+0.154** |
| Lingkungan_Kebersihan | 0.860 | 0.921 | +0.061 |
| Ketertiban_Umum | 0.846 | 0.938 | +0.092 |
| Transportasi_LaluLintas | 0.747 | 0.905 | **+0.158** |
| Sosial_Bantuan | 0.923 | 0.962 | +0.039 |
| Keamanan_Kriminalitas | 0.812 | 0.896 | +0.084 |
| Pendidikan | 0.866 | 0.929 | +0.063 |
| **Mean** | **0.8409** | **0.9214** | **+0.080** |

Catatan interpretasi:
- @0.5 di bawah @best-th karena **label smoothing** + imbalance membuat probabilitas positif "tertekan". Ini wajar dan sudah ditangani threshold tuning.
- **Model cepat overfit:** 3 dari 5 fold mencapai skor terbaik di epoch 1, dan val loss naik setelah epoch 2. Data hanya punya ± 84 postingan per fold-train, jadi model cepat "hafal" caption. Coba `epochs = 2`, `lr = 2e-5`, multi-seed, atau backbone kedua.
- **CV sedikit optimis:** epoch terbaik dipilih memakai fold validasi yang sama, sehingga OOF ± 0,002–0,005 lebih tinggi dari kondisi sebenarnya. Kalau ingin CV paling jujur, set jumlah epoch tetap untuk semua fold.
- Infrastruktur tetap terlemah (0.868) karena sering menjadi label **sekunder** (sekolah roboh, jembatan di postingan transportasi).
- Kurva `val_loss` dan `val Macro-F1` per fold otomatis digambar di sel 9.2. **Simpan gambarnya untuk laporan.**

### 3.3 Verifikasi notebook (smoke test end-to-end)

Notebook versi lokal dijalankan **Run-All** dengan Transformer mini (BERT acak 2 layer) untuk menguji semua jalur kode tanpa training 2,5 jam:
- ✅ 47 sel selesai tanpa error, termasuk EDA, cleaning, fold, TF-IDF, transformer (train, checkpoint, prediksi), blend, post-context A/B, threshold, evaluasi, `submission_file.csv` (34.687 × 10, lolos semua *assert* format), dan penyimpanan artefak.
- ✅ Hasil cleaning dan pembagian fold di notebook **100% identik** dengan eksperimen.
- ✅ TF-IDF di notebook mereproduksi OOF **0.84090** secara persis (deterministik).
- ✅ Mode `CFG.resume = True` terbukti bisa melanjutkan dari fold yang sudah tersimpan.
- ✅ Smoke test diulang **dari nol dengan default final** (kosakata Caesar dari train saja): 0 error, 0 warning, dan TF-IDF OOF **0.84092**.
- ✅ Kompatibel dengan **pandas 2.3 / scikit-learn 1.7 / numpy 2.3** (setara Colab) maupun **pandas 3.0 / scikit-learn 1.9 / numpy 2.5**. Hasil di kedua environment identik.
- ✅ Training penuh sudah teruji berkali-kali di Colab (E12, E17, E19, E24, E27, E29), termasuk model large di A100. Dua run v5 dengan kode identik (E27 vs E29) berbeda ≤ ± 0,003 untuk model tunggal dan ± 0,0005 untuk ensemble.

---

## 4. Analisis Kesalahan & Insight per Topik

Dari analisis level-postingan pada OOF TF-IDF, **38 dari 105 postingan** memiliki himpunan topik prediksi yang berbeda dari mayoritas label asli. Polanya:

| Pola kesalahan | Contoh postingan (label asli) | Kenapa sulit | Yang membantu |
|---|---|---|---|
| **Kosakata baru** yang tidak ada di postingan train lain | "Angkot ugal-ugalan di Jalan besar Delitua..." (Transport 87%), lalu TF-IDF tidak memprediksi apa pun | TF-IDF hanya mengenal kata yang pernah dilihat bersama label | Pengetahuan semantik IndoBERTweet ("angkot" ≈ transportasi umum) |
| **Konvensi label anotator ≠ deskripsi resmi** | "Pemuda dari luar daerah ... mencari lawan **tawuran**" berlabel **Ketertiban_Umum** 93%, padahal deskripsi resmi menaruh tawuran di Keamanan | Label noise / subjektivitas anotator (Tantangan 4) | Label smoothing; konteks caption; jangan *hard-code* kata kunci |
| **Postingan multi-topik** | "Atap SMAN 7 Mataram roboh" (Pendidikan 76%, Infra 45%, Sosial 28%); "Jakarta dikepung banjir, macet" (Lingkungan 78%, Infra 23%, Transport 21%) | Label sekunder hanya ada pada sebagian komentar | Model sentence-pair dan stacker LR (fitur `post_std`) |
| **Banyak komentar tidak relevan** dalam postingan | "100% air limbah ... diolah" (43% tanpa label); "Natalius Pigai ... menembak begal" (45% tanpa label) | Butuh diskriminasi tingkat komentar, bukan hanya topik postingan | Transformer membaca isi komentar; fitur `post_rank` & panjang komentar |
| **Caption miskin informasi** | "Hadeuuh" (Keamanan 79%), "pengikut SEMUA ORANG 😡" (Sosial 74%) | Topik hanya bisa disimpulkan dari komentar lain | **Post-context** |

**Insight per topik:**
- **Kesehatan** paling mudah (0,975): kosakata sangat khas (BPJS, rujukan, rumah sakit, pasien).
- **Sosial_Bantuan** (0,92–0,94): "bansos", "PKH", "desil", "DTKS" sangat spesifik.
- **Administrasi_Perizinan** terlemah untuk TF-IDF (0,739). Hanya 8 postingan di train dengan kosakata beragam (KTP, MPP, DPMPTSP, Disdukcapil), tetapi naik drastis dengan post-context (0,886).
- **Transportasi_LaluLintas** tetap paling sulit (0,815 setelah post-context). Topik ini tumpang tindih dengan Ketertiban (parkir liar → macet) dan Infrastruktur (jalan rusak → macet), dan postingan "macet" punya ± 50% komentar tanpa label.
- **Infrastruktur** (0,83) sering muncul sebagai label sekunder di postingan Pendidikan (sekolah roboh), sehingga keputusan per komentar sulit.

---

## 5. Keselarasan CV vs Leaderboard & Kepatuhan Aturan

- **CV jujur dan terbukti selaras dengan LB (2 kali):** fold dibagi per postingan, sehingga skor CV mengukur performa pada **postingan baru** seperti di test. Submission1: **CV 0.91934 vs LB 0.91875 (−0,0006)**; Submission2: **CV 0.92437 vs LB 0.92482 (+0,0005)**. Ini bukti kuat untuk Aturan 4 (kesesuaian skor lokal vs leaderboard) dan alasan kita boleh **mengambil keputusan berdasarkan CV**, bukan LB. Std antar fold awalnya ± 0,03 (Submission1) dan turun ke ± 0,011–0,014 pada ensemble v5/v6 (tiap fold hanya ± 20 postingan; fold 1 dan 3 konsisten paling sulit), jadi laporkan CV beserta std-nya. **Pembaruan 26 Okt:** pada semua submisi v5/v6, LB berada di antara nested CV dan CV (mis. L1: nested 0.92843 < LB 0.93074 < CV 0.93476).
- **Tidak ada data eksternal.** Kosakata Caesar decoder **hanya dari train** (opsi memakai teks test sudah dihapus dari notebook). Hasil ablation (E11): skor CV identik dan hanya 0,62% token test yang ter-decode berbeda. Vectorizer TF-IDF di-fit hanya pada fold train. Kamus slang ditulis manual di kode.
- **Jawaban QnA panitia (26 Okt):** kamus per kata aman; post-context boleh; pseudo-labeling dilarang; zip maksimal 100 MB; Colab boleh. Lengkapnya di `Spesifikasi/QnA_Panitia.md`.
- **Post-context: dihapus dari notebook untuk percobaan pertama (keputusan tim 12 Okt).** Teks test **hanya** dipakai untuk inferensi model. Kosakata Caesar decoder dikunci dari train saja. Penjelasan & data eksperimen post-context tetap ada di dokumen ini (§2.3, §8) sebagai bahan diskusi bila nanti ingin dicoba setelah konfirmasi panitia.
- **Kamus slang & kamus bahasa daerah** ditulis manual di kode (aturan normalisasi, bukan dataset). Kamus daerah hanya berisi kata yang **muncul di data train** (E22).
- **Model pre-trained** (IndoBERTweet, IndoBERT-base/large-p1, XLM-RoBERTa-base) diizinkan eksplisit oleh Aturan 3.5 ("fine-tuning Pre-trained Language Models seperti IndoBERT, RoBERTa, dsb."). Yang dipakai hanya bobot publiknya dari HuggingFace, bukan data pre-training-nya. Nama & sumber model dicantumkan di laporan.
- **Tidak ada LLM labeling, hand-labeling, atau LB probing.**
- **Reproducible:** seed tetap, fold deterministik, dan semua artefak (`.joblib`, `.pth`, threshold, OOF) tersimpan di `output_dir`.
- **Run-All:** notebook mencetak log per epoch, skor per fold, skor OOF per model/tahap, dan validasi format submission.

---

## 6. Log Perubahan / Eksperimen (Changelog)

> **Tambahkan baris baru untuk setiap eksperimen tim** (tanggal, perubahan, CV, LB jika di-submit, keputusan).

| ID | Tanggal | Perubahan / Eksperimen | Hasil | Keputusan |
|---|---|---|---|---|
| E0 | 12 Okt 2026 | Audit data: shape, label, ID, missing | Label bersih (2 nilai). Test & sample_sub = **34.687** baris (Overview menyebut 34.791) | Ikuti `sample_submission.csv` + *assert* di notebook |
| E1 | 12 Okt | Cek overlap caption train-test | **0 dari 161** postingan test ada di train | Wajib GroupKFold per postingan |
| E2 | 12 Okt | `StratifiedGroupKFold` sklearn | Fold timpang (salah satu fold ± 12,4 ribu baris) karena grup besar dan sedikit | Ganti dengan **pembagi greedy per topik dominan**: 4.494–4.830 baris dan 19–25 postingan per fold, 0 postingan bocor |
| E3 | 12 Okt | Normalisasi tahap 1 (NFKC, homoglyph, zero-width, huruf bertitik/berspasi, hashtag, leetspeak, elongasi) | Kata kunci kembali terbaca (`ｐａｒｋｉｒ`→parkir, `j4l4n ru54k`→jalan rusak, `B.P.J.S`→bpjs) | Dipakai |
| E4 | 12 Okt | Temuan kata terenkripsi **Caesar/ROT**. Decoder v1: hanya token langka (≤ 2 kemunculan) | Gagal, karena token terenkripsi justru berulang (`dmjq`=udah muncul 39×) | Revisi ke v2 |
| E5 | 12 Okt | Decoder v2: decode bila hasilnya ≥ 5× lebih sering & ≥ 30/15/5 kemunculan (panjang 4/5/≥ 6) | 16,6 ribu jenis token ter-decode; 46,6% komentar mengandung ≥ 1 token terenkripsi; kosakata 46,5k → 31,5k; OOV test 8,6% → 6,5% | Dipakai |
| E6 | 12 Okt | TF-IDF (komentar & caption terpisah) + LR per label | CV **0.8409** (@0.5: 0.7855) | Baseline |
| E7 | 12 Okt | Post-context pada OOF TF-IDF: post-mean α ∈ {0.7, 0.5, 0.3, 0.2, 0.1, 0} vs stacker | α: 0.8660 / 0.8809 / 0.8887 / 0.8924 / **0.8954** / 0.8946. Stacker LR **0.8937**, LightGBM 0.8826 | Post-context dipakai; notebook memilih otomatis A (α) vs B (LR); LightGBM ditolak |
| E8 | 12 Okt | IndoBERTweet di laptop, batch 16 | *RuntimeError: bad allocation* + laptop freeze (commit memory habis; C: penuh) | Batch 8 × accum 4 untuk lokal; training penuh dipindah ke Colab |
| E9 | 12 Okt | IndoBERTweet fold 1, epoch 1 | @best-th **0.9170** (TF-IDF fold sama 0.8099; + post 0.8695) | Transformer = model utama |
| E10 | 12 Okt | Smoke test notebook end-to-end (BERT mini), diulang dengan default final + uji pandas 2.x | 47 sel OK; cleaning & fold identik; TF-IDF reproduksi 0.84090 (0.84092 dengan default final) | Notebook siap di-run |
| E11 | 12 Okt | Ablation: kosakata Caesar dari **train saja** vs train+test | TF-IDF CV 0.8409 vs 0.8409; + post 0.8953 vs 0.8954; 0,62% token test berbeda | Default **train saja** (paling konservatif terhadap aturan) |
| E12 | 12 Okt | **Run Colab penuh** (L4; notebook versi awal: kosakata Caesar train+test, LR stacker 9-label wajib dipakai) | TF-IDF 0.8409 · **IndoBERTweet 0.9214** · blend 0.9219 · final (LR stacker) **0.8958**, std fold 0.029 · 31,8 menit | IndoBERTweet = model utama |
| E13 | 12 Okt | Diagnosis LR stacker yang menurunkan skor (0.9219 → 0.8958) | Koefisien terbesar justru di fitur **label lain** (sampai 3,7) → menghafal pola lintas-topik dari ± 84 postingan train, tidak berlaku di postingan baru. Test "tanpa label" hanya 4,5% (train 12,1%) → terlalu banyak positif | Kandidat B diganti: **hanya 5 fitur label sendiri** (logit p, logit post_mean, std, rank, panjang). Ditambah opsi α = 1,0 (tanpa post-context) agar seleksi tidak pernah lebih buruk dari blend |
| E14 | 12 Okt | Analisis epoch (history Colab) | Macro-F1@best-th tertinggi di **epoch 1** untuk 3 dari 5 fold; val loss naik setelah epoch 2 | Model cepat overfit ke caption train. Coba `epochs = 2` dan `lr = 2e-5`, plus multi-seed / backbone ke-2 |
| E15 | 12 Okt | **Keputusan tim: mode aman** (`use_post_context = False`, `caesar_vocab_use_test = False`). Notebook di-rename ke `ACTION2026_DataMining_LemparKakas_*`; path Colab = gdown → `/content/dataset`, output `/content/output` + zip otomatis | Diverifikasi (smoke test pandas 2 & 3, 0 error). Ekspektasi CV ≈ 0.922 (blend E12, tanpa post-context) | Siap di-run ulang di Colab |
| E16 | 12 Okt | Notebook dirapikan mengikuti gaya template Gemastik (section 1–10, komentar hanya header blok, README singkat). **Kode post-context dan opsi kosakata test dihapus total** → percobaan pertama 100% tanpa wilayah abu-abu: test hanya untuk inferensi | Smoke test pandas 2 & 3: 0 error | Siap di-run di Colab |
| E17 | 12 Okt | **Submission1**: run Colab notebook utama (Restart & run all, L4, ± 35 menit). Kode 100% identik template aman | TF-IDF 0.8409 · IndoBERTweet **0.9179** · blend (TF-IDF 0.15) **0.9193** · per fold 0.859 / 0.926 / 0.905 / 0.942 / 0.931 (std 0.029) · test tanpa label 6,7% (train 12,1%) · **LB publik 0.91875 (rank 6)** | Aman disubmit. IndoBERTweet sedikit di bawah E12 (0.9214) → variasi antar-run ± 0,003, jadi multi-seed layak dicoba |
| E18 | 13 Okt | **Notebook v3** (P0 resume tidak dipakai, keputusan tim): **P1** IndoBERTweet 3 seed (42/7/2026) dirata-rata · **P2** IndoBERT-base-p1 seed 42 · **P3** switch `recipe_p3` (2 epoch, LR 2e-5, LLRD 0,9; default mati) · **P4** threshold = argmax rata-rata Macro-F1 per fold + metrik *nested-threshold CV* · 3 kandidat ensemble (S1/S2/S3) + file submisi masing-masing · 2 zip (light tanpa `.pth`, full) | Smoke test (BERT mini, jalur LLRD aktif) di pandas 3.0 & 2.3: 0 error, eksekusi berurutan 1–23, hasil identik | Siap di-run di Colab (± 2 jam 15 menit, L4) |
| E19 | 13 Okt | **Submission2**: run Colab notebook v3 (L4, recipe Submission1, ± 2 jam 15 menit). Kode 100% identik template, eksekusi 1–23, 0 error | Single model: IndoBERTweet s42 **0.9190**, s7 0.9156, s2026 0.9143, **IndoBERT-p1 0.9193** (terbaik tunggal); rata-rata 3 seed IndoBERTweet **0.9207** · Kandidat: **S1 0.91983** (nested 0.8981) · **S2 0.92047** (nested 0.9060) · **S3 0.92437** (nested 0.9084, std fold **0.0153**, bobot TF-IDF/IndoBERTweet/IndoBERT-p1 = 0.2/0.4/0.4) · **LB publik 0.92482 (rank 10)** | **Submit S3** (`submission_file.csv`). Gain vs Submission1: +0,0051 CV, std fold turun dari 0,029 ke 0,015 |
| E20 | 13 Okt | Analisis lanjutan Submission2 | Per topik S3 vs Submission1: Transportasi **+0,029**, Ketertiban **+0,015**, Keamanan +0,008, Administrasi −0,006, Infrastruktur −0,002. Nested-threshold CV ± 0,016 di bawah CV (urutan S3 > S2 > S1 tetap sama; nested = batas bawah pesimis karena threshold dipilih dari ± 84 postingan saja). OOF S3 "tanpa label" 3,7% vs asli 12,1% → test 4,4% konsisten dengan OOF. Kesalahan tersisa: komentar bahasa daerah (Jawa: `dalan` = jalan; Sunda: `poek`, `saha`) dan komentar tidak relevan di postingan bertopik kuat | Ide berikutnya: kamus bahasa daerah (P7), seed tambahan IndoBERT-p1, resep P3 |
| E21 | 13 Okt | **Eksperimen offline (CPU, tanpa training ulang)** pada OOF Submission2: variasi bobot blend, bobot per label, stacking | S3 (bobot dicari 0.2/0.4/0.4): CV **0.92437** / nested 0.9084 · rata-rata sama 5 run: CV 0.92406 / nested **0.9138** · TF-IDF 0.2 + IndoBERTweet 0.5 + IndoBERT-p1 0.3: CV **0.92433** / nested **0.9142** · tanpa TF-IDF: CV 0.92237 / nested 0.9077 · **bobot per label**: CV in-sample 0.9271 tetapi nested penuh **0.9020** (overfit) · **LR stacking** own-label 0.8957, all-label 0.9074 (lebih buruk) | Bobot per label & stacking **ditolak**. Bobot sederhana / lebih rata **setara di CV tetapi jauh lebih tahan di nested CV**, jadi pemilihan bobot berikutnya memakai kriteria robust (§7) |
| E22 | 13 Okt | **Kamus bahasa daerah (T4)**: daftar kata Jawa & Sunda ditulis manual, lalu **hanya dipertahankan kata yang muncul ≥ 3× di train** (64 kata; `abdi` & `budak` dibuang karena ambigu di bahasa Indonesia) | Kata terbanyak: `teu` 167×, `kitu` 167×, `wae` 134×, `wong` 105×, `sing` 92×, `dalan` 50× · mengubah 5,7% komentar · **TF-IDF CV 0.8409 → 0.8417 (+0,0008)** | Dijadikan switch `regional_slang` (default mati agar resume-light tetap valid) |
| E23 | 13 Okt | **Notebook v4**: T1 pemilihan bobot robust (grid 0.1, shortlist 30, skor = rata-rata CV & nested CV) + kandidat S3/S4/S5 · T2 `FacebookAI/xlm-roberta-base` · T3 `indobenchmark/indobert-large-p1` (LR 1.5e-5) · T4 switch `regional_slang` · T5 `epochs`/`lr` per run · resume-light (`RESUME_ZIP_ID`) + pengaman `cleaning_signature.txt` · `.gitignore` (Data, zip, pth) | Smoke test (model mini: BERT, IndoBERT-p1, XLM-R; override epochs & lr per run): **fresh** 0 error, eksekusi 1–23 · **resume** 25 fold dimuat dari cache, 0 dilatih ulang, skor identik · **pengaman cleaning** menolak resume saat `regional_slang = True` · hasil identik di pandas 3.0 & 2.3 · nama file cache Submission2 cocok dengan tag v4 | Siap di-run di Colab |
| E24 | 14 Okt | **Submission3**: run Colab notebook v4, **A100 80 GB**, mode resume-light (TF-IDF + 4 run lama dimuat dari cache zip Submission2, signature cleaning cocok `83bea859…`), 0 error | Model baru: **XLM-R-base 0.9143** (17,4 menit; lemah di Ketertiban 0.875, token ± 16% lebih panjang, 6,5% terpotong) · **IndoBERT-large-p1 0.9278** (33,2 menit; **model tunggal terbaik**, tidak ada fold yang collapse, epoch terbaik umumnya 1–2) · Kandidat: S3 **0.92433** (nested 0.91424) · **S4 0.93129** (nested **0.92642**, robust 0.92886, std fold 0.0136) · S5 0.92771 (nested 0.91935, **LB 0.92502**, selisih −0,0027) · Per topik S4 vs S3: Administrasi **+0,021**, Keamanan **+0,014**, Infrastruktur **+0,012**, Transportasi +0,009, Sosial −0,002 · **LB publik 0.92732 (rank 8)**, selisih CV–LB −0,0040 | **Submit S4** (`submission_file.csv`). Gain vs Submission2: CV 0.92437 → 0.93129 (**+0,007**), nested 0.9084 → 0.92642 (**+0,018**). Bobot IndoBERTweet = 0 (digantikan IndoBERT-large) |
| E25 | 14 Okt | **Analisis selisih CV–LB Submission3** (CPU, OOF light zip + `transformer_history.csv`) | **S5 LB 0.92502** → urutan LB = urutan CV (S4 > S5 > Submission2), jadi CV masih valid untuk memilih. Selisih CV–LB makin negatif seiring bobot IndoBERT-large (S5 −0,0027, S4 −0,0040). Penyebab terukur: **epoch terbaik dipilih per fold dari skor fold validasi itu sendiri** → OOF terlalu optimis: IndoBERT-large **+0,0022**, XLM-R +0,0010, model base +0,0003 – 0,0012. Rata-rata antar fold, epoch tetap terbaik = **epoch 1** (IndoBERTweet, IndoBERT-p1, IndoBERT-large) dan epoch 2 (XLM-R) | Ganti ke **epoch tetap & selalu epoch terakhir** (v5) |
| E26 | 14 Okt | **Uji aturan pemilihan bobot secara nested penuh** (bobot + threshold dipilih tanpa fold luar; 5 grup, 1.001 kombinasi) | argmax CV **0.91836** · robust v4 **0.91530** (terburuk; per fold memilih bobot ekstrem IndoBERT-large 0.5–0.7) · rata-rata top-10 / top-30 0.91902 / 0.91685 · **near-tie + entropi maksimum**: toleransi 0,001 → 0.91936, 0,002 → 0.92329, **0,003 → 0.92356**, ≥ 0,004 → 0.92300 · bobot rata per grup tanpa pencarian **0.92300** · *smoothing* kurva threshold (jendela 3–11): perubahan nested acak ± 0,0007 | **Pencarian bobot tidak memberi gain jujur**; banyak kombinasi seri (selisih < 0,001) dan argmax memilih yang ekstrem. Dipakai: **bobot paling rata di antara kombinasi yang hampir seri (toleransi 0,003)** = S6. Smoothing threshold **ditolak** |
| E27 | 14 Okt (run ± 15 Okt) | **Notebook v5** (hasil run pertama: S6 CV 0.93188, threshold-nested 0.92179, std 0.0111; output tidak tersimpan, tidak pernah disubmit). U1 epoch tetap 2 + epoch terakhir · U2 kandidat S6 (near-tie 0,003 + entropi maksimum) sebagai final, S4 (aturan v4) & S5 (rata per run) sebagai pembanding · U3 IndoBERT-large 3 seed · U4 `FacebookAI/xlm-roberta-large` (LR 1e-5) · U5 IndoBERT-p1 2 seed, IndoBERTweet 1 seed · U6 `regional_slang = True` · U7 hapus `submission_*.csv` lama sebelum menulis · zip full opsional (`save_full_zip`) · LLRD & `recipe_p3` dihapus | Smoke test (model mini: BERT, IndoBERT-p1 2 seed, XLM-R 2 epoch; kamus daerah aktif): **fresh** 0 error, eksekusi 1–23, kandidat S4/S5/S6 + `submission_file.csv` = S6, file submisi lama terhapus · **resume** 25 fold dimuat dari cache, 0 dilatih ulang, skor identik, zip full tidak dibuat saat `save_full_zip = False` · TF-IDF dengan kamus daerah 0.84159 (tanpa: 0.84092) | Siap di-run di Colab (**mode Full**, cache v4 tidak bisa dipakai) |
| E28 | 26 Okt | **Audit status**: entri Kaggle terakhir (0.92502) ternyata S5 v4, bukan v5. Notebook root = v5, `Result/Submission3/` = v4 (di-commit bersamaan "Third Try"). Zip light v5 tidak tersimpan; zip yang ada di Drive adalah Submission2 (ditolak pengaman signature, sesuai desain) | Run v5 harus diulang dari nol | Run ulang v5 + backup otomatis ke Drive |
| E29 | 26 Okt | **Run ulang v5** (Colab A100, ± 2 jam 40 menit, kode identik) → `Result/Submission5/` | Grup: TF-IDF 0.8416 · IndoBERTweet 0.9193 · IndoBERT-p1 0.9232 · XLM-R-base 0.9190 · IndoBERT-large 0.9310 · XLM-R-large 0.9300. S4 0.93390 / 0.92954 · S5 0.93213 / 0.92391 · **S6 0.93137 / 0.92060** (std 0.0144). **LB: S6 0.92835, S4 0.92854** (entri 5–6). Zip light 75 MB; 40 `.pth` disalin ke Drive | Reprodusibilitas terkonfirmasi (vs E27: model ± 0,003, ensemble ± 0,0005). Bobot S6 berubah antar-run |
| E30 | 26 Okt | **QnA panitia** (8 jawaban, `Spesifikasi/QnA_Panitia.md`) | Kamus per kata aman; augmentasi model lokal di train boleh; satu notebook; **zip ≤ 100 MB**; Colab boleh; 15 halaman termasuk sampul/pustaka/lampiran; **post-context boleh**; **pseudo-label dilarang** | `.pth` tidak masuk zip (tautan Drive di README) |
| E31 | 26 Okt | **Post-smoothing nested** (`cell_9_5`) pada ensemble 8 run dan 10 run | 8 run: baseline **0.9206** vs global α 0.9188 / per-label 0.9204. 10 run: baseline **0.9245** vs 0.9230 / 0.9196. α tidak stabil antar fold | **Ditolak** (walau diizinkan panitia) |
| E32 | 26 Okt | **XLM-R-large seed 7 & 2026** (resume, A100 ± 1 jam) → cache 10 run | XLM-R-large 3 seed 0.9325 (vs 0.9300). S5 0.93333 / 0.92740 · S6 0.93188 / 0.92446 · S4 0.93468 / 0.93006 (bobot S4 ≈ hanya model large) | Multi-seed model large membantu (nested +0,0035–0,004) |
| E33 | 26 Okt | **Ablasi** (`cell_9_6`, resume 8 run): backbone (aturan S5) & tahap cleaning (TF-IDF) | Tanpa IndoBERT-large −0,0017, tanpa XLM-R-large −0,0009, tanpa model base ± 0,0004, tanpa TF-IDF −0,0006. Cleaning (TF-IDF): minimal 0.7714 → + normalisasi tahap 1 **0.8444 (+0,073)** → + Caesar 0.8427 → + slang 0.8409 → + daerah 0.8416 | Model base tidak diperlukan. Decoder & slang tidak membantu TF-IDF (manfaatnya untuk transformer, belum diukur) |
| E34 | 26 Okt | **Kandidat bobot tetap** (`cell_9_7`, cache 10 run) → `Result/Submission7/` | **L1 (TF-IDF 0.2 + rata 6 run large): CV 0.93476, nested 0.92843, std 0.0121, LB 0.93074** (entri 7, terbaik). L2 0.93479 / 0.92843 · S5_10 0.93333 / 0.92740 · L3 0.93427 / 0.92736 · G 0.93150 / 0.92507 · S5_8 0.93213 / 0.92391 | **L1 = konfigurasi final** (v6): nested & LB tertinggi, lebih sederhana, run lebih cepat |
| E35 | 26 Okt | **Pseudo-labeling**: sel disiapkan (`Abu-Abu/cell_9_8_pseudo_label.py`), ditanyakan ke panitia | QnA no. 8: **dilarang** | Tidak pernah dijalankan |
| E36 | 27 Okt | **Notebook v6**: `transformer_runs` = IndoBERT-large ×3 + XLM-R-large ×3, `final_candidate = "S5"` (= L1), sel 0 mount Drive, sel 10.3 backup & 10.4 salin `.pth` ke Drive → `Result/Submission8/` | **S5 CV 0.93477, nested 0.92774**; S4 0.9354 / 0.92932; S6 0.93472 / 0.92857. **LB 0.93052** (entri 8). Sel 10.3 masih menulis ke folder lama `ACTION2026_final_backup` | Reproduksi L1 terkonfirmasi (vs E34: CV +0,00001) |
| E37 | 26–27 Okt | **Refit 100% train** (`cell_9_9`) dan **Asymmetric Loss** (`cell_9_10`, γ− 4, γ+ 0, clip 0,05; diverifikasi = BCE saat γ = clip = 0). `RESUME_ZIP_ID` gagal → 10 run dilatih ulang penuh (replikasi L1 ketiga: CV 0.93549, nested 0.93034) → `Result/Submission9/` | **ASL**: model tunggal 0.92370 vs BCE 0.93051 (−0,0068), nested −0,0063, membaik 1/5 fold. **Refit**: FULL100 mengubah 0,37% sel, kalibrasi stabil; **LB FULL100 0.93245 vs L1_fold 0.93019 (+0,0023)** (entri 9–10) | ASL **ditolak**. Refit **dipakai** (≥ ambang +0,002 vs pasangan 5-fold dari run yang sama; variasi LB antar-run 5-fold hanya ± 0,0005) |
| E38 | 27 Okt | **Notebook v7 (final)**: v6 + section 9.2 Full-Data Refit (`submission_file.csv` = FULL100, threshold dari OOF S5; `submission_S5.csv` = 5-fold), 10.2 menyimpan `test_prob_fold.npy` dan `final_submission`, backup ke `ACTION2026_v7_backup`. Diuji end-to-end (39 sel, data sintetis + model mini): `submission_file` = prediksi refit, 36 `.pth`, zip light tanpa `.pth` | Lolos | Siap run |
| E39 | 27 Okt | **Run final v7** (Colab A100, ± 3 jam 20 menit) → `Result/Submission11/` | **S5 CV 0.93418, nested 0.92572**, per fold 0.914 / 0.939 / 0.917 / 0.943 / 0.938; S4 0.9345; S6 0.93389. Refit mengubah 0,34% sel; baris tanpa label 4,5% → 4,9%. **LB: refit 0.93202, 5-fold 0.93029** (refit +0,0017; replikasi kedua) | **Notebook final yang dikumpulkan.** Select Kaggle: refit + 5-fold v7 |
| E40 | 27 Okt | **Eksperimen terakhir: IndoBERT-large-p2 sebagai backbone ketiga** (`cell_9_11_p2`, resume dari cache v7 + 1 seed p2; bobot rata per backbone, tanpa pencarian bobot). Aturan ditetapkan sebelum hasil: nested ≥ +0,003 dan membaik ≥ 4/5 fold | p2 tunggal 0.9271 / nested 0.9236 (vs p1 s42 0.9229 / 0.9159). L1 0.93418 / 0.92572 → L1 + p2 0.93404 / 0.92830 (nested +0,0026, membaik 2/5 fold) | **Tidak lolos.** p2 kuat sendirian, tetapi informasinya tumpang tindih dengan ensemble (ensemble jenuh). v7 tetap final; eksperimen ditutup |

---

## 7. Rencana Pengembangan (100% non-abu-abu)

> Tahap 3 (§7.0–7.5) sudah dijalankan sebagai Submission3. Rencana yang aktif sekarang: **Tahap 4 (§7.6)**.

### 7.0 Posisi & target
- Submission2: **CV 0.92437 → LB 0.92482, rank 10**. Butuh **+0,003** untuk masuk 5 besar, **+0,004** untuk rank 2–3, **+0,008** untuk rank 1.
- CV terbukti selaras dengan LB dua kali (−0,0006 dan +0,0005). Keputusan tetap diambil dari **CV**, dan *nested-threshold CV* dipakai sebagai indikator ketahanan untuk LB **private** (70% data).
- **Batas aman (tetap):** test hanya untuk inferensi. Tidak ada post-context, pseudo-label, kosakata dari test, data eksternal, LLM, atau memilih model dari LB.

### 7.1 Status rencana tahap 2
| ID | Status | Hasil |
|---|---|---|
| P0 | Tidak dipakai (hanya tag unik per seed) | – |
| P1 Multi-seed IndoBERTweet | ✅ Submission2 | Rata-rata 3 seed 0.9207 vs seed terbaik 0.9190; std fold turun drastis |
| P2 Backbone kedua (IndoBERT-p1) | ✅ Submission2 | **Model tunggal terbaik (0.9193)**; blend +0,004 |
| P4 Threshold rata-rata per fold | ✅ Submission2 | Dipakai |
| P3 Resep 2 epoch / LLRD | Siap (switch), belum dijalankan | – |
| P5–P7 | Belum | – |

### 7.2 Pelajaran dari eksperimen offline (E21)
1. **Menambah backbone berbeda jauh lebih berguna daripada menambah seed.** IndoBERT-p1 memberi +0,004, sedangkan 3 seed hanya +0,0006 di level blend (walau menstabilkan fold).
2. **Jangan menambah parameter ensemble.** Bobot per label dan stacking terbukti overfit (nested turun ke 0,902 / 0,896).
3. **Bobot sederhana lebih tahan.** Bobot hasil pencarian (0.2/0.4/0.4) dan bobot yang lebih rata (mis. 0.2/0.5/0.3 atau rata-rata semua run) **setara di CV** (selisih ≤ 0,0005), tetapi **nested CV-nya 0,005 lebih tinggi**. Untuk LB private, pilih bobot yang tahan.
4. TF-IDF tetap berguna (tanpa TF-IDF: −0,002 CV).

### 7.3 Daftar pengembangan (urut prioritas)

| ID | Pengembangan | Detail | Estimasi gain | Biaya (L4) | Retrain model lama? |
|---|---|---|---|---|---|
| **T1** | **Pemilihan bobot yang robust** | Kriteria pilih kandidat = rata-rata (CV + nested-threshold CV); tambah kandidat "bobot rata" (TF-IDF 0.2 + rata-rata semua run Transformer); grid bobot dibuat kasar (step 0.1) | CV ± 0, **nested +0,005** (stabilitas private LB) | ± 2 menit | Tidak |
| **T2** | **Backbone ke-3: `FacebookAI/xlm-roberta-base`** | Pre-training CC-100 mencakup **bahasa Jawa & Sunda**, langsung menyasar sumber kesalahan tersisa (E20: `dalan`, `poek`, `saha`). Tokenizer SentencePiece → keragaman tinggi | +0,002 – 0,006 | ± 40 menit | Tidak |
| **T3** | **`indobenchmark/indobert-large-p1`** (1 seed) | IndoBERT-p1 base adalah model tunggal terbaik; versi large biasanya lebih kuat. Batch 16 × accum 2, fp16 (L4 24 GB cukup) | +0,003 – 0,008 | ± 95–100 menit | Tidak |
| **T4** | **Kamus bahasa daerah & slang (P7)** | Tambah entri Jawa/Sunda umum ke `SLANG` (mis. `dalan`→jalan, `ora`→tidak, `opo`→apa, `piye`→bagaimana, `wis`→sudah, `saha`→siapa, `teu`/`henteu`→tidak, `naon`→apa, `kumaha`→bagaimana, `poek`→gelap). Kamus ditulis manual (bukan data eksternal). Ablation cepat via TF-IDF dulu | +0,000 – 0,003 | 5 menit cek + retrain semua | **Ya** (input berubah) |
| **T5** | **Resep per backbone** | IndoBERTweet `epochs = 2` (puncak di epoch 1–2), IndoBERT `epochs = 3–4` (masih naik di epoch 3). Butuh parameter epoch per run | +0,001 – 0,003 | Sama | Ya (untuk run yang diubah) |
| **T6** | **Seed tambahan IndoBERT-p1** (2 seed) | Model tunggal terbaik, baru 1 seed | +0,001 – 0,003 | ± 65 menit | Tidak |

**Ditolak (dengan bukti):** bobot per label, stacking LR (E21), post-context / pseudo-label / kosakata test (abu-abu, §8).

### 7.4 Strategi komputasi
- **Tanpa resume**, setiap run notebook melatih ulang semua model. Konfigurasi T2 + T3 di atas 4 run lama ≈ **4,5 jam** di L4.
- **Opsi hemat ("resume-light", mirip P0 tapi ringan):** upload isi `ACTION2026_DataMining_LemparKakas_output_light.zip` Submission2 (± 60 MB, berisi OOF/test `.npy` semua run) ke `/content/output` + `CFG.resume = True`. Run lama dilewati, **hanya model baru yang dilatih** (T2 + T3 ≈ 2,3 jam). Syarat: cleaning tidak berubah (jadi T4 tidak bisa digabung).
- **Notebook final pengumpulan** tetap satu kali *Restart & run all* dari nol di akhir (log training lengkap). Bisa memakai GPU A100 agar ± 2× lebih cepat.
- Keputusan pakai resume-light atau full retrain ada di tim.

### 7.5 Jadwal usulan
| Hari | Isi | Submisi |
|---|---|---|
| 14 Okt | T1 + T2 (XLM-R) + T3 (IndoBERT-large) | **Submission3**: kandidat terbaik menurut kriteria robust T1 |
| 15 Okt | T4 (cek TF-IDF dulu) + T5, full retrain bila T4 terbukti membantu | Submission4 bila CV naik ≥ 0,002 |
| 16 Okt dst. | T6 / sisa ide, mulai menulis Technical Report | – |
| Akhir lomba | Run final bersih + pilih 2 submisi final: (a) CV tertinggi, (b) nested CV tertinggi | – |

**Aturan submit:** CV naik ≥ +0,002, **atau** CV setara (± 0,001) dengan nested CV naik ≥ +0,003.

### 7.6 Rencana Tahap 4 (Notebook v5, diimplementasi 14 Okt)

**Posisi:** Submission3 LB 0.92732, rank 8. Rank 1–4 sekarang 0.93278 / 0.93223 / 0.93186 / 0.93076, jadi butuh **+0,0035 – 0,0055**.

**Pelajaran Submission3 (E25–E26):**
1. CV masih bisa dipakai untuk **mengurutkan** kandidat (S4 > S5 > Submission2 di CV dan LB), tetapi angka absolutnya kini **optimis ± 0,003 – 0,004** karena (a) epoch terbaik dipilih dari fold validasi, (b) bobot blend dicari di OOF yang sama.
2. Model besar (IndoBERT-large) adalah sumber gain terbesar (+0,0085 dari model base terbaik), tapi paling labil antar epoch → butuh beberapa seed.
3. Bobot blend yang **rata** sama bagusnya dengan bobot hasil pencarian bila diukur jujur, dan jauh lebih aman.

| ID | Perubahan | Alasan / bukti | Efek yang diharapkan |
|---|---|---|---|
| **U1** | **2 epoch, selalu pakai epoch terakhir** (tanpa memilih epoch dari data validasi) | E25: pemilihan epoch per fold membuat OOF optimis (large +0,0022). Rata-rata fold, puncak ada di epoch 1–2 | CV jujur (angka CV akan **turun** walau model tidak memburuk), training ± 1/3 lebih cepat |
| **U2** | **Bobot S6**: kombinasi paling rata di antara kombinasi yang CV-nya ≤ 0,003 di bawah terbaik | E26: nested penuh 0.92356 vs aturan v4 0.91530 | Bobot stabil untuk LB private (70%) |
| **U3** | **IndoBERT-large 3 seed** (42/7/2026) | Model tunggal terbaik (0.9278), labil antar epoch | Variance turun, + 0,002 – 0,004 |
| **U4** | **`FacebookAI/xlm-roberta-large`** (LR 1e-5) | Backbone multibahasa besar; pre-training CC-100 termasuk Jawa & Sunda. XLM-R-base sudah memberi keragaman (bobot 0.3 di S4) | + 0,001 – 0,004 |
| **U5** | IndoBERT-p1 **2 seed**, IndoBERTweet **1 seed** | IndoBERTweet berbobot 0 di S4; p1 kuat dan murah | Waktu dipindah ke model yang lebih berguna |
| **U6** | **Kamus bahasa daerah aktif** | E22: TF-IDF +0,0008; v5 memang wajib full retrain | + 0,000 – 0,002 |
| **U7** | Hapus `submission_*.csv` lama, zip full opsional | Folder Submission3 berisi file S1/S2 sisa resume; zip full v5 ± 20 GB | Rapi & hemat waktu |

**Ditolak (dengan bukti):** smoothing threshold (E26), aturan bobot robust v4 & argmax (E26), bobot per label & stacking (E21).

**Komputasi (Colab A100, mode Full):** IndoBERTweet ± 11 menit · IndoBERT-p1 ± 11 menit × 2 · XLM-R-base ± 12 menit · IndoBERT-large ± 23 menit × 3 · XLM-R-large ± 27 menit · TF-IDF, pencarian bobot & overhead ± 15 menit → **± 2 jam 40 menit** (L4 ± 5,5 jam). Versi hemat: hapus `xlm-roberta-large` dan IndoBERT-large seed 2026 → ± 1 jam 50 menit.

**Cara membaca hasil v5:** jangan bandingkan CV v5 dengan CV v4 secara langsung (v5 tidak lagi memakai epoch terbaik per fold, jadi CV-nya lebih jujur dan lebih rendah). Pembanding yang adil: **nested-threshold CV** dan LB.

| Hari | Isi | Submisi |
|---|---|---|
| 15 Okt | Run v5 mode Full (A100) | **Submission4 = S6** (`submission_file.csv`) + S4 sebagai pembanding |
| 16–20 Okt | Tergantung hasil: seed tambahan untuk model terbaik, atau XLM-R-large 2 seed bila kuat | Maks. 3 per hari |
| 21–26 Okt | Technical Report, run final bersih (*Restart & run all*, `save_full_zip = True`) | Pilih 2 final: S6 run final + kandidat nested terbaik |

---

### 7.7 Tahap 5 (26–29 Okt): konfigurasi final & penutupan

**Posisi 26 Okt malam:** LB terbaik 0.93074 (L1, rank ± 30). Top-3 ± 0,944, peringkat 8 ± 0,9366. LB sudah naik jauh sejak snapshot 14 Okt.

**Pelajaran E29–E35:**
1. **Model large menentukan**, model base tidak menambah skor ensemble (E33).
2. **Bobot tetap (rata) lebih jujur dan setara/lebih baik** daripada bobot hasil pencarian; bobot S6 bahkan berubah antar-run (E29, E34).
3. **Multi-seed model large membantu** (E32).
4. **Post-context tidak membantu model kuat** (E31) dan **pseudo-label dilarang** (E35).

**Keputusan:** konfigurasi final = **L1** (notebook v6). Eksperimen tersisa hanya E37 (refit & ASL) dengan aturan ketat. Setelah itu fokus ke Technical Report (40%).

**Pembaruan 27 Okt (E36–E39):** ASL ditolak; full-data refit lolos (+0,0023 LB vs pasangan 5-fold dari run yang sama). Konfigurasi final = **L1 + full-data refit (notebook v7)**, run final selesai 27 Okt malam. Empat replikasi L1 5-fold independen: CV 0.93418–0.93549, nested 0.92572–0.93034, LB 0.93019–0.93074. **Eksperimen ditutup**; sisa waktu untuk laporan dan berkas.

**Alokasi submit:** Selasa = run final v6 + 2 varian E37; Rabu = run final ulang bila E37 lolos; Kamis = 1–2 slot cadangan untuk verifikasi file yang dikumpulkan. **Aturan:** CV/nested untuk memilih, LB hanya untuk konfirmasi (noise LB ± 0,002–0,003 karena public LB hanya sebagian dari 161 postingan).

---

## 8. Penjelasan Dua Wilayah Abu-Abu (untuk dinilai tim)

> **Pembaruan 26 Okt:** kedua wilayah abu-abu sudah tuntas. #1 dinetralkan sejak E11 (kosakata Caesar hanya dari train). #2 (post-context) **diizinkan panitia** (QnA no. 7) tetapi **tidak dipakai** karena tidak menaikkan skor (E31). Pseudo-labeling **dilarang panitia** (QnA no. 8).

### 8.0 Jawaban singkat: apakah data test dipakai untuk melatih model?

**Tidak.** Tidak ada satu pun bobot model (TF-IDF, Logistic Regression, IndoBERTweet, stacker) yang dilatih memakai baris test, dan label test memang tidak ada. Rinciannya:

| Komponen | Di-fit / dilatih pakai | Peran test.csv |
|---|---|---|
| Vectorizer TF-IDF | Teks fold-train saja | Hanya di-*transform* (inferensi) |
| Logistic Regression TF-IDF | Fold-train + label train | Hanya diprediksi |
| IndoBERTweet | Fold-train + label train | Hanya diprediksi |
| Bobot blend, α, stacker, threshold | OOF train + label train | Hanya diterapkan |
| **Kosakata Caesar decoder** (abu-abu #1) | Default: **teks train saja**. Opsional: + teks test | Hanya **dihitung frekuensi katanya**, bila opsi dinyalakan |
| **Post-context** (abu-abu #2) | Parameter (α / stacker) dari OOF train | Rata-rata **prediksi** model atas komentar test di postingan yang sama |

### 8.1 Abu-abu #1: kosakata untuk Caesar decoder

**Masalahnya:** dataset berisi kata yang dienkripsi geser-huruf, misalnya `dmjq` (= "udah", setiap huruf digeser 9) atau `zrarzonx` (= "menembak", digeser 13). Tanpa dikembalikan, kata kunci topik tidak terbaca model.

**Cara kerjanya:**
1. Hitung frekuensi setiap kata di korpus. Ini cuma "kamus frekuensi", tanpa label dan tanpa training.
2. Untuk kata yang jarang muncul, coba 25 kemungkinan pergeseran huruf.
3. Kalau salah satu hasilnya adalah kata yang **jauh lebih sering** (≥ 5× dan ≥ 30/15/5 kemunculan), ganti dengan kata itu.

Contoh (hitungan di korpus train+test): `dmjq` muncul 39×. Geser −9 menjadi `udah`, yang muncul 1.781× (45× lebih sering), maka `dmjq` → `udah`.

**Kenapa abu-abu:** pada versi awal (yang dipakai di run Colab E12), kamus frekuensinya dihitung dari teks **train + test**. Tidak ada label maupun training yang terlibat, tetapi teks test tetap ikut "dibaca".

**Status sekarang:** notebook hanya membangun kosakata dari **train** (opsi teks test dihapus). Ablation E11 menunjukkan skor CV **identik** (0.8409 vs 0.8409), dan hanya 0,62% token test yang ter-decode berbeda. → **Abu-abu #1 sudah dinetralkan tanpa kehilangan skor.**

### 8.2 Abu-abu #2: post-context (agregasi prediksi per postingan)

**Ide dasarnya:** label mengikuti topik postingan (median 93% komentar satu postingan berlabel sama). Komentar pendek seperti "hadeuh" sulit ditebak sendirian, tetapi kalau ratusan komentar lain di postingan yang sama diprediksi "Keamanan", komentar ini kemungkinan besar juga "Keamanan".

**Cara kerjanya (saat prediksi test):**
1. Model yang **sudah selesai dilatih** memprediksi semua komentar test: probabilitas per label `p`.
2. Untuk setiap postingan (caption yang sama), hitung rata-rata `p` semua komentarnya: `mean_postingan`.
3. Gabungkan: `p_final = α·p + (1−α)·mean_postingan`. Nilai α (atau koefisien stacker) **dipelajari dari OOF train**, bukan dari test.

Contoh angka (ilustrasi, label Keamanan):

| Komentar di postingan X | p (model) | mean postingan | p_final (α = 0,5) |
|---|---|---|---|
| "begalnya harus dihukum berat" | 0,95 | 0,80 | 0,875 |
| "hadeuh" | 0,30 | 0,80 | 0,550 → naik melewati threshold |
| "cilok kecap..." | 0,05 | 0,80 | 0,425 → bisa ikut terseret jadi positif ❗ |

Baris terakhir menunjukkan sisi negatifnya: komentar yang jelas tidak relevan bisa ikut "terseret" topik postingan. Pada model yang sudah akurat per komentar (IndoBERTweet), kerugian seperti ini bisa lebih besar daripada keuntungannya. Itulah sebabnya α dipilih lewat OOF dan α = 1,0 (tanpa post-context) ikut dibandingkan.

**Kenapa ini BUKAN pseudo-labeling:** pseudo-labeling artinya prediksi test diperlakukan sebagai label, lalu model **dilatih ulang** dengannya. Di sini tidak ada pelatihan ulang dan tidak ada label tebakan yang disimpan sebagai target. Yang terjadi hanya penghitungan rata-rata atas output model.

**Kenapa tetap abu-abu:** prediksi satu baris test ikut dipengaruhi **input baris test lain** (inferensi transduktif). Aturan tidak membahas hal ini secara eksplisit, sehingga ada risiko panitia menilainya sebagai "memanfaatkan data uji".

**Status & data:**
- Untuk TF-IDF, manfaatnya besar (+0,055).
- Untuk IndoBERTweet, versi stacker awal justru **merugikan** (−0,026, E13).
- Versi baru memilih otomatis dan bisa jatuh ke α = 1,0 (= tanpa post-context). Kalau itu yang terjadi, **abu-abu #2 hilang dengan sendirinya**.
- Kalau post-context ternyata masih menambah skor secara berarti (misalnya > +0,005), putuskan bersama tim. Pilihannya: tanya panitia lewat jalur privat, atau tetap tidak dipakai seperti notebook sekarang agar 100% aman.

### 8.3 Bahan diskusi tim

| Opsi | Risiko aturan | Skor (perkiraan dari data yang ada) |
|---|---|---|
| Kosakata train saja + **tanpa** post-context | Paling aman (sepenuhnya induktif) | CV ≈ 0.9219 (blend run E12) |
| Kosakata train saja + post-context (bila terpilih) | Abu-abu #2, perlu konfirmasi panitia | ≥ 0.9219 (tunggu tabel sel 10.2) |
| Kosakata train+test + post-context (= run E12) | Abu-abu #1 & #2 | 0.8958 dengan stacker lama ❌ |
