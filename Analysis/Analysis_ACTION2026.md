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

**Kesimpulan dari run Colab:**
1. **IndoBERTweet adalah model utama**: CV 0.9214 vs TF-IDF 0.8409 (+0,08). Topik yang paling terbantu justru yang tadinya terlemah: Transportasi +0,158, Administrasi +0,154, Keamanan +0,084.
2. **TF-IDF hampir tidak menambah apa-apa** di blend (bobot 0,05, +0,0005). Model ini tetap dipertahankan sebagai baseline dan pembanding di laporan.
3. **LR stacker versi awal merusak skor** (0.9219 → 0.8958) karena overfit ke pola lintas-topik postingan train (E13). Notebook terbaru sudah memperbaikinya: stacker hanya memakai fitur label sendiri, dan ada pilihan "tanpa post-context" yang otomatis terpilih bila post-context tidak membantu.
4. **Submission1 (notebook aman, tanpa post-context): CV 0.9193 → LB 0.91875, rank 6.** CV dan LB hampir identik, sehingga skema validasi terbukti bisa dipercaya untuk memilih eksperimen berikutnya (§7).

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
| **IndoBERTweet-base** (`indolem/indobertweet-base-uncased`) | ✅ Model 2 (utama) | Domain pre-training (tweet Indonesia) paling dekat dengan komentar media sosial. Uncased cocok karena teks sudah di-lowercase. Ukuran base muat di T4 dan cukup cepat untuk Run-All |
| IndoBERT-base-p1 (`indobenchmark/indobert-base-p1`) | ⚪ Opsional (backbone ke-2) | Pre-training Indo4B yang lebih formal, berguna untuk keragaman ensemble. Tambahkan ke `CFG.transformer_models` jika waktu GPU cukup |
| IndoBERT-large / XLM-R-large | ⚪ Opsional | Sekitar 3× lebih lambat, sedangkan train hanya 105 postingan, sehingga risiko overfit ke caption tinggi. Coba hanya bila base sudah stabil |
| LLM zero/few-shot (GPT, Claude, Gemini, dll.) untuk melabeli test | ⛔ **Dilarang** | Aturan 3.1 |
| Pseudo-labeling test | ⛔ Tidak dipakai | Aturan 3.3. Post-context **bukan** pseudo-label karena tidak ada pelatihan ulang memakai label tebakan |
| K-Fold acak | ⛔ | Bocor topik postingan sehingga CV terlalu optimis dan tidak selaras dengan LB (berisiko sanksi Aturan 4) |

### 2.3 Post-Context: kapan membantu dan kapan tidak

Prediksi per komentar itu "berisik": komentar seperti "cilok kecap..." atau "hadeuh" tidak menyebut topik. Karena label mengikuti topik postingan, **rata-rata prediksi semua komentar di postingan yang sama** menjadi estimator topik postingan yang stabil, ibarat ratusan komentar "memberi suara". Notebook terbaru menguji kandidat berikut dan memilih otomatis yang terbaik di OOF:
- **A. Post-mean blend:** `α·p + (1−α)·mean_postingan` dengan α ∈ {0; 0,1; …; 1,0}. **α = 1,0 berarti tanpa post-context**, jadi hasil seleksi tidak pernah lebih buruk daripada blend biasa.
- **B. LR stacker per label**, hanya dengan 5 fitur **label itu sendiri**: logit p, logit post_mean, post_std, post_rank, log panjang komentar.

**Bukti dari eksperimen:**
- TF-IDF (sinyal per komentar lemah) sangat terbantu: 0.8409 → 0.8954 (α = 0,1).
- IndoBERTweet (sinyal per komentar sudah kuat) justru **turun** dengan LR stacker versi awal yang memakai fitur ke-9 label: 0.9219 → 0.8958. Stacker itu menghafal pola lintas-topik dari ± 84 postingan train, yang tidak berlaku di postingan baru (E13).
- Jadi untuk model kuat, manfaat post-context **belum tentu ada**. Tabel kandidat di sel 10.2 yang akan menentukan. Kalau α = 1,0 yang terpilih, pipeline final otomatis tanpa post-context, sehingga wilayah abu-abu #2 (§8) hilang dengan sendirinya.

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
- ⚠️ Belum teruji: training IndoBERTweet **penuh** (5 fold × 3 epoch). Jalur kodenya sama persis dengan Transformer mini; yang berbeda hanya ukuran model, waktu, dan kebutuhan VRAM (T4 16 GB cukup).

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

- **CV jujur dan terbukti selaras dengan LB:** fold dibagi per postingan, sehingga skor CV mengukur performa pada **postingan baru** seperti di test. Submission1: **CV 0.91934 vs LB publik 0.91875 (selisih −0,0006)**. Ini bukti kuat untuk Aturan 4 (kesesuaian skor lokal vs leaderboard) dan alasan kita boleh **mengambil keputusan berdasarkan CV**, bukan LB. Std antar fold tetap ± 0,03 (tiap fold hanya ± 20 postingan), jadi laporkan CV beserta std-nya.
- **Tidak ada data eksternal.** Kosakata Caesar decoder **hanya dari train** (opsi memakai teks test sudah dihapus dari notebook). Hasil ablation (E11): skor CV identik dan hanya 0,62% token test yang ter-decode berbeda. Vectorizer TF-IDF di-fit hanya pada fold train. Kamus slang ditulis manual di kode.
- **Post-context: dihapus dari notebook untuk percobaan pertama (keputusan tim 12 Okt).** Teks test **hanya** dipakai untuk inferensi model. Kosakata Caesar decoder dikunci dari train saja. Penjelasan & data eksperimen post-context tetap ada di dokumen ini (§2.3, §8) sebagai bahan diskusi bila nanti ingin dicoba setelah konfirmasi panitia.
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
| E18 | 13 Okt | (rencana) Multi-seed IndoBERTweet, lihat §7 P1 | | |

---

## 7. Rencana Percobaan Berikutnya (100% aman, belum diimplementasi)

### 7.0 Posisi & target
- Sekarang: **CV 0.9193 → LB 0.91875, rank 6.** Butuh **+0,005** untuk masuk 5 besar, **+0,009** untuk rank 2.
- Karena CV dan LB terbukti selaras (selisih −0,0006), **semua keputusan diambil dari CV**. Aturan submit: **hanya kalau CV naik ≥ +0,002** dari CV terbaik sebelumnya.
- **Batas aman (tidak berubah):** test hanya untuk inferensi. Tidak ada post-context, pseudo-label, kosakata dari test, data eksternal, LLM, atau memilih model berdasarkan LB.

### 7.1 Insight dari Submission1 yang mendasari rencana
| Temuan | Bukti | Implikasi |
|---|---|---|
| Hasil antar-run IndoBERTweet bervariasi ± 0,003 | E12 = 0.9214 vs E17 = 0.9179 (setting sama) | **Rata-rata beberapa seed** pasti menstabilkan, dan biasanya menaikkan skor |
| Model cepat overfit | 3–4 dari 5 fold mencapai skor terbaik di epoch 1–2; val loss naik setelah epoch 2 | `epochs = 2`, lr lebih kecil, layer-wise LR decay |
| TF-IDF hanya menyumbang sedikit | Blend 0.9193 vs IndoBERTweet 0.9179 (+0,0014) | Keragaman model berikutnya sebaiknya dari **Transformer lain** |
| Topik terlemah | Infrastruktur 0.869 (precision 0,73), Transportasi 0.888, Keamanan 0.889 (precision 0,75), Administrasi 0.899 | FP di postingan multi-topik (sekolah roboh, kopdes): model terlalu ikut caption |
| Masih ada token tak terbaca | Contoh FN: `orgrfqn`, `krwsn`, `jlan`, kalimat Sunda/Jawa | Perluasan kamus slang / ambang Caesar (gain kecil) |

### 7.2 Daftar percobaan (urut prioritas)

| ID | Percobaan | Perubahan | Estimasi gain CV | Biaya (L4) | Risiko |
|---|---|---|---|---|---|
| **P0** | **Infrastruktur eksperimen** (wajib dulu) | (a) Tag model unik per seed/konfigurasi, mis. `indobertweet-base-uncased_s42`, supaya beberapa run dari model yang sama bisa di-blend. (b) Mode *resume* dari artefak Submission1: unzip `ACTION2026_DataMining_LemparKakas_output.zip` ke `/content/output` lalu `resume = True`, sehingga TF-IDF + IndoBERTweet seed 42 tidak perlu dilatih ulang | – (hemat ± 35 menit per eksperimen) | 0 | Tidak ada |
| **P1** | **Multi-seed IndoBERTweet** | +2 seed (mis. 7 dan 2026), dirata-rata dengan seed 42 sebelum blend | **+0,003 – 0,008** | ± 32 menit/seed | Sangat rendah |
| **P2** | **Backbone kedua** | `indobenchmark/indobert-base-p1` (pre-training Indo4B formal, tokenizer berbeda → keragaman). Cadangan: `FacebookAI/xlm-roberta-base` (multibahasa, tahan noise) | **+0,003 – 0,010** | ± 35 menit | Rendah |
| **P3** | **Resep training lebih stabil** | `epochs = 2`, `lr = 2e-5`, layer-wise LR decay 0,9. Opsi: epoch tetap untuk semua fold (tanpa pilih epoch terbaik per fold) agar CV lebih jujur | +0,001 – 0,004 | ± 21 menit | Rendah |
| **P4** | **Threshold lebih robust** (tanpa GPU) | Pilih threshold yang memaksimalkan **rata-rata Macro-F1 per fold**, bukan F1 OOF gabungan. Opsional: bobot blend per label | ± 0,001 – 0,003 (terutama stabilitas private LB) | ± 1 menit | Rendah |
| **P5** | **Caption dropout** | Saat training, 15–20% sampel dilatih tanpa caption agar model lebih memperhatikan isi komentar (target: FP Infrastruktur/Keamanan) | −0,003 s/d +0,006 (belum pasti) | ± 32 menit | Sedang |
| **P6** | **Model besar** | `indobenchmark/indobert-large-p1` (batch 8 × accum 4) | +0,003 – 0,010 | ± 90–100 menit | Sedang (overfit, waktu) |
| **P7** | **Perluasan cleaning** | Tambah slang (`jlan`, `skit`, `rmh`, ...), turunkan sedikit ambang Caesar untuk kata ≥ 6 huruf; ablation via TF-IDF dulu (± 5 menit) | +0,000 – 0,002 | ± 5 menit + rerun model | Rendah |

### 7.3 Jadwal & strategi submisi (kuota 3/hari)
| Hari | Submisi | Isi | Ekspektasi |
|---|---|---|---|
| 13 Okt | **S2** | P0 + **P1** (3 seed IndoBERTweet) + TF-IDF + P4 | CV ± 0.922 – 0.926 |
| 13 Okt | **S3** | S2 + **P2** (indobert-base-p1) | CV ± 0.925 – 0.930 |
| 13 Okt | S4 (opsional) | Konfigurasi terbaik + P3 | Tergantung hasil S2/S3 |
| 14 Okt dst. | – | P5 / P6 / P7 bila masih ada ruang naik | – |
| Akhir lomba | **2 submisi final** | (a) CV tertinggi, (b) ensemble paling stabil (multi-seed + multi-backbone). Jangan memilih hanya dari LB publik (private = 70% data) | – |

Catatan:
- Angka gain di atas adalah **estimasi berbasis pengalaman**, bukan hasil terukur. Catat hasil asli di changelog (§6, mulai E18).
- **Notebook final** untuk pengumpulan tetap harus **Restart & run all dari nol** (tanpa resume). Ensemble 3 seed + 2 backbone ≈ 2,5–3 jam di L4, masih aman untuk Colab.
- Ukuran artefak bertambah (± 220 MB per fold per model). Pertimbangkan hanya menyimpan `.pth` konfigurasi final untuk zip pengumpulan.

---

## 8. Penjelasan Dua Wilayah Abu-Abu (untuk dinilai tim)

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
