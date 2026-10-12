# Spesifikasi Lomba: ACTION 2026 Data Mining Competition

> **Tema:** "From Complaints to Change: Transformasi Digital pada Respons Layanan dan Fasilitas Publik"
> **Penyelenggara:** HIMASADA (Himpunan Mahasiswa Prodi Sains Data), Universitas Negeri Surabaya (UNESA)
> **Platform:** Kaggle (kompetisi privat, *Custom Metric*, tanpa poin/medali)
> **Status per 12 Oktober 2026:** sudah mulai 2 hari lalu dan **ditutup sekitar 17 hari lagi (± 29 Oktober 2026)**. Tanggal pasti tetap cek di halaman Overview Kaggle.

---

## 1. Ringkasan Satu Paragraf

Kita diminta membangun model **NLP klasifikasi multi-label biner**. Setiap baris berisi komentar warga di media sosial (`Teks`) beserta caption atau judul postingan induknya (`Judul_Caption`). Untuk setiap baris, kita memprediksi **9 kolom 0/1**, yaitu apakah komentar itu relevan dengan masing-masing dari 9 pilar layanan publik. Skor dihitung dengan **Mean Column-wise Macro F1**. Satu komentar bisa relevan ke lebih dari satu pilar, ke satu pilar saja, atau tidak relevan ke pilar mana pun.

---

## 2. Target: 9 Pilar Layanan Publik

| # | Nama kolom (wajib persis) | Cakupan topik |
|---|---|---|
| 1 | `Infrastruktur` | Jalan/jembatan rusak, trotoar, PJU (lampu jalan), gorong-gorong, fasilitas fisik umum |
| 2 | `Kesehatan` | RSUD, puskesmas, antrean/rujukan BPJS Kesehatan, nakes, obat, IGD |
| 3 | `Administrasi_Perizinan` | Disdukcapil (KTP, KK, akta), perizinan usaha, blanko, legalitas dokumen, MPP |
| 4 | `Lingkungan_Kebersihan` | Sampah liar/TPS/TPA, banjir, selokan mampet, polusi, limbah, bau |
| 5 | `Ketertiban_Umum` | PKL liar, parkir liar/jukir, penertiban trotoar, knalpot brong, razia Satpol PP |
| 6 | `Transportasi_LaluLintas` | Kemacetan, angkot/bus/KRL/Transjakarta, marka, rekayasa lalu lintas, tarif trayek |
| 7 | `Sosial_Bantuan` | Bansos (PKH, BLT, sembako), DTKS/DTSEN/desil, kemiskinan, disabilitas |
| 8 | `Keamanan_Kriminalitas` | Begal, maling, jambret, curanmor, narkoba, tawuran, patroli polisi |
| 9 | `Pendidikan` | Gedung sekolah, zonasi/PPDB, biaya sekolah, beasiswa/KIP, guru honorer |

- Di `train.csv` label berbentuk **string**: `"Relevan"` dan `"Tidak Relevan"`.
- Di submission label wajib berupa **integer**: `1` (Relevan) dan `0` (Tidak Relevan).

---

## 3. Data

| File | Baris (hasil cek langsung) | Kolom | Isi |
|---|---|---|---|
| `train.csv` | **23.297** | 14 | `ID, Teks, Judul_Caption, Source, Tanggal_Upload` + 9 label |
| `test.csv` | **34.687** | 5 | `ID, Teks, Judul_Caption, Source, Tanggal_Upload` |
| `sample_submission.csv` | **34.687** (+1 header) | 10 | `ID` + 9 label (semua 0) |

**Deskripsi kolom:**
- `ID`: integer berurutan (train 1–23.297, test 1–34.687).
- `Teks`: komentar/ulasan warga, yaitu **objek yang dilabeli**.
- `Judul_Caption`: caption/judul postingan induk, berfungsi sebagai **konteks**. Kosong pada 1.554 baris train, dan semuanya baris dari X/Twitter.
- `Source`: TikTok, Instagram, Facebook, YouTube, X (Twitter). **Test tidak punya baris X (Twitter).**
- `Tanggal_Upload`: format `M/D/YYYY`.

> ⚠️ **Inkonsistensi di halaman Kaggle.** Tab Overview menyebut test 34.791 baris dan submission 34.792 baris. Tab Data dan file aslinya berisi **34.687 baris**. **Ikuti `sample_submission.csv`, yaitu 34.687 baris + 1 header.** Notebook kita sudah meng-*assert* jumlah baris dan urutan ID terhadap `sample_submission.csv`.

---

## 4. Metrik Evaluasi: Mean Column-wise Macro F1

Untuk setiap kolom topik `k` (9 kolom):

```
F1_kelas_c   = 2·TP_c / (2·TP_c + FP_c + FN_c)      untuk c ∈ {0, 1}
MacroF1_k    = (F1_kelas_0 + F1_kelas_1) / 2
Skor akhir   = (1/9) · Σ_k MacroF1_k
```

Kode Python yang ekuivalen:

```python
from sklearn.metrics import f1_score
score = np.mean([f1_score(y_true[:, k], y_pred[:, k], average="macro") for k in range(9)])
```

**Implikasi praktis:**
- Kelas 0 (Tidak Relevan) **ikut dihitung**. Memprediksi semuanya 0 menghasilkan skor ± 0,47, bukan 0.
- Setiap pilar berbobot sama, jadi pilar minoritas (`Administrasi_Perizinan` 7,2%) sama pentingnya dengan pilar mayoritas.
- **Threshold per kolom perlu di-tuning**. Threshold 0,5 jarang optimal untuk macro F1 pada data imbalanced.

---

## 5. Format File Submisi

```
ID,Infrastruktur,Kesehatan,Administrasi_Perizinan,Lingkungan_Kebersihan,Ketertiban_Umum,Transportasi_LaluLintas,Sosial_Bantuan,Keamanan_Kriminalitas,Pendidikan
1,0,1,0,0,0,0,0,0,0
2,1,0,0,0,0,1,0,0,0
```

Checklist sebelum submit:
- [ ] Nama file: `submission_file.csv`
- [ ] Tepat **10 kolom** dengan nama dan urutan persis seperti di atas (huruf kapital dan `_` harus sama)
- [ ] Jumlah baris = jumlah baris `test.csv` (**34.687**) + 1 header
- [ ] `ID` berurutan sesuai `test.csv`
- [ ] Nilai hanya integer `0` / `1`, tanpa NaN, null, atau spasi kosong
- [ ] Tidak ada kolom index tambahan (`to_csv(index=False)`)

---

## 6. Aturan Penting (WAJIB DIPATUHI)

### 6.1 Tim & Submisi
- Tim beranggotakan **2–3 mahasiswa aktif dari PT yang sama** dan sudah terdaftar resmi.
- Maksimal **3 submisi per hari** per tim.
- **1 orang = 1 akun Kaggle.** Multi-akun berujung diskualifikasi permanen seluruh anggota.
- **Dilarang berbagi** kode, notebook, data, strategi, atau file prediksi dengan tim lain.

### 6.2 Data
- **Hanya boleh memakai `train.csv` dan `test.csv` resmi.**
- **Dilarang data eksternal** dalam bentuk apa pun (scraping baru, data kompetisi lain, dataset publik).
- Dilarang mempublikasikan atau mendistribusikan ulang dataset.
- *Catatan tim:* model pre-trained (IndoBERT, RoBERTa, dll.) **diizinkan** dan disebut eksplisit di aturan. Kamus slang yang kita tulis sendiri di kode bukan dataset eksternal.

### 6.3 Larangan Teknis (pelanggaran = diskualifikasi)
1. **Dilarang melabeli test dengan LLM** (ChatGPT, Claude, Gemini, DeepSeek, dll.), baik zero-shot, few-shot, maupun prompting, lewat UI atau API.
2. **Dilarang melabeli test secara manual** (human annotation).
3. **Dilarang leaderboard probing** (menebak label lewat submisi) dan **pseudo-labeling data uji secara ilegal**. Pipeline kita **tidak** melatih ulang model dengan label tebakan dari test.
4. **Dilarang AutoML komersial tertutup** (black-box).
5. Semua prediksi wajib berasal dari model ML/DL yang **dilatih dan terdokumentasi di notebook**.

### 6.4 Validasi Lokal & Sanksi
- **Wajib** ada skema validasi lokal di notebook (train-val split atau K-Fold).
- Skor validasi lokal harus **masuk akal dan selaras dengan leaderboard**.
- Jika skor lokal dan leaderboard timpang secara tidak wajar (indikasi kebocoran atau manipulasi): **potongan 50% bobot Performa Model**, bahkan **diskualifikasi** bila terbukti curang terencana.
- *Catatan tim:* karena itu kita memakai **GroupKFold per postingan**. Postingan di test tidak ada di train, sehingga K-Fold acak akan menghasilkan CV yang terlalu optimis dan tidak selaras dengan LB.

---

## 7. Berkas Pengumpulan Akhir Babak Penyisihan (ke portal panitia)

| # | Berkas | Format nama | Ketentuan |
|---|---|---|---|
| 1 | Submission | `submission_file.csv` | Prediksi terbaik tim |
| 2 | Technical Report | `ACTION2026_DataMining_JudulLaporan_NamaTim.PDF` | **Maks 15 halaman, maks 8 MB**, digabung dengan **Surat Orisinalitas bermeterai** + **bukti cek Turnitin** |
| 3 | Kode & Model | `ACTION2026_DataMining_NamaTim.zip` | Berisi `ACTION2026_DataMining_NamaTim.ipynb` + file pendukung (`.joblib`, `.pkl`, `.pth`, atau panduan `.md`) |

> **Untuk tim kita:** `ACTION2026_DataMining_<JudulLaporan>_LemparKakas.PDF`, `ACTION2026_DataMining_LemparKakas.zip`, `ACTION2026_DataMining_LemparKakas.ipynb`.

**Syarat notebook:** wajib sudah **Run-All tuntas dari sel pertama sampai terakhir**, dengan output lengkap: log training per epoch, metrik validasi lokal, dan output prediksi.

---

## 8. Kriteria Penilaian Babak Penyisihan

| Komponen | Bobot | Rincian |
|---|---|---|
| Performa model (Kaggle) | **50%** | Private LB **35%** (70% data test) + Public LB **15%** (30% data test) |
| Technical Report | **40%** | Ketajaman analisis, pemahaman data multi-label imbalanced, desain pipeline, **performa per topik**, kedalaman evaluasi |
| Reproduksibilitas & kerapian kode | **10%** | Struktur rapi, komentar/dokumentasi, hasil konsisten saat di-run ulang panitia |

**5 tim terbaik** lolos ke **Final luring di UNESA**.

> Report bernilai 40%, hampir sama dengan performa model. Bahan laporan sudah disiapkan di `../EDA/` dan `../Analysis/`.

---

## 9. Tantangan yang Disebut Panitia & Jawaban Pipeline Kita

| Tantangan panitia | Temuan di data | Solusi di notebook |
|---|---|---|
| 1. Robust text preprocessing (slang, typo, elongasi, leetspeak, zero-width) | Terbukti, dan lebih parah: ada homoglyph Cyrillic, huruf fullwidth/math-bold, huruf dipisah titik/spasi, serta **kata dienkripsi Caesar/ROT** | Pipeline cleaning berlapis `normalize_stage1` → `clean_stage2` (lihat `EDA/EDA_ACTION2026.md` §5) |
| 2. Context-aware (`Judul_Caption`) | Label sangat ditentukan topik postingan; 90%+ komentar dalam satu postingan berlabel sama | Input sentence-pair `caption [SEP] komentar` + fitur konteks postingan |
| 3. Multi-label & imbalance | Positif 7–14% per kolom; 12% baris tanpa label; 10% multi-label | StratifiedGroupKFold + **threshold tuning per kolom** |
| 4. Robust learning (subjektivitas anotator, topik baru di test) | **0 postingan test ada di train**; label noise ± 5–15% per postingan | GroupKFold per postingan, label smoothing, ensemble TF-IDF + Transformer |

---

## 10. Leaderboard Publik (snapshot 12 Okt 2026, 17:31)

| Rank | Tim | Skor |
|---|---|---|
| 1 | Sistemhitam | 0.93278 |
| 2 | Jika Ada Dana Kami Berangkat | 0.92607 |
| 3 | SIRI Larper | 0.92503 |
| 4 | coba | 0.92298 |
| 5 | Duar | 0.91917 |
| 10 | dukun miaww | 0.89544 |
| 19 (terakhir) | Indomaret Ancol | 0.82116 |

Untuk masuk 5 besar LB saat ini dibutuhkan skor **≥ 0.92**. Ingat bahwa LB publik hanya 30% data, dan private (70%) berbobot lebih besar.

---

## 11. Timeline Kerja Tim (saran)

| Hari | Kegiatan |
|---|---|
| H-17 s/d H-14 | Jalankan notebook Colab (TF-IDF + IndoBERTweet), submit baseline pertama |
| H-14 s/d H-7 | Eksperimen backbone kedua (IndoBERT-large / XLM-R), ensemble, catat semua hasil di `Analysis/` |
| H-7 s/d H-3 | Kunci pipeline final, **Run-All** notebook final, simpan semua artefak model |
| H-3 s/d H-1 | Tulis Technical Report (≤ 15 hal), Turnitin, Surat Orisinalitas bermeterai, zip berkas |
| H | Upload ke portal panitia + pilih 2 submisi final di Kaggle |
