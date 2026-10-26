# Jawaban QnA Panitia ACTION 2026 (Data Mining)

Dikumpulkan dari kanal QnA resmi panitia (per 26 Okt 2026). Jawaban dikutip apa adanya. **Baca sebelum mencoba ide baru.**

| No | Pertanyaan (ringkas) | Jawaban panitia | Dampak ke pipeline kita |
|---|---|---|---|
| 1 | Apakah kamus normalisasi slang/singkatan, stopword, atau kamus emoji termasuk "data eksternal"? | "untuk kamus per kata itu aman yaa.. tidak termasuk data eksternal" | Kamus slang + bahasa daerah (Jawa/Sunda) **aman** |
| 2 | Bolehkah augmentasi data latih memakai model (back-translation, parafrase LLM), hanya pada train.csv? | "Model lokal pada train.csv: boleh. LLM via API/web: tidak boleh. Split validasi dibuat sebelum augmentasi." | Tidak dipakai (tidak sempat; manfaat diperkirakan kecil) |
| 3 | Apakah seluruh training harus dalam satu notebook run-all, atau boleh beberapa notebook? | "diusahakan satu notebook ya. dan usahakan yang dikumpulkan itu notebook yang udah bener2 terbaik menurut kalian yaa" | Notebook final = satu run bersih tunggal (v6). Hasil resume/eksperimen hanya untuk keputusan |
| 4 | Berapa batas ukuran zip? Bolehkah bobot model dilampirkan sebagai tautan? | "100 mb" (pertanyaan soal tautan tidak dijawab eksplisit) | `.pth` (± 15–20 GB) tidak masuk zip; zip berisi notebook + zip light (± 75 MB). Tautan folder Drive bobot ditulis di README `.md` |
| 5 | Wajib dijalankan di Kaggle, atau boleh Colab/GPU lokal? Apakah rerun harus identik? | "boleh, saat pengumpulan sudah dalam kondisi yg sudah di run all" | Colab A100 boleh. Variasi kecil antar-run karena nondeterminisme GPU wajar (terukur: model tunggal ± 0,003, ensemble ± 0,0005) |
| 6 | Apakah batas 15 halaman termasuk sampul, pustaka, lampiran, surat orisinalitas, Turnitin? | "Surat orisinalitas dan Turnitin tidak dihitung. Sampul, pustaka, lampiran: usulan dihitung." | Anggap dihitung (aman): isi efektif laporan ± 12–13 halaman |
| 7 | Bolehkah memakai rata-rata prediksi model untuk komentar lain dengan `Judul_Caption` yang sama (di test) sebagai fitur tambahan? (tanpa label test, tanpa pelatihan ulang dengan test) | "boleh, Fitur hanya dari prediksi model sendiri, tanpa label test, tanpa retraining di data test, dan tanpa pseudo-label." | Post-context **diizinkan**, sudah diuji (E31) dan **tidak dipakai** karena tidak menaikkan nested CV |
| 8 | Bolehkah pseudo-labeling: prediksi model sendiri pada test dipakai sebagai label sementara lalu model dilatih ulang dengan train + test? | "**Tidak diperbolehkan** menggunakan Teknik Pseudo Labelling ya kak. meskipun hasil pelabelannya dari model yang dibuat sendiri" | **Dilarang.** `Abu-Abu/cell_9_8_pseudo_label.py` tidak pernah dijalankan |

Batas similarity Turnitin belum dijawab panitia.
