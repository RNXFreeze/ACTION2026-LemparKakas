# !!! DILARANG PANITIA (QnA no. 8, 26 Okt 2026): pseudo-labeling tidak diperbolehkan. Sel ini TIDAK PERNAH dijalankan, disimpan hanya sebagai arsip. !!!
# ========================================
# 9.8 Eksperimen Pseudo-Labeling (Self-Training) - HANYA PENGUKURAN
# ========================================
# Taruh di PALING AKHIR notebook RESUME 10 RUN (cache dari ACTION2026_eksperimen_A), sebelum sel backup. Butuh GPU A100.
# Status aturan: ABU-ABU (memakai teks test.csv untuk pelatihan). Jangan dipakai untuk submisi final sebelum ada izin panitia.
#
# Desain anti-bocor (per fold f):
#   - Data latih = baris train di luar fold f (label asli)
#                + baris fold f TANPA label asli, diberi soft label = prediksi L1 dari model fold f (tidak pernah melihat fold f)
#                + sampel baris test, diberi soft label = prediksi L1 dari model fold f pada test
#   - Validasi = fold f dengan label asli.
#   Fold f diperlakukan persis seperti test (input dipakai, labelnya tidak) -> CV mengukur efek transduktif secara jujur.

PL_RUN = {"model" : "FacebookAI/xlm-roberta-large" , "seed" : 42 , "lr" : 1e-5}
PL_TEST_SAMPLE = 15000
PL_TF_WEIGHT = 0.2

print("Running pseudo-labeling experiment...")
pl_cfg = run_config(PL_RUN)
pl_cfg["tag"] = "PL_" + pl_cfg["tag"]
tag_group = {r["tag"] : r["group"] for r in runs_cfg}
tags_large = [r["tag"] for r in runs_cfg if (r["group"] in ("indobert-large-p1" , "xlm-roberta-large"))]
assert (len(tags_large) == 6) , f"Butuh 6 run large di cache, ditemukan {len(tags_large)}"
base_tag = run_config(PL_RUN)["tag"]
assert (base_tag in all_oof) , f"Run pembanding {base_tag} tidak ada di cache"

def l1_prob(tf , run_probs) :
    return PL_TF_WEIGHT * tf + (1 - PL_TF_WEIGHT) * np.mean(run_probs , axis = 0)

l1_oof = l1_prob(all_oof["tfidf"] , [all_oof[t] for t in tags_large]).astype(np.float32)
l1_test_fold = [l1_prob(np.load(os.path.join(CFG.output_dir , f"tfidf_test_fold{f}.npy")) ,
                        [np.load(os.path.join(CFG.output_dir , f"{t}_test_fold{f}.npy")) for t in tags_large]).astype(np.float32)
                for f in range(CFG.n_fold)]
tr_ids_pl , te_ids_pl , collate_pl = token_cache[PL_RUN["model"]]

def train_pl_fold(run , fold) :
    seed_everything(run["seed"] + fold)
    trn_idx , val_idx = np.where(folds != fold)[0] , np.where(folds == fold)[0]
    te_sel = np.random.RandomState(run["seed"] + fold).choice(len(te_ids_pl) , min(PL_TEST_SAMPLE , len(te_ids_pl)) , replace = False)
    ids = [tr_ids_pl[i] for i in trn_idx] + [tr_ids_pl[i] for i in val_idx] + [te_ids_pl[i] for i in te_sel]
    labels = np.concatenate([Y[trn_idx].astype(np.float32) , l1_oof[val_idx] , l1_test_fold[fold][te_sel]])
    loader = DataLoader(PairDataset(ids , labels) , batch_size = CFG.batch_size , shuffle = True , collate_fn = collate_pl , drop_last = True)
    model = PairClassifier(run["model"]).to(CFG.device)
    optimizer = build_optimizer(model , run["lr"])
    n_steps = run["epochs"] * len(loader) // CFG.grad_accum
    scheduler = get_linear_schedule_with_warmup(optimizer , int(CFG.warmup_ratio * n_steps) , n_steps)
    scaler = torch.amp.GradScaler("cuda" , enabled = (CFG.device == "cuda"))
    criterion = nn.BCEWithLogitsLoss()
    val_ids = [tr_ids_pl[i] for i in val_idx]
    m = non_x[val_idx]
    print(f"  Fold {fold + 1} | Train {len(trn_idx):,} label asli + {len(val_idx):,} pseudo (fold) + {len(te_sel):,} pseudo (test) = {len(ids):,}")
    for (epoch) in (range(run["epochs"])) :
        model.train()
        t0 , run_loss = time.time() , 0.0
        for (step , (b_ids , b_mask , b_lab)) in (enumerate(loader)) :
            b_lab = b_lab * (1 - CFG.label_smoothing) + 0.5 * CFG.label_smoothing
            with torch.autocast(device_type = "cuda" , dtype = torch.float16 , enabled = (CFG.device == "cuda")) :
                logits = model(b_ids.to(CFG.device) , b_mask.to(CFG.device))
            loss = criterion(logits.float() , b_lab.to(CFG.device)) / CFG.grad_accum
            scaler.scale(loss).backward()
            run_loss += loss.item() * CFG.grad_accum
            if ((step + 1) % CFG.grad_accum == 0) :
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters() , 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none = True)
                scheduler.step()
            if ((step + 1) % (CFG.log_every * 2) == 0) :
                print(f"    Epoch {epoch + 1} Step {step + 1}/{len(loader)} | Train Loss {run_loss / (step + 1):.4f} | {time.time() - t0:.0f}s")
        torch.cuda.empty_cache()
        val_prob = predict_probs(model , val_ids , collate_pl)
        s05 , sth , _ , _ = score_probs(Y[val_idx][m] , val_prob[m])
        print(f"  Fold {fold + 1} Epoch {epoch + 1}/{run['epochs']} | Train Loss {run_loss / len(loader):.4f} | Val Macro-F1@0.5 {s05:.5f} | @Best-Th {sth:.5f} | {time.time() - t0:.0f}s")
    test_prob = predict_probs(model , te_ids_pl , collate_pl)
    del model , optimizer , scaler
    gc.collect()
    torch.cuda.empty_cache()
    return val_idx , val_prob , test_prob

t_pl = time.time()
pl_oof = np.zeros((len(train_df) , 9) , dtype = np.float32)
pl_test = np.zeros((len(test_df) , 9) , dtype = np.float32)
for (fold) in (range(CFG.n_fold)) :
    oof_path = os.path.join(CFG.output_dir , f"{pl_cfg['tag']}_oof_fold{fold}.npy")
    test_path = os.path.join(CFG.output_dir , f"{pl_cfg['tag']}_test_fold{fold}.npy")
    val_idx = np.where(folds == fold)[0]
    if (os.path.exists(oof_path) and os.path.exists(test_path)) :
        pl_oof[val_idx] = np.load(oof_path)
        pl_test += np.load(test_path) / CFG.n_fold
        print(f"{pl_cfg['tag']} | Fold {fold + 1} loaded from cache")
        continue
    val_idx , val_prob , test_prob = train_pl_fold(pl_cfg , fold)
    pl_oof[val_idx] , pl_test = val_prob , pl_test + test_prob / CFG.n_fold
    np.save(oof_path , val_prob)
    np.save(test_path , test_prob)
all_oof[pl_cfg["tag"]] , all_test[pl_cfg["tag"]] = pl_oof , pl_test
print(f"Pseudo-label training selesai | {(time.time() - t_pl) / 60:.1f} min")

# ---------- Evaluasi ----------
def l1_variant(P , tags) :
    return PL_TF_WEIGHT * P["tfidf"] + (1 - PL_TF_WEIGHT) * np.mean([P[t] for t in tags] , axis = 0)

tags_large_pl = [pl_cfg["tag"] if (t == base_tag) else t for t in tags_large]
pl_rows = []
for (name , fn) in ([
        (f"{base_tag} (tanpa PL)" , lambda P : P[base_tag]) ,
        (f"{pl_cfg['tag']} (dengan PL)" , lambda P : P[pl_cfg["tag"]]) ,
        ("L1 (6 run large)" , lambda P : l1_variant(P , tags_large)) ,
        ("L1, XLM-R-large s42 diganti versi PL" , lambda P : l1_variant(P , tags_large_pl)) ,
        ("L1 + versi PL sebagai run ke-7" , lambda P : l1_variant(P , tags_large + [pl_cfg["tag"]]))]) :
    prob = fn(all_oof)
    th , pred , cv , fs = evaluate(prob)
    pl_rows.append({"konfigurasi" : name , "cv" : cv , "nested_cv" : nested_threshold_cv(prob) , "std_fold" : float(np.std(fs)) ,
                    **{f"fold{f + 1}" : s for f , s in enumerate(fs)} ,
                    "test_tanpa_label_%" : ((fn(all_test) > th).sum(1) == 0).mean() * 100})
    if ("PL" in name) and ("L1" in name) :
        key = "PL_replace" if ("diganti" in name) else "PL_add"
        make_submission((fn(all_test) > th).astype(int) , os.path.join(CFG.output_dir , f"submission_{key}.csv"))
pl_df = pd.DataFrame(pl_rows).set_index("konfigurasi")
print("Hasil Pseudo-Labeling (OOF Non-X) :")
display(pl_df.round(5))
pl_df.to_csv(os.path.join(CFG.output_dir , "pseudo_label_experiment.csv"))
print("Pseudo-labeling experiment finished successfully! (JANGAN submit sebelum ada izin panitia)")
