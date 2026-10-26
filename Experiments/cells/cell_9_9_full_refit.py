# ========================================
# 9.9 Eksperimen Full-Data Refit (Hanya train.csv, Sesuai Aturan)
# ========================================
# Taruh di PALING AKHIR notebook RESUME 10 RUN (cache dari ACTION2026_eksperimen_A), sebelum sel backup. Butuh GPU A100 (±45 menit).
# Ide : 6 run large + TF-IDF dilatih ulang pada 100% train (105 postingan, bukan ±84 seperti model per fold), dengan resep identik
#       (2 epoch, selalu epoch terakhir -> tidak ada keputusan yang butuh data validasi). Threshold tetap dari OOF L1.
# Keterbatasan : efeknya TIDAK bisa diukur dengan CV (tidak ada data tersisa), hanya bisa dicek lewat LB.

FULL_TF_WEIGHT = 0.2
print("Running full-data refit experiment...")
t_full = time.time()
large_runs = [r for r in runs_cfg if (r["group"] in ("indobert-large-p1" , "xlm-roberta-large"))]
assert (len(large_runs) == 6) , f"Butuh 6 run large, ditemukan {len(large_runs)}"
all_idx = np.arange(len(train_df))

# ---------- TF-IDF + LR pada seluruh train ----------
full_tf_path = os.path.join(CFG.output_dir , "FULL_tfidf_test.npy")
if (os.path.exists(full_tf_path)) :
    full_tf_test = np.load(full_tf_path)
    print("FULL TF-IDF loaded from cache")
else :
    vecs = build_tfidf(train_df["teks_clean"].values , train_df["caption_clean"].values)
    X_all = transform_tfidf(vecs , train_df["teks_clean"].values , train_df["caption_clean"].values)
    X_te = transform_tfidf(vecs , test_df["teks_clean"].values , test_df["caption_clean"].values)
    full_tf_test = np.zeros((len(test_df) , 9) , dtype = np.float32)
    for (k) in (range(9)) :
        clf = LogisticRegression(C = CFG.tfidf_C , max_iter = 3000 , class_weight = "balanced" , solver = "liblinear")
        clf.fit(X_all , Y[: , k])
        full_tf_test[: , k] = clf.predict_proba(X_te)[: , 1]
    np.save(full_tf_path , full_tf_test)
    del X_all , X_te , vecs
    gc.collect()
    print(f"FULL TF-IDF done | {time.time() - t_full:.0f}s")

# ---------- Transformer pada seluruh train ----------
def train_full(run) :
    seed_everything(run["seed"] + 100)
    tr_ids , te_ids , collate = token_cache[run["model"]]
    loader = DataLoader(PairDataset([tr_ids[i] for i in all_idx] , Y[all_idx]) , batch_size = CFG.batch_size , shuffle = True , collate_fn = collate , drop_last = True)
    model = PairClassifier(run["model"]).to(CFG.device)
    optimizer = build_optimizer(model , run["lr"])
    n_steps = run["epochs"] * len(loader) // CFG.grad_accum
    scheduler = get_linear_schedule_with_warmup(optimizer , int(CFG.warmup_ratio * n_steps) , n_steps)
    scaler = torch.amp.GradScaler("cuda" , enabled = (CFG.device == "cuda"))
    criterion = nn.BCEWithLogitsLoss()
    for (epoch) in (range(run["epochs"])) :
        model.train()
        t0 , run_loss = time.time() , 0.0
        for (step , (ids , mask , labels)) in (enumerate(loader)) :
            labels = labels * (1 - CFG.label_smoothing) + 0.5 * CFG.label_smoothing
            with torch.autocast(device_type = "cuda" , dtype = torch.float16 , enabled = (CFG.device == "cuda")) :
                logits = model(ids.to(CFG.device) , mask.to(CFG.device))
            loss = criterion(logits.float() , labels.to(CFG.device)) / CFG.grad_accum
            scaler.scale(loss).backward()
            run_loss += loss.item() * CFG.grad_accum
            if ((step + 1) % CFG.grad_accum == 0) :
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters() , 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none = True)
                scheduler.step()
            if ((step + 1) % CFG.log_every == 0) :
                print(f"    Epoch {epoch + 1} Step {step + 1}/{len(loader)} | Train Loss {run_loss / (step + 1):.4f} | {time.time() - t0:.0f}s")
        print(f"  FULL {run['tag']} Epoch {epoch + 1}/{run['epochs']} | Train Loss {run_loss / len(loader):.4f} | {time.time() - t0:.0f}s")
    torch.cuda.empty_cache()
    test_prob = predict_probs(model , te_ids , collate)
    del model , optimizer , scaler
    gc.collect()
    torch.cuda.empty_cache()
    return test_prob

full_run_test = {}
for (run) in (large_runs) :
    path = os.path.join(CFG.output_dir , f"FULL_{run['tag']}_test.npy")
    if (os.path.exists(path)) :
        full_run_test[run["tag"]] = np.load(path)
        print(f"FULL {run['tag']} loaded from cache")
        continue
    t0 = time.time()
    print(f"{'=' * 20} FULL {run['tag']} | Train Rows {len(all_idx):,} {'=' * 20}")
    full_run_test[run["tag"]] = train_full(run)
    np.save(path , full_run_test[run["tag"]])
    print(f"FULL {run['tag']} done | {(time.time() - t0) / 60:.1f} min")

# ---------- Bandingkan & buat submisi ----------
large_tags = [r["tag"] for r in large_runs]
l1_oof_prob = FULL_TF_WEIGHT * all_oof["tfidf"] + (1 - FULL_TF_WEIGHT) * np.mean([all_oof[t] for t in large_tags] , axis = 0)
l1_th , l1_pred , l1_cv , _ = evaluate(l1_oof_prob)
fold_test = FULL_TF_WEIGHT * all_test["tfidf"] + (1 - FULL_TF_WEIGHT) * np.mean([all_test[t] for t in large_tags] , axis = 0)
full_test = FULL_TF_WEIGHT * full_tf_test + (1 - FULL_TF_WEIGHT) * np.mean([full_run_test[t] for t in large_tags] , axis = 0)
variants_full = {"L1_fold (5-fold, sama dengan L1)" : ("L1_fold" , fold_test) ,
                 "FULL50 (0.5 fold + 0.5 full)" : ("FULL50" , 0.5 * fold_test + 0.5 * full_test) ,
                 "FULL100 (full saja)" : ("FULL100" , full_test)}
base_pred = (fold_test > l1_th).astype(int)
rows_full = []
for (name , (key , prob)) in (variants_full.items()) :
    pred = (prob > l1_th).astype(int)
    make_submission(pred , os.path.join(CFG.output_dir , f"submission_{key}.csv"))
    rows_full.append({"varian" : name , "test_tanpa_label_%" : (pred.sum(1) == 0).mean() * 100 ,
                      "sel_beda_vs_L1_fold_%" : (pred != base_pred).mean() * 100 ,
                      **{f"pos%_{n}" : v for n , v in zip(CFG.short_names , pred.mean(0) * 100)}})
full_df = pd.DataFrame(rows_full).set_index("varian")
print(f"L1 OOF CV (threshold acuan) : {l1_cv:.5f} | Threshold :" , dict(zip(CFG.short_names , np.round(l1_th , 2).tolist())))
print("Kalibrasi : rata-rata prob test per label (fold vs full) :")
display(pd.DataFrame({"fold" : fold_test.mean(0) , "full" : full_test.mean(0) , "train_prevalensi" : Y[non_x].mean(0)} , index = CFG.short_names).round(4).T)
print("Ringkasan varian (persentase prediksi positif per label di test) :")
display(full_df.round(2))
full_df.to_csv(os.path.join(CFG.output_dir , "full_refit_experiment.csv"))
print(f"Full-data refit experiment finished successfully! | {(time.time() - t_full) / 60:.1f} min")
