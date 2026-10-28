# ========================================
# 9.2 Full-Data Refit (Final Submission)
# ========================================

FINAL_SUBMISSION = "FULL100"
print("Starting full-data refit...")
assert (best_name == "S5") , "Refit mengikuti aturan bobot S5 (TF-IDF 0.2 + rata per run)"
t_full = time.time()
all_idx = np.arange(len(train_df))
full_tf_path = os.path.join(CFG.output_dir , "FULL_tfidf_test.npy")
if (CFG.resume and os.path.exists(full_tf_path)) :
    full_tf_test = np.load(full_tf_path)
    print("FULL TF-IDF loaded from cache")
else :
    vecs = build_tfidf(train_df["teks_clean"].values , train_df["caption_clean"].values)
    X_all = transform_tfidf(vecs , train_df["teks_clean"].values , train_df["caption_clean"].values)
    X_te = transform_tfidf(vecs , test_df["teks_clean"].values , test_df["caption_clean"].values)
    full_tf_test , full_tf_models = np.zeros((len(test_df) , 9) , dtype = np.float32) , []
    for (k) in (range(9)) :
        clf = LogisticRegression(C = CFG.tfidf_C , max_iter = 3000 , class_weight = "balanced" , solver = "liblinear")
        clf.fit(X_all , Y[: , k])
        full_tf_test[: , k] = clf.predict_proba(X_te)[: , 1]
        full_tf_models.append(clf)
    joblib.dump({"vectorizers" : vecs , "models" : full_tf_models} , os.path.join(CFG.output_dir , "tfidf_full.joblib") , compress = 3)
    np.save(full_tf_path , full_tf_test)
    del X_all , X_te , vecs , full_tf_models
    gc.collect()
    print(f"FULL TF-IDF done | Train Rows {len(all_idx):,} | {time.time() - t_full:.0f}s")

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
    test_prob_run = predict_probs(model , te_ids , collate)
    torch.save({k : v.detach().half().cpu() for k , v in model.state_dict().items()} , os.path.join(CFG.output_dir , f"FULL_{run['tag']}.pth"))
    del model , optimizer , scaler
    gc.collect()
    torch.cuda.empty_cache()
    return test_prob_run

full_run_test = {}
for (run) in (runs_cfg) :
    path = os.path.join(CFG.output_dir , f"FULL_{run['tag']}_test.npy")
    if (CFG.resume and os.path.exists(path)) :
        full_run_test[run["tag"]] = np.load(path)
        print(f"FULL {run['tag']} loaded from cache")
        continue
    t0 = time.time()
    print(f"{'=' * 20} FULL {run['tag']} | Train Rows {len(all_idx):,} (100% train) {'=' * 20}")
    full_run_test[run["tag"]] = train_full(run)
    np.save(path , full_run_test[run["tag"]])
    print(f"FULL {run['tag']} done | {(time.time() - t0) / 60:.1f} min")

full_test = CFG.tfidf_weight_equal * full_tf_test + (1 - CFG.tfidf_weight_equal) * np.mean([full_run_test[r["tag"]] for r in runs_cfg] , axis = 0)
test_prob_fold , test_final_fold = test_prob , test_final
test_prob = full_test.astype(np.float32)
test_final = (test_prob > thresholds).astype(int)
print(f"Final Submission : {FINAL_SUBMISSION} (refit 100% train, threshold dari OOF {best_name})")
print(f"Sel Berbeda vs 5-Fold : {(test_final != test_final_fold).mean() * 100:.2f}% | Rows Without Label : 5-Fold {(test_final_fold.sum(1) == 0).mean() * 100:.1f}% -> Refit {(test_final.sum(1) == 0).mean() * 100:.1f}%")
display(pd.DataFrame({"5-fold (mean prob)" : test_prob_fold.mean(0) , "refit (mean prob)" : test_prob.mean(0) ,
                      "5-fold (pred %)" : test_final_fold.mean(0) * 100 , "refit (pred %)" : test_final.mean(0) * 100} , index = CFG.short_names).round(4).T)
print(f"Full-data refit finished successfully! | {(time.time() - t_full) / 60:.1f} min")
