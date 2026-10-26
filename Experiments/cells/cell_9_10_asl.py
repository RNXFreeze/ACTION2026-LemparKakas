# ========================================
# 9.10 Eksperimen Fungsi Loss: Asymmetric Loss (ASL)
# ========================================
# Taruh di PALING AKHIR notebook RESUME 10 RUN (cache dari ACTION2026_eksperimen_A), sebelum sel backup. Butuh GPU A100 (±25 menit).
# Satu varian yang ditetapkan di awal (bukan tuning): ASL (Ridnik dkk., 2021) dengan setelan default paper
# gamma_neg = 4, gamma_pos = 0, clip = 0.05. Dirancang untuk multi-label imbalanced dan meredam label negatif yang salah.
# Selain loss, SELURUH resep sama persis (model, seed, LR, 2 epoch, label smoothing, fold) -> efeknya terisolasi.
# Pembanding : xlm-roberta-large seed 42 (BCE) dari cache.

class ASLLoss(nn.Module) :
    def __init__(self , gamma_neg = 4.0 , gamma_pos = 0.0 , clip = 0.05 , eps = 1e-8) :
        super().__init__()
        self.gamma_neg , self.gamma_pos , self.clip , self.eps = gamma_neg , gamma_pos , clip , eps
    def forward(self , logits , targets) :
        p = torch.sigmoid(logits.float())
        p_neg = (1 - p + self.clip).clamp(max = 1) if (self.clip > 0) else (1 - p)
        loss = targets * torch.log(p.clamp(min = self.eps)) + (1 - targets) * torch.log(p_neg.clamp(min = self.eps))
        pt = p * targets + p_neg * (1 - targets)
        gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
        loss = loss * torch.pow(1 - pt , gamma)
        return -loss.sum() / logits.shape[0]

ASL_RUN = {"model" : "FacebookAI/xlm-roberta-large" , "seed" : 42 , "lr" : 1e-5}
print("Running ASL loss experiment...")
t_asl = time.time()
asl_cfg = run_config(ASL_RUN)
base_tag_asl = asl_cfg["tag"]
asl_cfg["tag"] = "ASL_" + base_tag_asl
assert (base_tag_asl in all_oof) , f"Run pembanding {base_tag_asl} tidak ada di cache"
tr_ids_asl , te_ids_asl , collate_asl = token_cache[ASL_RUN["model"]]
_orig_bce = nn.BCEWithLogitsLoss
nn.BCEWithLogitsLoss = ASLLoss
try :
    asl_oof , asl_test , asl_hist = train_transformer(asl_cfg , tr_ids_asl , te_ids_asl , collate_asl)
finally :
    nn.BCEWithLogitsLoss = _orig_bce
assert (nn.BCEWithLogitsLoss is _orig_bce)
all_oof[asl_cfg["tag"]] , all_test[asl_cfg["tag"]] = asl_oof , asl_test
print(f"ASL training selesai | {(time.time() - t_asl) / 60:.1f} min")

# ---------- Evaluasi ----------
tags_large_asl = [r["tag"] for r in runs_cfg if (r["group"] in ("indobert-large-p1" , "xlm-roberta-large"))]
def l1_mix(P , tags) :
    return 0.2 * P["tfidf"] + 0.8 * np.mean([P[t] for t in tags] , axis = 0)
asl_rows = []
for (name , fn) in ([
        (f"{base_tag_asl} (BCE)" , lambda P : P[base_tag_asl]) ,
        (f"{asl_cfg['tag']} (ASL)" , lambda P : P[asl_cfg["tag"]]) ,
        ("L1 (BCE semua)" , lambda P : l1_mix(P , tags_large_asl)) ,
        ("L1, XLM-R-large s42 diganti versi ASL" , lambda P : l1_mix(P , [asl_cfg["tag"] if (t == base_tag_asl) else t for t in tags_large_asl]))]) :
    prob = fn(all_oof)
    th , pred , cv , fs = evaluate(prob)
    asl_rows.append({"konfigurasi" : name , "cv" : cv , "nested_cv" : nested_threshold_cv(prob) , "std_fold" : float(np.std(fs)) ,
                     **{f"fold{f + 1}" : s for f , s in enumerate(fs)} ,
                     **dict(zip(CFG.short_names , per_label_macro_f1(Y[non_x] , pred[non_x])))})
    if ("diganti" in name) :
        make_submission((fn(all_test) > th).astype(int) , os.path.join(CFG.output_dir , "submission_ASL_replace.csv"))
asl_df = pd.DataFrame(asl_rows).set_index("konfigurasi")
print("Hasil Eksperimen ASL (OOF Non-X) :")
display(asl_df.round(5))
d = asl_df.iloc[1][[f"fold{f + 1}" for f in range(CFG.n_fold)]].values - asl_df.iloc[0][[f"fold{f + 1}" for f in range(CFG.n_fold)]].values
print(f"Model tunggal ASL - BCE : CV {asl_df.iloc[1]['cv'] - asl_df.iloc[0]['cv']:+.5f} | nested {asl_df.iloc[1]['nested_cv'] - asl_df.iloc[0]['nested_cv']:+.5f} | fold membaik {int((d > 0).sum())}/{CFG.n_fold}")
asl_df.to_csv(os.path.join(CFG.output_dir , "asl_experiment.csv"))
print("ASL loss experiment finished successfully!")
