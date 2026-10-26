# ========================================
# 9.7 Kandidat Ensemble Bobot Tetap (Tanpa Pencarian Bobot)
# ========================================
# Taruh di PALING AKHIR notebook resume 10 run (setelah 10.1/10.2, sebelum sel backup). Hanya CPU.
# Semua kandidat memakai bobot yang ditetapkan SEBELUM melihat skor -> nested-threshold CV = nested penuh (jujur).

print("Evaluating fixed-weight ensemble candidates...")
t0 = time.time()
tag_group = {r["tag"] : r["group"] for r in runs_cfg}
tag_seed = {r["tag"] : r["seed"] for r in runs_cfg}
tags_all = [r["tag"] for r in runs_cfg]
tags_8 = [t for t in tags_all if not ((tag_group[t] == "xlm-roberta-large") and (tag_seed[t] in (7 , 2026)))]
tags_large = [t for t in tags_all if (tag_group[t] in ("indobert-large-p1" , "xlm-roberta-large"))]

def fixed_blend(P , tags , w_tf) :
    out = w_tf * P["tfidf"] if (w_tf > 0) else 0.0
    return out + sum(((1 - w_tf) / len(tags)) * P[t] for t in tags)

def group_blend(P , w_tf) :
    return w_tf * P["tfidf"] + sum(((1 - w_tf) / len(groups)) * P[g] for g in groups)

fixed_cands = {
    "S5_10" : ("S5 10 run: TF-IDF 0.2 + rata semua run" , lambda P : fixed_blend(P , tags_all , 0.2)) ,
    "S5_8" : ("S5 8 run (tanpa seed XLM-R-large baru)" , lambda P : fixed_blend(P , tags_8 , 0.2)) ,
    "L1" : ("L1: TF-IDF 0.2 + rata 6 run large" , lambda P : fixed_blend(P , tags_large , 0.2)) ,
    "L2" : ("L2: TF-IDF 0.1 + rata 6 run large" , lambda P : fixed_blend(P , tags_large , 0.1)) ,
    "L3" : ("L3: rata 6 run large (tanpa TF-IDF)" , lambda P : fixed_blend(P , tags_large , 0.0)) ,
    "G" : ("G: TF-IDF 0.2 + rata per backbone" , lambda P : group_blend(P , 0.2))}
print(f"Run large : {tags_large}")

fixed_rows = []
for (key , (desc , fn)) in (fixed_cands.items()) :
    prob = fn(all_oof)
    th , pred , cv , fs = evaluate(prob)
    nested = nested_threshold_cv(prob)
    tpred = (fn(all_test) > th).astype(int)
    make_submission(tpred , os.path.join(CFG.output_dir , f"submission_{key}.csv"))
    fixed_rows.append({"kandidat" : key , "deskripsi" : desc , "cv" : cv , "nested_cv (jujur)" : nested , "std_fold" : float(np.std(fs)) ,
                       "min_fold" : float(np.min(fs)) , "oof_tanpa_label_%" : (pred[non_x].sum(1) == 0).mean() * 100 ,
                       "test_tanpa_label_%" : (tpred.sum(1) == 0).mean() * 100 ,
                       **dict(zip(CFG.short_names , per_label_macro_f1(Y[non_x] , pred[non_x])))})
fixed_df = pd.DataFrame(fixed_rows).set_index("kandidat").sort_values("nested_cv (jujur)" , ascending = False)
print("Kandidat Bobot Tetap (urut nested CV) :")
display(fixed_df.round(5))
print("Pembanding dari sel 8.1 (bobot dicari, nested optimis) :" , {n : (round(r["cv"] , 5) , round(r["nested_cv"] , 5)) for n , r in results.items()})
fixed_df.to_csv(os.path.join(CFG.output_dir , "fixed_weight_candidates.csv"))
print(f"File submisi : {[f'submission_{k}.csv' for k in fixed_cands]} | {time.time() - t0:.0f}s")
print("Fixed-weight candidates finished successfully!")
