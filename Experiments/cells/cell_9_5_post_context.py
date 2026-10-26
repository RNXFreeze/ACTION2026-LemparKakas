# ========================================
# 9.5 Post-Level Context Smoothing (Eksperimen)
# ========================================
# Taruh sel ini SETELAH "9. Inference" (butuh `best["oof_prob"]` dan `best["test_prob"]`).
# Tidak perlu GPU: hanya memakai probabilitas OOF/test yang sudah ada.
#
# Ide : label sangat ditentukan oleh postingan induk (median purity 92.5%, oracle post-majority 0.9285).
#       Prediksi per komentar dicampur dengan rata-rata prediksi model atas SEMUA komentar di postingan yang sama:
#           p_final = (1 - alpha) * p_komentar + alpha * mean(p_komentar dalam post)
#       alpha dan threshold dipilih per label dari OOF. Karena fold dibagi per post, rata-rata post di OOF
#       hanya berasal dari model yang tidak pernah melihat post tersebut, sama persis dengan kondisi test.
#       Tidak memakai label test; hanya agregasi prediksi model sendiri.

print("Running post-level context smoothing experiment...")
ALPHA_GRID = np.round(np.arange(0.0 , 0.91 , 0.1) , 2)

def post_mean(prob , groups) :
    return pd.DataFrame(prob).groupby(np.asarray(groups)).transform("mean").values.astype(np.float32)

def mix(prob , pm , alpha) :
    return (1 - alpha) * prob + alpha * pm

base_oof , base_test = best["oof_prob"] , best["test_prob"]
oof_pm = post_mean(base_oof , train_groups)
test_pm = post_mean(base_test , test_df["caption_clean"].values)
assert (pd.Series(folds[non_x]).groupby(train_groups[non_x]).nunique().max() == 1) , "Ada post yang tersebar di >1 fold"

def fit_alpha_th(mask , per_label = True) :
    fids = folds[mask]
    curves = []
    for (a) in (ALPHA_GRID) :
        p = mix(base_oof[mask] , oof_pm[mask] , a)
        curves.append(np.stack([np.mean([macro_f1_curve(Y[mask][fids == f , k] , p[fids == f , k]) for f in np.unique(fids)] , axis = 0) for k in range(9)]))
    curves = np.stack(curves)
    if (per_label) :
        flat = curves.transpose(1 , 0 , 2).reshape(9 , -1).argmax(1)
        ai , ti = np.unravel_index(flat , curves.shape[::2])
    else :
        ai = np.full(9 , int(np.argmax(curves.max(axis = 2).mean(axis = 1))))
        ti = curves[ai[0]].argmax(axis = 1)
    return ALPHA_GRID[ai] , CFG.th_grid[ti]

def nested_eval(per_label) :
    pred , chosen = np.zeros_like(Y) , []
    for (f) in (range(CFG.n_fold)) :
        trn , val = (folds != f) & non_x , (folds == f) & non_x
        a , th = fit_alpha_th(trn , per_label)
        pred[val] = (mix(base_oof[val] , oof_pm[val] , a) > th).astype(int)
        chosen.append(a)
    fs = [mean_colwise_macro_f1(Y[(folds == f) & non_x] , pred[(folds == f) & non_x]) for f in range(CFG.n_fold)]
    return pred , fs , np.array(chosen)

t0 = time.time()
base_pred = np.zeros_like(Y)
for (f) in (range(CFG.n_fold)) :
    trn , val = (folds != f) & non_x , (folds == f) & non_x
    th , _ = find_best_thresholds(Y[trn] , base_oof[trn] , folds[trn])
    base_pred[val] = (base_oof[val] > th).astype(int)
base_fs = [mean_colwise_macro_f1(Y[(folds == f) & non_x] , base_pred[(folds == f) & non_x]) for f in range(CFG.n_fold)]
pl_pred , pl_fs , pl_alpha = nested_eval(per_label = True)
gl_pred , gl_fs , gl_alpha = nested_eval(per_label = False)

comp = pd.DataFrame({
    "baseline (nested)" : per_label_macro_f1(Y[non_x] , base_pred[non_x]) ,
    "post-smooth global alpha (nested)" : per_label_macro_f1(Y[non_x] , gl_pred[non_x]) ,
    "post-smooth per-label alpha (nested)" : per_label_macro_f1(Y[non_x] , pl_pred[non_x])} , index = CFG.targets)
comp.loc["MEAN"] = comp.mean()
display(comp.round(4))
print("Per-Fold (Nested) :")
display(pd.DataFrame({"baseline" : base_fs , "global" : gl_fs , "per_label" : pl_fs} , index = [f"Fold {f + 1}" for f in range(CFG.n_fold)]).round(4).T)
print("Alpha terpilih per fold (per-label) :")
display(pd.DataFrame(pl_alpha , columns = CFG.short_names , index = [f"Outer {f + 1}" for f in range(CFG.n_fold)]))
print(f"Alpha terpilih per fold (global) : {gl_alpha[: , 0].tolist()} | {time.time() - t0:.0f}s")

# Diagnostik : persentase komentar tanpa label (true vs prediksi), per panjang komentar
n_words_nx = train_df["Teks"].str.split().str.len().values[non_x]
bucket_nx = pd.cut(n_words_nx , [0 , 3 , 6 , 10 , 20 , 50 , 100000] , labels = ["<=3" , "4-6" , "7-10" , "11-20" , "21-50" , ">50"])
none_df = pd.DataFrame({
    "true" : pd.Series(Y[non_x].sum(1) == 0).groupby(bucket_nx , observed = False).mean() ,
    "pred baseline" : pd.Series(base_pred[non_x].sum(1) == 0).groupby(bucket_nx , observed = False).mean() ,
    "pred post-smooth" : pd.Series(pl_pred[non_x].sum(1) == 0).groupby(bucket_nx , observed = False).mean()}) * 100
none_df.loc["ALL"] = [(Y[non_x].sum(1) == 0).mean() * 100 , (base_pred[non_x].sum(1) == 0).mean() * 100 , (pl_pred[non_x].sum(1) == 0).mean() * 100]
print("% Komentar Tanpa Label (OOF Non-X) :")
display(none_df.round(1).T)

# Fit final di seluruh OOF non-X -> terapkan ke test (TIDAK menimpa submission_file.csv)
final_alpha , final_th = fit_alpha_th(non_x , per_label = True)
test_post_pred = (mix(base_test , test_pm , final_alpha) > final_th).astype(int)
print("Final Alpha :" , dict(zip(CFG.short_names , final_alpha.tolist())))
print("Final Threshold :" , dict(zip(CFG.short_names , final_th.tolist())))
print(f"Test Rows Without Label : baseline {(best['test_pred'].sum(1) == 0).mean() * 100:.1f}% | post-smooth {(test_post_pred.sum(1) == 0).mean() * 100:.1f}%")
print(f"Test Pred Changed vs Baseline : {(test_post_pred != best['test_pred']).mean() * 100:.2f}% sel")
make_submission(test_post_pred , os.path.join(CFG.output_dir , f"submission_{best_name}_postsmooth.csv"))
comp.to_csv(os.path.join(CFG.output_dir , "post_smoothing_ablation.csv"))
print("Post-level context smoothing finished successfully!")
