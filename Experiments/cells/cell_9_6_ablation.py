# ========================================
# 9.6 Ablation Study (Untuk Technical Report)
# ========================================
# Taruh di PALING AKHIR notebook (setelah 10.2 / sel 9.5). Hanya CPU, tidak melatih transformer.
# A. Kontribusi tiap backbone : blend aturan S5 (TF-IDF 0.2 + sisanya rata per run) dengan satu komponen dikeluarkan.
# B. Kontribusi tiap tahap cleaning : TF-IDF + LR dilatih ulang 5-fold pada teks dengan tahap cleaning berbeda.

print("Running ablation study...")
t_abl = time.time()

# ---------- A. Ablasi backbone (aturan bobot S5, tanpa pencarian bobot) ----------
run_tags = [r["tag"] for r in runs_cfg]
tag_group = {r["tag"] : r["group"] for r in runs_cfg}

def s5_blend(tags , use_tfidf = True) :
    w_tf = CFG.tfidf_weight_equal if (use_tfidf) else 0.0
    prob = w_tf * all_oof["tfidf"] if (use_tfidf) else 0.0
    if (len(tags) > 0) :
        prob = prob + sum(((1 - w_tf) / len(tags)) * all_oof[t] for t in tags)
    return prob

abl_rows = []
def add_row(name , prob) :
    _ , pred , cv , fs = evaluate(prob)
    abl_rows.append({"konfigurasi" : name , "cv" : cv , "nested_threshold_cv" : nested_threshold_cv(prob) , "std_fold" : float(np.std(fs)) ,
                     **dict(zip(CFG.short_names , per_label_macro_f1(Y[non_x] , pred[non_x])))})

add_row("S5 lengkap (TF-IDF + semua run)" , s5_blend(run_tags))
add_row("- tanpa TF-IDF" , s5_blend(run_tags , use_tfidf = False))
for (g) in (groups) :
    add_row(f"- tanpa {g}" , s5_blend([t for t in run_tags if (tag_group[t] != g)]))
add_row("TF-IDF saja" , all_oof["tfidf"])
for (g) in (groups) :
    add_row(f"{g} saja (rata-rata seed)" , all_oof[g])
abl_backbone = pd.DataFrame(abl_rows).set_index("konfigurasi")
base_cv = abl_backbone.loc["S5 lengkap (TF-IDF + semua run)" , "cv"]
abl_backbone.insert(1 , "delta_cv_vs_lengkap" , abl_backbone["cv"] - base_cv)
print("A. Ablasi Backbone (OOF Non-X, threshold dituning per label) :")
display(abl_backbone.round(4))
print(f"A selesai | {time.time() - t_abl:.0f}s")

# ---------- B. Ablasi tahap cleaning (TF-IDF + LR, 5-fold, tanpa cache) ----------
def minimal_clean(text) :
    return re.sub(r"\s+" , " " , text.lower()).strip() if (isinstance(text , str)) else ""

def stage2_custom(text_s1 , use_caesar , slang_dict) :
    out = []
    for (tok) in (TOKEN_RE.findall(text_s1)) :
        if (tok[0].isalpha()) :
            if (use_caesar) :
                tok = decoder(tok)
            tok = slang_dict.get(tok , tok)
        out.append(tok)
    return re.sub(r"\s+" , " " , "".join(out)).strip()

def tfidf_oof_only(comments , captions) :
    oof = np.zeros((len(train_df) , 9) , dtype = np.float32)
    for (fold) in (range(CFG.n_fold)) :
        trn_idx , val_idx = np.where(folds != fold)[0] , np.where(folds == fold)[0]
        vecs = build_tfidf(comments[trn_idx] , captions[trn_idx])
        X_trn = transform_tfidf(vecs , comments[trn_idx] , captions[trn_idx])
        X_val = transform_tfidf(vecs , comments[val_idx] , captions[val_idx])
        for (k) in (range(9)) :
            clf = LogisticRegression(C = CFG.tfidf_C , max_iter = 3000 , class_weight = "balanced" , solver = "liblinear")
            clf.fit(X_trn , Y[trn_idx , k])
            oof[val_idx , k] = clf.predict_proba(X_val)[: , 1]
        del X_trn , X_val , vecs
        gc.collect()
    return oof

raw_cap = train_df["Judul_Caption"]
cap_s1 = raw_cap.map(lambda c : caption_s1.get(c , "") if (isinstance(c , str)) else "")
variants = {
    "1. Minimal (lowercase saja)" : (train_df["Teks"].map(minimal_clean) , raw_cap.map(minimal_clean)) ,
    "2. + Normalisasi tahap 1 (unicode, homoglyph, leetspeak, dll.)" : (train_s1 , cap_s1) ,
    "3. + Caesar decoder" : (train_s1.map(lambda s : stage2_custom(s , True , {})) , cap_s1.map(lambda s : stage2_custom(s , True , {}))) ,
    "4. + Kamus slang" : (train_s1.map(lambda s : stage2_custom(s , True , SLANG_BASE)) , cap_s1.map(lambda s : stage2_custom(s , True , SLANG_BASE)))}
clean_rows = []
for (name , (com , cap)) in (variants.items()) :
    t0 = time.time()
    oof_v = tfidf_oof_only(com.values , cap.values)
    _ , sth , _ , sc = score_probs(Y[non_x] , oof_v[non_x])
    clean_rows.append({"tahap" : name , "tfidf_cv" : sth , **dict(zip(CFG.short_names , sc))})
    print(f"{name} | CV {sth:.5f} | {time.time() - t0:.0f}s")
_ , sth , _ , sc = score_probs(Y[non_x] , oof_preds["tfidf"][non_x])
clean_rows.append({"tahap" : "5. + Kamus bahasa daerah (= pipeline final)" if (regional_slang) else "5. Pipeline final" , "tfidf_cv" : sth , **dict(zip(CFG.short_names , sc))})
abl_clean = pd.DataFrame(clean_rows).set_index("tahap")
abl_clean.insert(1 , "delta_vs_tahap_sebelumnya" , abl_clean["tfidf_cv"].diff())
print("B. Ablasi Tahap Cleaning (TF-IDF + LR, OOF Non-X, @best-th) :")
display(abl_clean.round(4))

abl_backbone.to_csv(os.path.join(CFG.output_dir , "ablation_backbone.csv"))
abl_clean.to_csv(os.path.join(CFG.output_dir , "ablation_cleaning.csv"))
print(f"Ablation study finished successfully! | Total {time.time() - t_abl:.0f}s")
