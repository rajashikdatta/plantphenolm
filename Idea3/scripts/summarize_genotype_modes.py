import argparse, json
import pandas as pd

def pick_col(df, names):
    for n in names:
        if n in df.columns:
            return n
    raise ValueError(f"Missing columns. Tried: {names}. Found: {list(df.columns)}")

def parse_candidates(x):
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    s = str(x).strip()
    try:
        return json.loads(s)
    except Exception:
        # try to extract JSON array
        i, j = s.find("["), s.rfind("]")
        if i != -1 and j != -1 and j > i:
            try:
                return json.loads(s[i:j+1])
            except Exception:
                return []
        return []

def topk_hit(gold, cand_list, k):
    cands = [str(c.get("genotype")) for c in (cand_list or [])[:k]]
    return int(str(gold) in cands)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="results_all_modes.csv")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    mode_col = pick_col(df, ["mode"])
    gold_col = pick_col(df, ["gold_genotype", "true_genotype", "gold_label", "gold", "Category", "gold_answer"])
    pred_col = pick_col(df, ["predicted_genotype", "pred_genotype", "pred_label", "pred", "llm_answer"])
    conf_col = pick_col(df, ["confidence", "prob", "score_top1"])
    dec_col  = pick_col(df, ["decision", "commitment"])
    cand_col = pick_col(df, ["candidates", "topk", "top_k", "candidate_list"])

    df[gold_col] = df[gold_col].astype(str).str.strip()
    df[pred_col] = df[pred_col].astype(str).str.strip()
    df[dec_col]  = df[dec_col].astype(str).str.lower().str.strip()
    df[conf_col] = pd.to_numeric(df[conf_col], errors="coerce")

    df["_correct_top1"] = (df[pred_col] == df[gold_col]).astype(int)
    df["_cands"] = df[cand_col].apply(parse_candidates)
    df[f"_hit@{args.k}"] = df.apply(lambda r: topk_hit(r[gold_col], r["_cands"], args.k), axis=1)

    out_rows = []
    for m, g in df.groupby(mode_col):
        n = len(g)
        top1 = g["_correct_top1"].mean() if n else 0.0
        topk = g[f"_hit@{args.k}"].mean() if n else 0.0
        cov = (g[dec_col] == "certain").mean() if n else 0.0
        acc_certain = g.loc[g[dec_col] == "certain", "_correct_top1"].mean()
        acc_certain = float(acc_certain) if pd.notna(acc_certain) else None
        topk_uncertain = g.loc[g[dec_col] == "uncertain", f"_hit@{args.k}"].mean()
        topk_uncertain = float(topk_uncertain) if pd.notna(topk_uncertain) else None

        out_rows.append({
            "mode": m,
            "n": n,
            "top1_acc": float(top1),
            f"top{args.k}_acc": float(topk),
            "coverage_certain": float(cov),
            "acc@certain": acc_certain,
            f"top{args.k}_acc@uncertain": topk_uncertain,
        })

    summary = pd.DataFrame(out_rows).sort_values("mode")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
