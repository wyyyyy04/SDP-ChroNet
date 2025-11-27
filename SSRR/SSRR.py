import pandas as pd
import numpy as np

def merge_and_rank(fi_k562, fi_gm12878, shift_file, out_file, use_metric="shift_norm"):

    df_k562 = pd.read_csv(fi_k562).rename(columns={"importance": "importance_IMR90"})
    df_gm12878 = pd.read_csv(fi_gm12878).rename(columns={"importance": "importance_GM12878"})
    df_shift = pd.read_csv(shift_file)

    df = df_k562.merge(df_gm12878, on="feature", how="inner")
    df = df.merge(df_shift, on="feature", how="inner")

    df["importance_norm"] = df["importance_IMR90"] / df["importance_IMR90"].max()
    df["importance_norm"] = df["importance_norm"].fillna(0)

    if use_metric not in df.columns:
        raise ValueError(f"指定的差异指标 {use_metric} 不在 shift 文件中")
    shift_vals = df[use_metric].astype(float)
    if shift_vals.max() > 0:
        df["shift_norm"] = shift_vals / shift_vals.max()
    else:
        df["shift_norm"] = 0
    df["shift_norm"] = df["shift_norm"].fillna(0)

    df["risk_score"] = df["importance_norm"] * df["shift_norm"]

    df_sorted = df.sort_values("risk_score", ascending=False)

    df_sorted.to_csv(out_file, index=False)

    return df_sorted


if __name__ == "__main__":
    df_candidates = merge_and_rank(
        "/home/featurize/work/shap/KI_K_feature_importance.csv",
        "/home/featurize/work/shap/KI_I_feature_importance.csv",
        "/home/featurize/work/shap/KI_featureshift.csv",
        "/home/featurize/work/shap/KI_cf.csv",
        use_metric="shift_norm"  
    )
