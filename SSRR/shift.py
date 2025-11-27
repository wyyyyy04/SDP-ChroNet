# 分布区域检测脚本（节选：核心修改）
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance, chi2_contingency
from statsmodels.stats.multitest import multipletests
import numpy as np

def cohens_d(x, y):
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    pooled_std = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / max(dof, 1))
    return (np.mean(x) - np.mean(y)) / pooled_std if pooled_std > 0 else 0.0

def iqr(a):
    return np.nanpercentile(a, 75) - np.nanpercentile(a, 25)

def detect_distribution_shift(file1, file2, out_file):
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)
    assert (df1.columns.tolist() == df2.columns.tolist()), "两个文件的列名不一致！"

    features = df1.columns
    rows = []

    for feat in features:
        x = df1[feat].values
        y = df2[feat].values

        # 判二值：全集合仅由 0/1 组成
        unique = np.unique(np.concatenate([x, y]))
        is_binary = np.isin(unique, [0, 1]).all()

        if is_binary:
            p1, p2 = np.mean(x), np.mean(y)
            prop_diff = abs(p1 - p2)
            # 对应统计检验（留存 p 值用于显著性参考）
            table = np.array([[np.sum(x == 1), np.sum(x == 0)],
                              [np.sum(y == 1), np.sum(y == 0)]])
            chi2, p_chi2, _, _ = chi2_contingency(table)

            # 统一的“原始偏移量”
            shift_raw = prop_diff  # = Wasserstein = KS（在二值{0,1}上等价）
            ks_stat = np.nan
            ks_p = np.nan
            wdist = prop_diff      # 若希望列上保持一致，可写入同值；也可保留 NaN
            d = np.nan

        else:
            # 连续特征：Wasserstein + KS + Cohen's d
            ks_stat, ks_p = ks_2samp(x, y)
            wdist = wasserstein_distance(x, y)
            d = cohens_d(x, y)
            prop_diff = np.nan
            p_chi2 = np.nan

            # 稳健尺度：用合并 IQR 缩放，避免量纲不一致
            IQR_pool = iqr(np.concatenate([x, y]))
            denom = IQR_pool if IQR_pool > 0 else (np.nanstd(np.concatenate([x, y])) + 1e-8)
            shift_raw = wdist / (denom + 1e-8)
            # 可选：裁剪上限防极端
            shift_raw = min(shift_raw, 5.0)

        rows.append({
            "feature": feat,
            "is_binary": is_binary,
            "ks_stat": ks_stat,
            "ks_pvalue": ks_p,
            "wasserstein": wdist,
            "cohen_d": d,
            "prop_diff": prop_diff,
            "chi2_pvalue": p_chi2,
            "shift_raw": shift_raw
        })

    df_out = pd.DataFrame(rows)

    # FDR：优先用能提供的 p 值
    pvals = []
    for r in rows:
        if not np.isnan(r["ks_pvalue"]):
            pvals.append(r["ks_pvalue"])
        elif not np.isnan(r["chi2_pvalue"]):
            pvals.append(r["chi2_pvalue"])
        else:
            pvals.append(1.0)
    reject, qvals, _, _ = multipletests(pvals, method="fdr_bh")
    df_out["fdr"] = qvals

    # 组内归一化：连续组 vs 二值组
    df_out["shift_norm"] = 0.0
    for flag in [True, False]:
        mask = df_out["is_binary"] == flag
        vals = df_out.loc[mask, "shift_raw"].astype(float)
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        if np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin:
            df_out.loc[mask, "shift_norm"] = (vals - vmin) / (vmax - vmin)
        else:
            df_out.loc[mask, "shift_norm"] = 0.0

    # 导出（后续你再与 importance_norm 合并计算 risk_score）
    df_out.to_csv(out_file, index=False)
    print(f"已保存 {out_file}")
if __name__ == "__main__":
    detect_distribution_shift(
        "/home/featurize/data/feature/K562/genomics.csv",
        "/home/featurize/data/feature/IMR90/genomics.csv",
        "/home/featurize/work/shap/KI_featureshift.csv"
    )