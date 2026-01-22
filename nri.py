import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import seaborn as sns


ARR1D = np.ndarray[tuple[int], np.dtype[np.float64]]


# ==========================================
# 1. 工具函数：手动计算 NRI
# ==========================================
def calc_prob_gt(new: np.ndarray, old: np.ndarray, epsilon: float = 0) -> np.floating:
    """
    计算 P(New > Old)
    """
    diffs = new - old
    return np.mean((diffs > epsilon))


def nri(
    y_true: np.ndarray,
    y_pred_old: np.ndarray,
    y_pred_new: np.ndarray,
    epsilon: float = 1e-7,
) -> np.floating:
    """
    如果y_pred_new和y_pred_old是连续的预测概率，则计算连续型NRI
    如果y_pred_new和y_pred_old是分类预测（0或1），则计算分类型NRI
    """
    event_idx = np.where(y_true == 1)[0]
    nonevent_idx = np.where(y_true == 0)[0]

    n_up_event = calc_prob_gt(y_pred_new[event_idx], y_pred_old[event_idx], epsilon)
    n_down_event = calc_prob_gt(y_pred_old[event_idx], y_pred_new[event_idx], epsilon)

    n_down_nonevent = calc_prob_gt(
        y_pred_old[nonevent_idx], y_pred_new[nonevent_idx], epsilon
    )
    n_up_nonevent = calc_prob_gt(
        y_pred_new[nonevent_idx], y_pred_old[nonevent_idx], epsilon
    )
    nri_event = (n_up_event - n_down_event) / len(event_idx)
    nri_nonevent = (n_down_nonevent - n_up_nonevent) / len(nonevent_idx)

    nri_categorical = nri_event + nri_nonevent
    return nri_categorical


def get_two_nri(
    y_true: np.ndarray,
    y_pred_old: np.ndarray,
    y_pred_new: np.ndarray,
    cutoff: float = 0.2,
) -> tuple[np.floating, np.floating]:
    """
    计算分类型 NRI 和 连续型 NRI
    """
    nri_categorical = nri(
        y_true,
        (y_pred_old > cutoff).astype(int),
        (y_pred_new > cutoff).astype(int),
        epsilon=cutoff,
    )
    nri_continuous = nri(y_true, y_pred_old, y_pred_new)
    return nri_categorical, nri_continuous


def main():
    # ==========================================
    # 1. 随机噪声下的NRI和AUC表现
    # ==========================================
    np.random.seed(0)
    n_repeats = 10
    res = []
    for nsample in tqdm(range(10, 110, 10)):
        for i in tqdm(range(n_repeats), leave=False):
            y_true = np.random.randint(0, 2, size=nsample)
            y_pred_old = np.random.rand(nsample)
            y_pred_new = np.random.rand(nsample)
            auc_old = roc_auc_score(y_true, y_pred_old)
            auc_new = roc_auc_score(y_true, y_pred_new)
            nri_cat, nri_cont = get_two_nri(y_true, y_pred_old, y_pred_new, cutoff=0.5)
            res.append(
                {
                    "nsample": nsample,
                    "auc_old": auc_old,
                    "auc_new": auc_new,
                    "nri_cat": nri_cat,
                    "nri_cont": nri_cont,
                }
            )
    res = pd.DataFrame.from_records(res)
    res["auc_diff"] = res["auc_new"] - res["auc_old"]
    res_melt = res.melt(
        id_vars=["nsample"],
        value_vars=["auc_diff", "nri_cat", "nri_cont"],
        var_name="metric",
        value_name="value",
    )
    g = sns.relplot(res_melt, x="nsample", y="value", hue="metric", kind="line")
    g.savefig("nri_random_noise_analysis.png")
    return

    # ==========================================
    # 2. 数据生成
    # ==========================================
    np.random.seed(42)
    N = 2000
    # 基础变量 X1 (强相关)
    X1 = np.random.normal(0, 1, N)
    # 有效标志物 X2 (中等相关)
    X2 = np.random.normal(0, 1, N)
    # 噪声变量 X_noise (完全随机)
    X_noise = np.random.normal(0, 1, N)

    # 构建真实标签 (Logit 模型)
    # Logit = 1.5*X1 + 0.8*X2 + 误差
    logits = 1.5 * X1 + 0.8 * X2 + np.random.normal(0, 0.5, N)
    probs = 1 / (1 + np.exp(-logits))
    y = (probs > 0.5).astype(int)  # 生成 0/1 标签

    # 划分训练集和测试集
    df = pd.DataFrame({"X1": X1, "X2": X2, "X_noise": X_noise, "y": y})
    train, test = train_test_split(df, test_size=0.5, random_state=42)

    # ==========================================
    # 3. 模型训练与评估
    # ==========================================
    # 模型 A: 基准模型 (只用 X1)
    model_base = LogisticRegression()
    model_base.fit(train[["X1"]], train["y"])
    pred_base = model_base.predict_proba(test[["X1"]])[:, 1]

    # 模型 B: 真实提升 (X1 + X2)
    model_real = LogisticRegression()
    model_real.fit(train[["X1", "X2"]], train["y"])
    pred_real = model_real.predict_proba(test[["X1", "X2"]])[:, 1]

    # 模型 C: 噪声模型 (X1 + Noise)
    model_noise = LogisticRegression()
    model_noise.fit(train[["X1", "X_noise"]], train["y"])
    pred_noise = model_noise.predict_proba(test[["X1", "X_noise"]])[:, 1]

    # ==========================================
    # 4. 计算指标并打印
    # ==========================================
    print(
        f"{'比较场景':<20} | {'AUC':<10} | {'AUC 增量':<10} | {'分类型 NRI':<12} | {'连续型 NRI':<12}"
    )
    print("-" * 85)

    cutoff = 0.2

    # 场景 1: 真实提升 vs 基准
    auc_base = roc_auc_score(test["y"], pred_base)
    auc_real = roc_auc_score(test["y"], pred_real)
    nri_cat_real, nri_cont_real = get_two_nri(
        test["y"].values, pred_base, pred_real, cutoff=cutoff
    )
    print(
        f"{'真实提升 (Real)':<20} | {auc_real:.4f}     | {auc_real - auc_base:+.4f}     | {nri_cat_real:+.4f}       | {nri_cont_real:+.4f}"
    )

    # 场景 2: 噪声模型 vs 基准
    auc_noise = roc_auc_score(test["y"], pred_noise)
    nri_cat_noise, nri_cont_noise = get_two_nri(
        test["y"].values, pred_base, pred_noise, cutoff=cutoff
    )
    print(
        f"{'噪声干扰 (Noise)':<20} | {auc_noise:.4f}     | {auc_noise - auc_base:+.4f}     | {nri_cat_noise:+.4f}       | {nri_cont_noise:+.4f}"
    )
    print(f"\n基准模型 AUC: {auc_base:.4f}")


if __name__ == "__main__":
    main()
