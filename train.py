# 倒産リスク判定モデルの学習
# python train.py で model/ 以下を作り直す
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)

SEED = 42
TARGET_RECALL = 0.80  # 倒産企業の8割以上を拾えるしきい値にする

# 入力しやすさを優先して12指標に絞った（全95指標とのPR-AUC差は0.03程度）
FEATURES = {
    "Persistent EPS in the Last Four Seasons": "直近4四半期のEPS",
    "Borrowing dependency": "借入依存度",
    "Retained Earnings to Total Assets": "利益剰余金 / 総資産",
    "ROA(B) before interest and depreciation after tax": "ROA（総資産利益率）",
    "Debt ratio %": "負債比率（負債 / 総資産）",
    "Quick Ratio": "当座比率",
    "Cash/Total Assets": "現預金 / 総資産",
    "Accounts Receivable Turnover": "売上債権回転率",
    "Interest-bearing debt interest rate": "有利子負債の利子率",
    "Total Asset Turnover": "総資産回転率",
    "Working Capital to Total Assets": "運転資本 / 総資産",
    "CFO to Assets": "営業CF / 総資産",
}

PARAMS = dict(
    n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=SEED, verbose=-1,
)


DATA_URL = "https://archive.ics.uci.edu/static/public/572/taiwanese+bankruptcy+prediction.zip"
BASE = Path(__file__).parent


def download_data():
    # リポジトリにはデータを置かず、初回に UCI から取得する
    path = BASE / "data" / "data.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extract("data.csv", path.parent)
    return path


def load():
    df = pd.read_csv(download_data())
    df.columns = [c.strip() for c in df.columns]
    y = df.pop("Bankrupt?")
    return df, y


def threshold_for_recall(y, p, target):
    # recallが目標を下回らない範囲で一番高いしきい値
    for th in np.unique(np.round(p, 4))[::-1]:
        if recall_score(y, p >= th) >= target:
            return float(th)
    return 0.0


def scores(y, p, th):
    pred = p >= th
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "pr_auc": round(average_precision_score(y, p), 3),
        "roc_auc": round(roc_auc_score(y, p), 3),
        "recall": round(recall_score(y, pred), 3),
        "precision": round(precision_score(y, pred), 3),
        "flag_rate": round(float(pred.mean()), 3),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def main():
    X, y = load()
    cols = list(FEATURES)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # しきい値は学習データの交差検証で決める（テストデータは最後の確認だけに使う）
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(lgb.LGBMClassifier(**PARAMS), X_tr[cols], y_tr,
                            cv=cv, method="predict_proba")[:, 1]
    th = threshold_for_recall(y_tr, oof, TARGET_RECALL)

    model = lgb.LGBMClassifier(**PARAMS).fit(X_tr[cols], y_tr)
    p_te = model.predict_proba(X_te[cols])[:, 1]

    # 比較用: 全指標モデルと「全部健全と答える」場合
    full = lgb.LGBMClassifier(**{**PARAMS, "colsample_bytree": 0.6}).fit(X_tr, y_tr)
    p_full = full.predict_proba(X_te)[:, 1]

    out = BASE / "model"
    out.mkdir(exist_ok=True)
    model.booster_.save_model(out / "model.txt")
    # 画面でしきい値を動かしたときの見逃し・空振りの計算に使う
    pd.DataFrame({"p": p_te.round(5), "y": y_te.values}).to_csv(out / "test_scores.csv", index=False)

    feats = []
    for c in cols:
        s = X_tr[c]
        healthy = float(s[y_tr == 0].median())
        bankrupt = float(s[y_tr == 1].median())
        feats.append({
            "col": c,
            "label": FEATURES[c],
            "higher_is_safer": healthy > bankrupt,
            # 画面では「全企業中の位置（パーセンタイル）」で入力してもらうので分位点を持っておく
            "quantiles": [float(v) for v in np.quantile(s, np.linspace(0, 1, 101))],
            "pct_healthy": int(round((s <= healthy).mean() * 100)),
            "pct_bankrupt": int(round((s <= bankrupt).mean() * 100)),
        })

    meta = {
        "features": feats,
        "threshold": th,
        "target_recall": TARGET_RECALL,
        "base_rate": round(float(y.mean()), 4),
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "cv": scores(y_tr, oof, th),
        "test": scores(y_te, p_te, th),
        "test_full_features": scores(y_te, p_full,
                                     threshold_for_recall(y_tr, cross_val_predict(
                                         lgb.LGBMClassifier(**{**PARAMS, "colsample_bytree": 0.6}),
                                         X_tr, y_tr, cv=cv, method="predict_proba")[:, 1],
                                         TARGET_RECALL)),
        "all_healthy_accuracy": round(float((y_te == 0).mean()), 3),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # アプリの一括判定で試せるサンプル（テストデータから30社）
    sample = X_te[cols].copy()
    sample.insert(0, "会社ID", [f"T{i:04d}" for i in sample.index])
    sample["実際の結果"] = np.where(y_te == 1, "倒産", "存続")
    pick = pd.concat([sample[y_te == 1].sample(6, random_state=SEED),
                      sample[y_te == 0].sample(24, random_state=SEED)]).sample(frac=1, random_state=SEED)
    (BASE / "sample").mkdir(exist_ok=True)
    pick.to_csv(BASE / "sample" / "sample_companies.csv", index=False, encoding="utf-8-sig")

    return meta


def report(meta):
    print("threshold", meta["threshold"])
    print("cv  ", meta["cv"])
    print("test", meta["test"])
    print("test(全指標)", meta["test_full_features"])
    print("全部健全と答えた場合の正解率", meta["all_healthy_accuracy"])


if __name__ == "__main__":
    report(main())
