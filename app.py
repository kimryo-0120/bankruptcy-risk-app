import json
from pathlib import Path

import altair as alt
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="取引先の倒産リスク判定")


@st.cache_resource(show_spinner="モデルを準備中（初回は1分くらいかかります）")
def load_model():
    # モデルがなければ学習から行う（デプロイ先の初回起動時）
    if not (BASE / "model" / "model.txt").exists():
        import train
        train.main()
    booster = lgb.Booster(model_file=str(BASE / "model" / "model.txt"))
    meta = json.loads((BASE / "model" / "meta.json").read_text(encoding="utf-8"))
    test = pd.read_csv(BASE / "model" / "test_scores.csv")
    return booster, meta, test


booster, meta, test_scores = load_model()
FEATS = meta["features"]
COLS = [f["col"] for f in FEATS]
LABEL = {f["col"]: f["label"] for f in FEATS}


def predict(df):
    X = df[COLS].astype(float)
    p = booster.predict(X)
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]
    return p, pd.DataFrame(contrib, columns=COLS, index=df.index)


def factor_chart(row):
    d = pd.DataFrame({"指標": [LABEL[c] for c in COLS], "影響": row.values})
    d = d.reindex(d["影響"].abs().sort_values(ascending=False).index).head(8)
    d["向き"] = np.where(d["影響"] > 0, "リスクを上げた", "リスクを下げた")
    return alt.Chart(d).mark_bar().encode(
        x=alt.X("影響:Q", title="リスクへの影響"),
        y=alt.Y("指標:N", sort=None, title=None, axis=alt.Axis(labelLimit=240)),
        color=alt.Color("向き:N", scale=alt.Scale(domain=["リスクを上げた", "リスクを下げた"],
                                                 range=["#c0504d", "#4f81bd"]),
                        legend=alt.Legend(title=None, orient="bottom")),
    ).properties(height=alt.Step(28))


# サイドバー：要注意にするラインを変えられるようにする
st.sidebar.header("判定の基準")
th_pct = st.sidebar.slider("要注意にするリスクスコア（%）", 0.5, 20.0, round(meta["threshold"] * 100, 1), 0.1)
th = th_pct / 100
pred = test_scores["p"] >= th
y = test_scores["y"] == 1
st.sidebar.write(f"テストデータでの倒産企業の検出率：{(pred & y).sum() / y.sum():.0%}")
st.sidebar.write(f"要注意になる会社の割合：{pred.mean():.1%}")
st.sidebar.caption(f"初期値の{meta['threshold']*100:.1f}%は、倒産企業の8割以上を拾える値")

st.title("取引先の倒産リスク判定")
st.write("財務指標から倒産リスクの目安を出して、どの指標がリスクを上げているかを表示します。")
st.caption("台湾の上場企業（1999〜2009年）の公開データで学習した学習用のアプリです。")

tab1, tab2, tab3 = st.tabs(["1社を判定", "CSVでまとめて判定", "モデルについて"])

with tab1:
    st.write("各指標が全企業の中でどのくらいの位置か（0〜100）を入力してください。")
    st.caption("元データの指標が0〜1に変換されているため、比率ではなく順位で入力する形にしています。")
    bad = st.checkbox("財務が悪い会社の例を入れる")
    pcts = {}
    left, right = st.columns(2)
    for i, f in enumerate(FEATS):
        init = f["pct_bankrupt"] if bad else 50
        col = left if i % 2 == 0 else right
        pcts[f["col"]] = col.slider(f["label"], 0, 100, int(init), key=f"{bad}_{f['col']}")

    row = pd.DataFrame([{f["col"]: float(np.interp(pcts[f["col"]], np.arange(101), f["quantiles"])) for f in FEATS}])
    p, contrib = predict(row)
    p = float(p[0])

    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("リスクスコア", f"{p*100:.1f}%")
    c2.metric("判定", "要注意" if p >= th else "通常")
    st.altair_chart(factor_chart(contrib.iloc[0]), width="stretch")
    st.caption("赤がリスクを上げた指標、青が下げた指標（LightGBM の SHAP 値）")

with tab2:
    st.write("12指標の列が入った CSV をアップロードすると、まとめて判定してリスクが高い順に並べます。")
    sample_path = BASE / "sample" / "sample_companies.csv"
    st.download_button("サンプル CSV", sample_path.read_bytes(), "sample_companies.csv", "text/csv")
    up = st.file_uploader("CSV を選択", type="csv")
    use_sample = st.checkbox("サンプル（テストデータの30社）で試す")
    df = pd.read_csv(up) if up is not None else (pd.read_csv(sample_path) if use_sample else None)

    if df is not None:
        missing = [c for c in COLS if c not in df.columns]
        if missing:
            st.error("列が足りません：" + "、".join(LABEL[c] for c in missing))
        else:
            if "会社ID" not in df.columns:
                df.insert(0, "会社ID", range(1, len(df) + 1))
            p, contrib = predict(df)
            res = pd.DataFrame({
                "会社ID": df["会社ID"],
                "リスクスコア(%)": (p * 100).round(1),
                "判定": np.where(p >= th, "要注意", "通常"),
                "一番効いた指標": [LABEL[contrib.loc[i].idxmax()] for i in df.index],
            })
            if "実際の結果" in df.columns:
                res["実際の結果"] = df["実際の結果"]
            res = res.sort_values("リスクスコア(%)", ascending=False)
            st.write(f"{len(res)}社中 {(res['判定'] == '要注意').sum()}社が要注意")
            st.dataframe(res, hide_index=True)

with tab3:
    te = meta["test"]
    st.write("**データ**")
    st.write("UCI Machine Learning Repository の Taiwanese Bankruptcy Prediction（6,819社、うち倒産220社）。"
             "95個の財務指標から12個を使っています。")
    st.write("出典：https://doi.org/10.24432/C5004D （CC BY 4.0）")
    st.write("**モデル**")
    st.write("LightGBM。学習用とテスト用に8:2で分けています。")
    st.write(f"倒産企業は3%くらいしかなく、全部「存続」と答えても正解率は{meta['all_healthy_accuracy']:.1%}になるので、"
             "正解率ではなく倒産企業をどれだけ拾えたか（Recall）で見ています。")
    st.write(f"テスト用 {meta['n_test']}社での結果：Recall {te['recall']}、Precision {te['precision']}、PR-AUC {te['pr_auc']}")
    st.write("**注意**")
    st.write("台湾の2000年代のデータなので、日本の会社にそのまま当てはまるとは限りません。")
