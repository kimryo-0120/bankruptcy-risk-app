import json
from pathlib import Path

import altair as alt
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="取引先の倒産リスク判定", layout="wide")


@st.cache_resource(show_spinner="モデルを準備しています（初回だけ1分ほどかかります）")
def load_model():
    if not (BASE / "model" / "model.txt").exists():
        # デプロイ先では初回起動時にデータを取得して学習する（乱数は固定しているので毎回同じモデルになる）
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


def pct_to_value(f, pct):
    q = f["quantiles"]
    return float(np.interp(pct, np.arange(101), q))


def value_to_pct(f, v):
    q = np.array(f["quantiles"])
    # 同じ値が続く区間があるので、両側から見て真ん中をとる
    lo = np.searchsorted(q, v, side="left")
    hi = np.searchsorted(q, v, side="right")
    return float(np.clip((lo + hi) / 2, 0, 100))


def predict(df):
    X = df[COLS].astype(float)
    p = booster.predict(X)
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]  # 最後の列はベース値
    return p, pd.DataFrame(contrib, columns=COLS, index=df.index)


def judge(p, th):
    return "要注意" if p >= th else "通常"


def tradeoff(th):
    pred = test_scores["p"] >= th
    y = test_scores["y"] == 1
    caught = int((pred & y).sum())
    return {
        "倒産企業のうち拾えた割合": caught / y.sum(),
        "要注意にした会社のうち実際に倒産した割合": caught / max(pred.sum(), 1),
        "要注意にした会社の割合": pred.mean(),
        "見逃し件数": int((~pred & y).sum()),
    }


def factor_chart(contrib_row):
    d = pd.DataFrame({"指標": [LABEL[c] for c in COLS], "影響": contrib_row.values})
    d = d.reindex(d["影響"].abs().sort_values(ascending=False).index).head(8)
    d["向き"] = np.where(d["影響"] > 0, "リスクを上げた", "リスクを下げた")
    return (
        alt.Chart(d)
        .mark_bar()
        .encode(
            x=alt.X("影響:Q", title="リスクへの影響（対数オッズ）"),
            y=alt.Y("指標:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, labelFontSize=12)),
            color=alt.Color("向き:N", scale=alt.Scale(domain=["リスクを上げた", "リスクを下げた"],
                                                     range=["#c0504d", "#4f81bd"]),
                            legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["指標", alt.Tooltip("影響:Q", format=".2f")],
        )
        .properties(height=alt.Step(30))
    )


def factor_text(contrib_row, values_pct):
    up = contrib_row[contrib_row > 0].sort_values(ascending=False).head(3)
    lines = []
    for c in up.index:
        lines.append(f"- {LABEL[c]}（全企業中 {values_pct[c]:.0f} パーセンタイル）")
    return "\n".join(lines) if lines else "- 特になし"


# ---- サイドバー ----
st.sidebar.header("判定の基準")
default_th = meta["threshold"]
if "th" not in st.session_state:
    st.session_state.th = round(default_th * 100, 1)
th_pct = st.sidebar.slider(
    "要注意とするリスクスコア（%）", 0.5, 20.0, step=0.1, key="th",
    help="下げるほど倒産企業を拾いやすくなるが、要注意の会社も増える",
)
th = th_pct / 100
t = tradeoff(th)
st.sidebar.markdown("**この基準をテストデータに当てはめると**")
st.sidebar.write(f"倒産企業のうち拾えた割合: {t['倒産企業のうち拾えた割合']:.0%}")
st.sidebar.write(f"見逃し: {t['見逃し件数']} 社 / {int(test_scores['y'].sum())} 社")
st.sidebar.write(f"要注意にした会社の割合: {t['要注意にした会社の割合']:.1%}")
st.sidebar.write(f"要注意のうち実際に倒産: {t['要注意にした会社のうち実際に倒産した割合']:.0%}")
st.sidebar.button("初期値に戻す", on_click=lambda: st.session_state.update(th=round(default_th * 100, 1)))
st.sidebar.caption(f"初期値 {default_th*100:.1f}% は、学習データで倒産企業の{meta['target_recall']:.0%}以上を拾える水準として決めた値")

# ---- 本体 ----
st.title("取引先の倒産リスク判定")
st.write("財務指標から倒産リスクの目安を出し、どの指標がリスクを押し上げているかを表示します。"
         "与信チェックで優先して確認する取引先を絞り込む用途を想定しています。")
st.caption("台湾上場企業（1999〜2009年）の公開データで学習した学習用のデモです。実際の与信判断には使わないでください。")

tab1, tab2, tab3 = st.tabs(["1社を判定", "CSVで一括判定", "このモデルについて"])

with tab1:
    st.write("各指標が全企業の中でどのくらいの位置にあるかを、パーセンタイル（0 = 最も低い、100 = 最も高い）で入力してください。")
    st.caption("このデータセットの指標は0〜1に正規化されており、実際の比率（%）では入力できないため、順位で入力する形にしています。")

    presets = {"平均的な会社": None, "財務が悪化している会社の例": "bad", "財務が健全な会社の例": "good"}
    preset = st.radio("初期値", list(presets), horizontal=True)
    pcts = {}
    left, right = st.columns(2)
    for i, f in enumerate(FEATS):
        if presets[preset] == "bad":
            init = f["pct_bankrupt"]
        elif presets[preset] == "good":
            init = 80 if f["higher_is_safer"] else 20
        else:
            init = 50
        col = left if i % 2 == 0 else right
        if abs(f["pct_healthy"] - f["pct_bankrupt"]) < 10:
            name = f["label"]  # 存続企業と倒産企業でほとんど差がない指標は向きを書かない
        else:
            name = f"{f['label']}（{'高いほど安全' if f['higher_is_safer'] else '低いほど安全'}）"
        pcts[f["col"]] = col.slider(
            name, 0, 100, int(init), key=f"{preset}_{f['col']}",
            help=f"存続企業の中央値: {f['pct_healthy']} / 倒産企業の中央値: {f['pct_bankrupt']}",
        )

    row = pd.DataFrame([{f["col"]: pct_to_value(f, pcts[f["col"]]) for f in FEATS}])
    p, contrib = predict(row)
    p = float(p[0])

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("リスクスコア", f"{p*100:.1f}%")
    c2.metric("判定", judge(p, th))
    c3.metric("全体の倒産率", f"{meta['base_rate']*100:.1f}%")
    if p >= th:
        st.warning(f"リスクスコアが基準（{th_pct:.1f}%）以上です。決算書の確認や与信枠の見直しを検討してください。")
    else:
        st.info(f"リスクスコアは基準（{th_pct:.1f}%）未満です。")

    a, b = st.columns([3, 2])
    a.altair_chart(factor_chart(contrib.iloc[0]), width="stretch")
    b.markdown("**リスクを押し上げている指標**")
    b.markdown(factor_text(contrib.iloc[0], pcts))
    b.caption("グラフはこの会社の判定に各指標がどれだけ効いたかを示します（LightGBM の SHAP 値）。")

with tab2:
    st.write("12指標の列を持つ CSV をアップロードすると、まとめて判定してリスクの高い順に並べます。")
    with st.expander("CSV の形式"):
        st.write("1行1社。列名は英語の指標名か、日本語の表示名のどちらでも読み込めます。値はデータセットと同じ0〜1の正規化済みの値です。"
                 "「会社ID」列があれば一覧に表示します。")
        st.dataframe(pd.DataFrame({"列名（英語）": COLS, "表示名": [LABEL[c] for c in COLS]}), hide_index=True)
    sample_path = BASE / "sample" / "sample_companies.csv"
    st.download_button("サンプル CSV をダウンロード", sample_path.read_bytes(), "sample_companies.csv", "text/csv")

    up = st.file_uploader("CSV を選択", type="csv")
    use_sample = st.checkbox("サンプル（テストデータの30社）で試す")
    df = None
    if up is not None:
        df = pd.read_csv(up)
    elif use_sample:
        df = pd.read_csv(sample_path)

    if df is not None:
        df = df.rename(columns={v: k for k, v in LABEL.items()})
        df.columns = [c.strip() for c in df.columns]
        missing = [c for c in COLS if c not in df.columns]
        if missing:
            st.error("次の列が見つかりません: " + "、".join(LABEL[c] for c in missing))
        else:
            if "会社ID" not in df.columns:
                df.insert(0, "会社ID", [f"{i+1:03d}" for i in range(len(df))])
            p, contrib = predict(df)
            res = pd.DataFrame({"会社ID": df["会社ID"], "リスクスコア(%)": (p * 100).round(1),
                                "判定": [judge(x, th) for x in p]})
            res["主な要因"] = [
                "、".join(LABEL[c] for c in contrib.loc[i][contrib.loc[i] > 0].sort_values(ascending=False).head(2).index)
                for i in df.index
            ]
            if "実際の結果" in df.columns:
                res["実際の結果"] = df["実際の結果"]
            res = res.sort_values("リスクスコア(%)", ascending=False)

            n_flag = int((res["判定"] == "要注意").sum())
            st.write(f"{len(res)} 社中 {n_flag} 社が要注意です。")
            st.dataframe(res, hide_index=True, width="stretch")
            st.download_button("結果を CSV で保存", res.to_csv(index=False).encode("utf-8-sig"),
                               "risk_result.csv", "text/csv")

            if "実際の結果" in res.columns:
                hit = ((res["判定"] == "要注意") & (res["実際の結果"] == "倒産")).sum()
                total = (res["実際の結果"] == "倒産").sum()
                st.caption(f"答え合わせ: 実際に倒産した {total} 社のうち {hit} 社を要注意にできています。")

            st.markdown("**1社ずつ詳しく見る**")
            pick = st.selectbox("会社ID", res["会社ID"])
            i = df.index[df["会社ID"] == pick][0]
            pct_row = {c: value_to_pct(f, df.loc[i, c]) for c, f in zip(COLS, FEATS)}
            a, b = st.columns([3, 2])
            a.altair_chart(factor_chart(contrib.loc[i]), width="stretch")
            b.metric("リスクスコア", f"{p[df.index.get_loc(i)]*100:.1f}%")
            b.markdown("**リスクを押し上げている指標**")
            b.markdown(factor_text(contrib.loc[i], pct_row))

with tab3:
    cv, te, full = meta["cv"], meta["test"], meta["test_full_features"]
    st.subheader("データ")
    st.write(f"台湾経済新報（TEJ）の1999〜2009年の上場企業データ 6,819 社（うち倒産 220 社、{meta['base_rate']:.1%}）。"
             "95個の財務指標のうち、入力しやすさを考えて12指標を使っています。")
    st.markdown("出典: Taiwanese Bankruptcy Prediction [Dataset]. (2020). UCI Machine Learning Repository. "
                "https://doi.org/10.24432/C5004D （CC BY 4.0）")

    st.subheader("モデルと評価")
    st.write("LightGBM（勾配ブースティング決定木）。学習用とテスト用に 8:2 で分け、しきい値は学習用データの5分割交差検証で決めました。")
    st.write(f"倒産企業は全体の約3%しかないため、全社を「存続」と答えるだけで正解率は {meta['all_healthy_accuracy']:.1%} になります。"
             "そこで正解率ではなく、倒産企業をどれだけ拾えたか（Recall）を重視しています。"
             "取引先の倒産を見逃したときの損失は、健全な会社を念のため確認する手間よりずっと大きいためです。")
    tbl = pd.DataFrame({
        "": ["PR-AUC", "ROC-AUC", "Recall（倒産を拾えた割合）", "Precision（要注意のうち実際に倒産）", "要注意にした割合"],
        "交差検証（学習用）": [cv["pr_auc"], cv["roc_auc"], cv["recall"], cv["precision"], cv["flag_rate"]],
        "テスト用（12指標）": [te["pr_auc"], te["roc_auc"], te["recall"], te["precision"], te["flag_rate"]],
        "参考: テスト用（全95指標）": [full["pr_auc"], full["roc_auc"], full["recall"], full["precision"], full["flag_rate"]],
    })
    st.dataframe(tbl, hide_index=True)
    st.write(f"テスト用 {meta['n_test']} 社では、倒産 {te['tp'] + te['fn']} 社のうち {te['tp']} 社を要注意にでき、見逃しは {te['fn']} 社でした。"
             f"一方で要注意にした会社のうち実際に倒産したのは約{te['precision']:.0%}なので、"
             "「要注意 = 倒産する」ではなく「優先して確認する先」という使い方になります。")

    st.subheader("限界")
    st.markdown(
        "- 台湾の上場企業・2000年代のデータなので、日本の企業や現在の環境にそのまま当てはまるとは限りません\n"
        "- 指標は元データの段階で0〜1に正規化されており、決算書の数値をそのまま入れることはできません\n"
        "- 業種や企業規模の違いは考慮していません"
    )
