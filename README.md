# 取引先の倒産リスク判定

財務指標から取引先の倒産リスクの目安を出す Streamlit アプリです。
与信チェックで、先に確認したほうがいい取引先を絞り込むことを想定しています。

- 1社ずつ判定（12指標をスライダーで入力）
- CSV でまとめて判定
- どの指標がリスクを上げているかを表示（LightGBM の SHAP 値）

## ファイル

- app.py：アプリ本体
- train.py：モデルの学習（`python train.py` で model/ を作り直す）
- notebooks/model_selection.ipynb：モデルの比較

データと学習済みモデルはリポジトリに入れていません。アプリの初回起動時（または train.py の実行時）に UCI からデータを取ってきて学習します。

## 実行

```
pip install -r requirements.txt
streamlit run app.py
```

## データ

Taiwanese Bankruptcy Prediction [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5004D （CC BY 4.0）

台湾の上場企業 6,819 社（1999〜2009年）。指標は元データの時点で0〜1に変換されています。

## 注意

学習用のアプリです。台湾の2000年代のデータなので、実際の与信判断には使えません。
