# サンプルデータ

[data-science スキル](../data-science/README.md)を試すためのデータです。スキルを使うだけなら不要です。

作業するプロジェクト（ワークスペース）の外に置き、「`~/data/sample/iris.csv` の品種を分類して」のように、パスを指定してClaudeに頼みます。
各ファイルの内容と向く手法は、[スキルのREADME](../data-science/README.md#試す)にあります。

## 出典

次の5つは、Pythonライブラリ [scikit-learn](https://scikit-learn.org/stable/datasets/toy_dataset.html) に付属するデータを、`data-science/examples/make_sample_data.py` でCSVに書き出したものです。列名と分類名を日本語に変え、値は変えていません。

| ファイル | 元のデータ | 作成者 |
|---|---|---|
| `iris.csv` | Iris（[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris)でも公開） | R. A. Fisher |
| `wine.csv` | [Wine](https://archive.ics.uci.edu/dataset/109/wine)（UCI） | S. Aeberhard, M. Forina |
| `breast_cancer.csv` | [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)（UCI） | W. H. Wolberg, O. L. Mangasarian, W. N. Street |
| `digits.csv` | [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)（UCI）のテスト用データ | E. Alpaydin, C. Kaynak |
| `diabetes.csv` | [Diabetes Data](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html) | B. Efron, T. Hastie, I. Johnstone, R. Tibshirani (2004) "Least Angle Regression" |

再配布や商用利用の前に、それぞれの配布元で利用条件を確かめてください。学習用のデータなので、医療の判断などには使わないでください。

ほかのファイルは、乱数で作った架空のデータです。
