"""動作確認用のサンプルを作る。乱数による架空のデータと、機械学習でよく使われる定番データを書き出す。

定番データ（iris, wine, breast_cancer, diabetes, digits）は scikit-learn に付属しており、ダウンロードは要らない。

例: python make_sample_data.py 出力フォルダ
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets

CELL = ["半径", "きめ", "周囲長", "面積", "なめらかさ", "緻密さ", "くぼみの深さ", "くぼみの数", "対称性", "フラクタル次元"]
CLASSIC = {  # データ名: (特徴量の列名, 目的変数の列名, 分類名。数値の予測なら None)
    "iris": (["がく片の長さ", "がく片の幅", "花びらの長さ", "花びらの幅"], "品種", ["セトサ", "バーシカラー", "バージニカ"]),
    "wine": (["アルコール", "リンゴ酸", "灰分", "灰分のアルカリ度", "マグネシウム", "総フェノール", "フラバノイド", "非フラバノイドフェノール",
              "プロアントシアニン", "色の濃さ", "色相", "OD280/OD315", "プロリン"], "種類", ["種類A", "種類B", "種類C"]),
    "breast_cancer": ([f"{name}_{kind}" for kind in ("平均", "標準誤差", "最悪値") for name in CELL], "診断", ["悪性", "良性"]),
    "diabetes": (["年齢", "性別コード", "BMI", "平均血圧", "総コレステロール", "LDL", "HDL", "総コレステロールとHDLの比", "中性脂肪（対数）", "血糖値"],
                 "1年後の進行度", None),
    "digits": ([f"画素_{row}_{column}" for row in range(8) for column in range(8)], "数字", [f"数字{i}" for i in range(10)]),
}


def write_classic(out: Path) -> None:
    for name, (columns, target, classes) in CLASSIC.items():
        # diabetes は標準化済みの値が既定なので、元の単位の値を選ぶ
        data = getattr(datasets, f"load_{name}")(**({"scaled": False} if name == "diabetes" else {}))
        df = pd.DataFrame(data.data, columns=columns)
        df[target] = data.target if classes is None else np.array(classes)[data.target]
        df.to_csv(out / f"{name}.csv", index=False)


def write_dates(out: Path, n: int = 5000) -> None:
    rng = np.random.default_rng(1)  # ほかのデータの乱数に影響しないよう、別に用意する
    days = pd.Timestamp("1989-01-08") + pd.to_timedelta(rng.integers(0, 15300, n), unit="D")
    rows = []
    for day, style in zip(days, rng.integers(0, 8, n)):
        y, m, d = day.year, day.month, day.day
        reiwa = day >= pd.Timestamp("2019-05-01")
        era = y - 2018 if reiwa else y - 1988
        rows.append(([f"{'令和' if reiwa else '平成'}{'元' if era == 1 else era}年{m}月{d}日", f"{'R' if reiwa else 'H'}{era}.{m}.{d}",
                      f"{y}年{m}月{d}日", f"{y}/{m}/{d}", f"{y}{m:02d}{d:02d}", f"{y}.{m:02d}.{d:02d}",
                      f"{day:%b} {d}, {y}", f"{d} {day:%B} {y}"][style], f"{y}-{m:02d}-{d:02d}"))
    pd.DataFrame(rows, columns=["元の表記", "標準の表記"]).to_csv(out / "dates.csv", index=False)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("使い方: python make_sample_data.py 出力フォルダ")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    # 1. 顧客の解約（2値分類）: 数値・カテゴリ・日付・欠損・ID・可変長ベクトルを含む
    n = 3000
    months = rng.integers(1, 73, n)
    plan = rng.choice(["ライト", "標準", "プレミアム"], n, p=[.45, .4, .15])
    fee = np.select([plan == "ライト", plan == "標準"], [980, 1980], 3980) + rng.normal(0, 150, n)
    calls = rng.poisson(1.2, n)
    region = rng.choice(["北海道", "関東", "関西", "九州"], n)
    logit = -0.4 - 0.05 * months + 0.75 * calls + 0.9 * (plan == "ライト") * (months < 12) + 0.0002 * fee
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    usage = [np.round(rng.gamma(2, 3 - 1.5 * c, rng.integers(4, 9)), 1).tolist() for c in churn]
    pd.DataFrame({
        "顧客ID": [f"C{i:05d}" for i in range(n)],
        "登録日": (pd.Timestamp("2025-12-31") - pd.to_timedelta(months * 30, unit="D")).strftime("%Y-%m-%d"),
        "契約月数": months, "プラン": plan, "月額": np.where(rng.random(n) < .08, np.nan, fee.round()),
        "問い合わせ回数": calls, "地域": region, "週別利用時間": [json.dumps(u) for u in usage],
        "解約": np.where(churn, "はい", "いいえ"),
    }).to_csv(out / "customers.csv", index=False)

    # 2. 店舗別の日次売上（時系列の回帰）
    days = pd.date_range("2024-01-01", periods=500)
    frames = []
    for k, shop in enumerate(["渋谷店", "梅田店", "博多店"]):
        week = np.array([0, -5, -3, 2, 12, 30, 25])[days.day_of_week]
        temperature = 16 + 11 * np.sin((days.day_of_year - 110) / 365 * 2 * np.pi) + rng.normal(0, 2, 500)
        frames.append(pd.DataFrame({"日付": days, "店舗": shop, "気温": temperature.round(1),
                                    "売上": (100 + 25 * k + week + 1.2 * temperature + rng.normal(0, 6, 500)).round(1)}))
    pd.concat(frames).to_csv(out / "sales.csv", index=False)

    # 3. 8×8の小さな画像（多クラス分類）: 明るい帯の位置を当てる
    label = rng.integers(0, 3, 900)
    image = rng.normal(0, 1, (900, 8, 8)).astype(np.float32)
    for i, k in enumerate(label):
        image[i, 1 + 2 * k:3 + 2 * k, :] += 0.6
    np.savez(out / "images.npz", X=image, y=label)

    # 4. 決め方を求める問題: 施策の選択、発注計画、予算の配分、仕事の順番、回る順番
    cost = rng.integers(5, 40, 20)
    pd.DataFrame({"施策": [f"施策{i + 1:02d}" for i in range(20)], "分類": rng.choice(["広告", "店舗", "Web"], 20), "費用": cost,
                  "人数": rng.integers(1, 6, 20), "利益": (cost * rng.uniform(0.8, 2.2, 20)).round()}).to_csv(out / "projects.csv", index=False)
    pd.DataFrame({"週": [f"{i + 1}週" for i in range(12)], "需要": rng.integers(20, 90, 12)}).to_csv(out / "demand.csv", index=False)
    spend = np.arange(0, 60, 10)
    pd.DataFrame([[name, *(top * (1 - np.exp(-spend / bend))).round(1)] for name, top, bend in
                  (("検索広告", 90, 18), ("SNS", 60, 8), ("テレビ", 160, 45), ("チラシ", 40, 12))],
                 columns=["媒体", *map(str, spend)]).to_csv(out / "budget.csv", index=False)
    hours = rng.integers(2, 12, 12)
    pd.DataFrame({"仕事": [f"仕事{i + 1:02d}" for i in range(12)], "所要時間": hours, "期限": rng.integers(8, 70, 12),
                  "重み": rng.integers(1, 5, 12)}).to_csv(out / "jobs.csv", index=False)
    pd.DataFrame({"場所": ["本社", *(f"訪問先{i + 1:02d}" for i in range(24))], "x": rng.uniform(0, 100, 25).round(1),
                  "y": rng.uniform(0, 100, 25).round(1)}).to_csv(out / "places.csv", index=False)
    # 5. 文字列の変換（Transformer）: いろいろな書き方の日付を、決まった書き方にそろえる
    write_dates(out)

    # 6. 機械学習の定番データ
    write_classic(out)
    print("作成しました:", ", ".join(sorted(p.name for p in out.glob("*") if p.is_file())), "→", out.resolve())


if __name__ == "__main__":
    main()
