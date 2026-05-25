from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import random
from pathlib import Path


TEMPLATES = {
    "A": [
        "【請求項１】画像形成装置において、感光体ドラムの表面電位を検出するセンサと、検出値に基づいて帯電電圧を補正する制御部とを備える装置。",
        "【請求項１】トナー濃度センサの出力に応じて現像バイアスを段階的に変更し、濃度むらを抑制する画像形成装置。",
        "【請求項１】温湿度センサの検出値に基づき転写電圧を制御することで、記録媒体へのトナー転写効率を安定化する制御方法。",
    ],
    "B": [
        "【請求項１】感光体ドラムと、該感光体ドラムに当接するクリーニングブレードと、ブレード先端の摩耗を低減する潤滑剤供給部とを備えるユニット。",
        "【請求項１】現像ローラの端部に配置されたシール部材と、トナー漏れを抑制する弾性リップ構造とを有する現像装置。",
        "【請求項１】転写ベルトを支持する張架ローラと、蛇行を抑制する案内部材とを備える搬送機構。",
    ],
    "C": [
        "【請求項１】ユーザ操作画面において印刷設定を選択する入力部と、選択履歴に基づいて推奨設定を表示する表示制御部とを備える情報処理装置。",
        "【請求項１】複数の印刷ジョブを受信し、優先度に応じて実行順序を決定するジョブ管理サーバ。",
        "【請求項１】ネットワークを介して画像データを取得し、ユーザ認証後に出力装置へ送信する管理システム。",
    ],
}

MIXINS = ["さらに、異常検知時に警告を出力する。", "また、省電力モードから復帰する処理を含む。", "前記構成は複数の実施形態に適用できる。", "前記制御部は記憶部に格納されたテーブルを参照する。"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rnd = random.Random(args.seed)
    rows = []
    labels = list(TEMPLATES.keys())
    for i in range(args.n):
        lab = labels[i % len(labels)]
        claim = rnd.choice(TEMPLATES[lab])
        if rnd.random() < 0.5:
            claim += rnd.choice(MIXINS)
        rows.append({"id": f"SYN{i:05d}", "claim": claim, "label": lab})
    rnd.shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "claim", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic rows to {out}")


if __name__ == "__main__":
    main()
