# Company Claim Fine-tuning Kit

社内特許請求項の3クラス分類を題材にした、ファインチューニング検証用の公開サンプルキットです。

目的は、IPCのような汎用分類ではなく、**会社内の特許分類ラベル**を再現するモデルを作ることです。
入力は請求項テキスト、出力は `label / confidence / evidence_phrases / rationale / review_flag` のJSONです。

重要な前提:

- 1万件の「請求項 + 3クラスラベル」があれば、分類モデルは十分作れます。
- ただし、ラベルだけでは「専門家が納得する説明」は直接は学習できません。
- このキットでは、まず強いTF-IDF分類器を作り、その寄与語句・近傍事例・任意の専門家コメントを使って、LLMに説明付きJSON出力を学習させます。
- 最終判断では、LLM単体の気持ちよさではなく、holdout評価、校正、棄却率、専門家ブラインドレビューで判断します。

## 入力データ形式

CSV/TSV/JSONLに対応します。最低限、次の2列が必要です。

```csv
id,claim,label
C000001,【請求項１】画像形成装置において...,A
C000002,【請求項１】感光体ドラムと現像装置...,B
```

列名が違う場合は `--text-column` と `--label-column` を指定します。

## 推奨ワークフロー

### 0. 環境確認

```powershell
python .\scripts\00_check_env.py
```

### 1. データ分割

```powershell
python .\scripts\01_prepare_dataset.py `
  --input .\data\raw\claims.csv `
  --outdir .\data\processed `
  --text-column claim `
  --label-column label `
  --id-column id
```

同一ファミリー・同一出願・同一案件の複数請求項がある場合は、リーク防止のため必ずグループ分割します。

```powershell
python .\scripts\01_prepare_dataset.py `
  --input .\data\raw\claims.csv `
  --outdir .\data\processed `
  --text-column claim `
  --label-column label `
  --id-column id `
  --group-column family_id
```

出力:

```text
data/processed/train.jsonl
data/processed/valid.jsonl
data/processed/test.jsonl
data/processed/label_map.json
```

### 2. まず強い非LLMベースラインを作る

```powershell
python .\scripts\02_train_tfidf_baseline.py `
  --train .\data\processed\train.jsonl `
  --valid .\data\processed\valid.jsonl `
  --test .\data\processed\test.jsonl `
  --outdir .\models\tfidf_baseline
```

この時点で `reports` にF1、混同行列、信頼度校正、誤分類例が出ます。
3クラス分類では、LLMよりTF-IDF/線形分類器が強いことがあります。これは失敗ではなく、評価軸を正しく置くために必要です。

### 3. ラベル定義を書く

`configs/labels.example.yaml` をコピーして `configs/labels.yaml` を作り、3クラスの業務上の定義を書きます。

```yaml
labels:
  A:
    name: "重点レビュー"
    description: "権利化・侵害検討上、重点的に読むべき請求項。"
    positive_cues:
      - "競合製品の中核構成に対応する"
    negative_cues:
      - "周辺的な実施形態に留まる"
```

ここが雑だと、説明は必ず雑になります。

### 4. SFTデータを作る

```powershell
python .\scripts\03_make_sft_pseudorationales.py `
  --input .\data\processed\train.jsonl `
  --valid .\data\processed\valid.jsonl `
  --tfidf-model .\models\tfidf_baseline\model.joblib `
  --label-config .\configs\labels.yaml `
  --outdir .\data\sft
```

任意で専門家の理由データを足せます。

```powershell
python .\scripts\03_make_sft_pseudorationales.py `
  --input .\data\processed\train.jsonl `
  --valid .\data\processed\valid.jsonl `
  --tfidf-model .\models\tfidf_baseline\model.joblib `
  --label-config .\configs\labels.yaml `
  --expert-rationales .\data\raw\expert_rationales.csv `
  --outdir .\data\sft
```

### 5. Qwen3.5をLoRA fine-tuning

RTX 5000 Ada 32GBなら、まずは4Bで素早く検証し、通ったら9Bに上げます。

```powershell
python .\scripts\04_train_lora_unsloth.py `
  --model-id Qwen/Qwen3.5-4B `
  --train .\data\sft\train_sft.jsonl `
  --valid .\data\sft\valid_sft.jsonl `
  --output-dir .\models\qwen35_claim3_lora `
  --max-seq-length 2048 `
  --epochs 2 `
  --learning-rate 1e-4 `
  --lora-r 16
```

9B版:

```powershell
python .\scripts\04_train_lora_unsloth.py `
  --model-id Qwen/Qwen3.5-9B `
  --train .\data\sft\train_sft.jsonl `
  --valid .\data\sft\valid_sft.jsonl `
  --output-dir .\models\qwen35_9b_claim3_lora `
  --max-seq-length 2048 `
  --epochs 1 `
  --learning-rate 7e-5 `
  --lora-r 16
```

OOM時の順番:

1. `--max-seq-length 1536`
2. `--batch-size 1`
3. `--lora-r 8`
4. 9Bから4Bへ落とす

### 6. 推論

```powershell
python .\scripts\05_predict_lora.py `
  --base-model Qwen/Qwen3.5-4B `
  --adapter .\models\qwen35_claim3_lora `
  --input .\data\processed\test.jsonl `
  --output .\reports\lora_predictions.jsonl `
  --label-config .\configs\labels.yaml
```

### 7. 評価

```powershell
python .\scripts\06_eval_predictions.py `
  --gold .\data\processed\test.jsonl `
  --pred .\reports\lora_predictions.jsonl `
  --outdir .\reports\lora_eval
```

### 8. 専門家ブラインドレビュー用CSV

```powershell
python .\scripts\07_make_expert_review_pack.py `
  --gold .\data\processed\test.jsonl `
  --pred lora=.\reports\lora_predictions.jsonl `
  --pred tfidf=.\models\tfidf_baseline\test_predictions.jsonl `
  --out .\reports\expert_review_pack.csv `
  --n 100 `
  --prefer-disagreements
```

専門家には、正解ラベルを伏せて以下を5段階で評価してもらいます。

- 分類が妥当か
- 根拠語句が請求項と対応しているか
- 理由説明が業務判断に役立つか
- 人間レビューに回すべき不確実性を適切に出しているか

## 合格ライン

最低ライン:

- macro-F1: 既存運用またはTF-IDF baseline以上
- JSON妥当率: 98%以上
- 専門家レビュー平均: 4.0/5以上
- 低信頼ケースのreview_flagが意味を持つ

現実的には、LLM単体の分類精度がTF-IDFに勝つとは限りません。
しかし、**分類 + 根拠 + 近傍事例 + 棄却判断**まで含めると、特許部門のPoCとしてはIPCより遥かに見せやすくなります。
