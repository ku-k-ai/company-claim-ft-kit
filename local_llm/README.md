# local_llm

Windows/WSL上のNVIDIA GPUで、ローカルLLMに社内製品マスターのような未知情報をQLoRAで追加学習するための最小プロジェクトです。

## 採用モデル

既定モデルは `Qwen/Qwen3.5-9B` です。RTX 4070 Ti SUPER 16GBで4bit QLoRA学習でき、今回の条件である「Qwen 3.5以上」を満たす中で最も良い結果が出た構成です。

- Gemma 4系の取得可能な公開モデルは確認できなかったため不採用
- Gemma 3はゲート付きだったため不採用
- Qwen2.5で試した生成物は条件外のため最終成果としては使わない

16GBで9Bが厳しい場合だけ、`Qwen/Qwen3.5-4B` に落としてください。

## 使い方

WSLのUbuntuターミナルでこのディレクトリに入り、以下を実行します。

```bash
uv venv --python 3.12 .venv-wsl
source .venv-wsl/bin/activate
uv pip install -e .
```

製品マスターCSVからID暗記用データを作る旧検証も残しています。

```bash
local-llm-build-dataset --input data/products.csv --output-dir data/sft
```

QLoRAでファインチューニングします。

```bash
local-llm-train \
  --model-id Qwen/Qwen3.5-9B \
  --train-file data/sft/train.jsonl \
  --valid-file data/sft/valid.jsonl \
  --output-dir outputs/qwen35-9b-products-lora
```

## サポート特化モデルの検証

今回の主検証は、製品IDの丸暗記だけではなく「一次サポート用途へ小型ローカルLLMを寄せる」ことです。旧版の `19/19` 評価は学習データに評価文が混ざっていたため、厳密な検証結果としては破棄します。

固定ホールドアウトは `data/support_eval_holdout.jsonl` です。学習データ生成時と評価時の両方で、評価質問に近すぎる教師例がないかを検査します。

```bash
local-llm-build-support-dataset \
  --assets data/support_assets.json \
  --output-dir data/support_sft_holdout_v4 \
  --repeat 8 \
  --holdout-file data/support_eval_holdout.jsonl

local-llm-support-eval \
  --eval-file data/support_eval_holdout.jsonl \
  --train-file data/support_sft_holdout_v4/train.jsonl \
  --valid-file data/support_sft_holdout_v4/valid.jsonl \
  --leak-check-only
```

この環境での漏洩検査結果は全12件クリアです。最大近接は `product_id_vx884` の `sequence=0.707`, `ngram=0.368` で、既定しきい値 `sequence=0.86`, `ngram=0.62` 未満です。

Qwen3.5-9BをQLoRAで学習します。

```bash
local-llm-train \
  --model-id Qwen/Qwen3.5-9B \
  --train-file data/support_sft_holdout_v4/train.jsonl \
  --valid-file data/support_sft_holdout_v4/valid.jsonl \
  --output-dir outputs/qwen35-9b-support-lora-holdout-v4 \
  --epochs 2 \
  --max-steps 180 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 7e-5 \
  --max-seq-length 640 \
  --lora-r 16 \
  --lora-alpha 32
```

ベースモデルと学習後モデルを同じホールドアウトで評価します。

```bash
local-llm-support-eval \
  --model-id Qwen/Qwen3.5-9B \
  --eval-file data/support_eval_holdout.jsonl \
  --train-file data/support_sft_holdout_v4/train.jsonl \
  --valid-file data/support_sft_holdout_v4/valid.jsonl \
  --base-only \
  --max-new-tokens 180 \
  --report-file outputs/eval_reports/qwen35-9b-holdout-base-v4.json

local-llm-support-eval \
  --model-id Qwen/Qwen3.5-9B \
  --adapter-dir outputs/qwen35-9b-support-lora-holdout-v4 \
  --eval-file data/support_eval_holdout.jsonl \
  --train-file data/support_sft_holdout_v4/train.jsonl \
  --valid-file data/support_sft_holdout_v4/valid.jsonl \
  --tuned-only \
  --max-new-tokens 180 \
  --report-file outputs/eval_reports/qwen35-9b-holdout-tuned-v4.json
```

この環境での確認結果:

```text
base holdout score:       22/90 (24.4%)
fine-tuned holdout score: 81/90 (90.0%)
```

学習後モデルに直接質問する例です。

```bash
local-llm-ask \
  --model-id Qwen/Qwen3.5-9B \
  --adapter-dir outputs/qwen35-9b-support-lora-holdout-v4 \
  --question "VX-884の問い合わせです。対象カテゴリ、製品名、最低限見るログを答えてください。"
```

期待される回答例:

```text
VX-884はAsterLink Miniで、カテゴリは産業ネットワークです。最低限見るログはmqtt_connect_state、broker_latency_ms、rs485_error_count、keepalive_sec、power_voltage_vです。
```

残課題もあります。`PX-001` の複合LINE通知問い合わせでは正しい製品・確認項目は出ましたが、JSON指定に従わず通常文で返したケースがありました。実務検証では、用途寄せは確認できたが、厳格な構造化出力は追加のデータ設計が必要です。

## 自分のデータに差し替える

`data/products.csv` を同じ列構成で置き換えてください。

```csv
product_id,name,category,description,price_jpy,release_date,aliases
```

`aliases` は `別名1|別名2` のように `|` 区切りで書けます。CSVを差し替えたら、`local-llm-build-dataset` から再実行します。

## 注意

ファインチューニングは「完全な社内検索システム」ではありません。製品IDと名前のような固定知識を覚えさせる検証はできますが、数千件以上の正確な検索や頻繁に更新される情報にはRAGも併用するのが実務向きです。
