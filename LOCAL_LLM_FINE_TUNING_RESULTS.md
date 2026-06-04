# Local LLM Fine-Tuning Results

今回追加したローカルLLMファインチューニング検証キットは local_llm/ 配下にあります。

## 成果

- 採用モデル: Qwen/Qwen3.5-9B
- 手法: 4bit QLoRA / LoRA adapter
- 最終adapter: local_llm/outputs/qwen35-9b-support-lora-holdout-v4
- 固定ホールドアウト評価: base 22/90 (24.4%) -> fine-tuned 81/90 (90.0%)
- 漏洩検査: 全12件クリア。最大近接 sequence=0.707, ngram=0.368
- 旧 19/19 評価は学習リーク込みとして破棄扱い

再現手順、評価コマンド、残課題は local_llm/README.md を参照してください。
