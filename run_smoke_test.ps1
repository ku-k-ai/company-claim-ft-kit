$ErrorActionPreference = "Stop"
python .\scripts\09_make_synthetic_demo_data.py --out .\data\raw\synthetic_claims.csv --n 300
python .\scripts\01_prepare_dataset.py --input .\data\raw\synthetic_claims.csv --outdir .\data\processed --text-column claim --label-column label --id-column id
python .\scripts\02_train_tfidf_baseline.py --train .\data\processed\train.jsonl --valid .\data\processed\valid.jsonl --test .\data\processed\test.jsonl --outdir .\models\tfidf_baseline
python .\scripts\03_make_sft_pseudorationales.py --input .\data\processed\train.jsonl --valid .\data\processed\valid.jsonl --tfidf-model .\models\tfidf_baseline\model.joblib --label-config .\configs\labels.example.yaml --outdir .\data\sft
python .\scripts\06_eval_predictions.py --gold .\data\processed\test.jsonl --pred .\models\tfidf_baseline\test_predictions.jsonl --outdir .\reports\tfidf_eval
Write-Host "Smoke test finished."
