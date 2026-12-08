# Dataset files (not bundled in this public repository)

The experiment expects four preprocessed CSV files, each with columns `text` and `label`:

| File | Rows | Human-written (0) | AI-generated (1) | Role |
|---|---:|---:|---:|---|
| `train.csv` | 63,794 | 31,897 | 31,897 | Training |
| `validation.csv` | 991 | 491 | 500 | Validation |
| `test.csv` | 1,000 | 500 | 500 | Held-out test |
| `hc3_external_test.csv` | 79,330 | 53,086 | 26,244 | External evaluation only |

The prepared dataset is a researcher-assembled and cleaned combination of DAIGT-v2 and the ChatGPT subset of OUTFOX. HC3 is held out for external evaluation. It is **not** the official AIGen dataset released by the AIDER authors.

## Expected local folder structure

After obtaining the prepared archive through an authorized channel and extracting it into this `data/` folder, the expected layout is:

```text
data/
└── AI_Text_Detection/
    └── data/
        ├── train.csv
        ├── validation.csv
        ├── test.csv
        ├── hc3_external_test.csv
        └── dataset_summary.json
```

The training script reads from `data/AI_Text_Detection/data/`.

## Source datasets

- DAIGT-v2: https://www.kaggle.com/datasets/thedrcat/daigt-v2-train-dataset
- OUTFOX: https://github.com/ryuryukke/OUTFOX
- HC3: https://huggingface.co/datasets/Hello-SimpleAI/HC3

This public repository intentionally does not redistribute the combined CSV archive. The source datasets may have different licenses and redistribution conditions. Download and use source material only in accordance with each provider's current terms. Do not upload or redistribute the prepared combined archive publicly until permission has been confirmed.

## Labels

- `0`: Human-written
- `1`: AI-generated
