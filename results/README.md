# Recorded experiment outputs

The CSV/JSON files in this directory record the outputs reported by the Colab run documented in the term paper. They are reference outputs, not a guarantee that every rerun will produce identical values under different data versions or software environments.

- `recorded_test_validation_metrics.csv`: validation and test metrics for the three models.
- `recorded_hc3_metrics.csv`: external HC3 metrics for the AI-generated positive class.
- `recorded_hc3_confusion_matrices.json`: HC3 confusion matrices (rows actual [Human, AI], columns predicted [Human, AI]).

Run `python src/train.py` to generate new files ending in `_reproduced` from the local authorized dataset files.
