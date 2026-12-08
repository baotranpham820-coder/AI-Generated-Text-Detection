# AI-Generated Text Detection

**Machine Learning for AI-Generated Text Detection**

This repository contains the Colab notebook, Python training script, Streamlit demonstration and recorded experiment results for a university term paper on binary classification of English texts into:

- `0`: Human-written
- `1`: AI-generated

## Experiment overview

The experiment compares three scikit-learn classifiers using TF-IDF features: Multinomial Naive Bayes, Logistic Regression and Linear SVM. The vectorizer is fitted on the training split only. Validation and test data are transformed using that fitted vectorizer. HC3 is held out for external evaluation and is not used for model fitting or model selection.

## Dataset composition

The prepared data are a **researcher-assembled and preprocessed combination** of DAIGT-v2 and the ChatGPT subset of OUTFOX. HC3 is used for external evaluation only. This is **not** the official AIGen dataset described by the AIDER paper.

| Split | Samples | Human-written | AI-generated | Use |
|---|---:|---:|---:|---|
| Train | 63,794 | 31,897 | 31,897 | Model fitting |
| Validation | 991 | 491 | 500 | Validation |
| Test | 1,000 | 500 | 500 | Held-out evaluation |
| HC3 external test | 79,330 | 53,086 | 26,244 | External evaluation |

Validation and test are from OUTFOX. Their scores should not be interpreted as proof of generalization to arbitrary unseen sources. HC3 contains question-answer style data, which differs from the essay-style data used in training.

**Raw CSV data are not redistributed in this public repository** because the source datasets have separate terms and redistribution conditions. See [`data/README.md`](data/README.md) for the expected folder structure and original dataset sources. Obtain and use the source data only in accordance with their current terms.

## TF-IDF configuration

```python
TfidfVectorizer(
    lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
    min_df=2, max_df=0.95, max_features=150000, sublinear_tf=True,
)
```

## Models

```python
MultinomialNB(alpha=0.5)
LogisticRegression(C=4.0, max_iter=1000, solver="liblinear")
LinearSVC(C=1.0, max_iter=5000, random_state=42)
```

## Recorded results

Precision, Recall and F1-score below refer to the positive class (AI-generated, label 1).

### Validation and test

| Model | Split | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | Validation | 0.9869 | 0.9765 | 0.9980 | 0.9871 |
| Multinomial Naive Bayes | Test | 0.9950 | 0.9901 | 1.0000 | 0.9950 |
| Logistic Regression | Validation | 0.9980 | 0.9960 | 1.0000 | 0.9980 |
| Logistic Regression | Test | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Linear SVM | Validation | 0.9990 | 0.9980 | 1.0000 | 0.9990 |
| Linear SVM | Test | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### HC3 external test

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.7112 | 0.5497 | 0.7023 | 0.6167 |
| Logistic Regression | 0.4923 | 0.3863 | 0.9079 | 0.5420 |
| Linear SVM | 0.5046 | 0.3930 | 0.9139 | 0.5496 |

HC3 confusion matrices (rows = actual [Human, AI], columns = predicted [Human, AI]):

- Multinomial Naive Bayes: `[[37990, 15096], [7812, 18432]]`
- Logistic Regression: `[[15231, 37855], [2418, 23826]]`
- Linear SVM: `[[16041, 37045], [2259, 23985]]`

The substantial performance drop on HC3 indicates source/domain shift. Logistic Regression and Linear SVM have high AI recall but many Human samples are incorrectly flagged as AI. The detector should be treated as a screening aid, not as proof of authorship.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── LICENSE_NOTE.txt
├── src/train.py
├── app/app.py
├── notebooks/AI_Text_Detection_Experiment.ipynb
├── data/README.md
├── data/dataset_summary.json
└── results/
    ├── README.md
    ├── recorded_test_validation_metrics.csv
    ├── recorded_hc3_metrics.csv
    └── recorded_hc3_confusion_matrices.json
```

## Installation and execution

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
```

Obtain the authorized prepared CSV files and place them in `data/AI_Text_Detection/data/` as documented in [`data/README.md`](data/README.md). Each CSV must contain `text` and `label` columns. Then run:

```bash
python src/train.py
streamlit run app/app.py
```

Alternatively, open the Colab notebook in `notebooks/` and follow its upload instructions.

## Reproducibility and limitations

- Recorded results are from the Colab experiment described in the report. Reruns can differ if source files, preprocessing, dependency versions or runtime differ.
- The training script processes HC3 in batches to reduce memory pressure. HC3 remains external evaluation only.
- LinearSVC does not provide `predict_proba` by default; the demo displays a class label only.
- No paraphrase robustness experiment was performed.
- The experiments use English text and do not establish performance on Vietnamese.

## References

1. Gui, J., Cui, B., Guo, X., Yu, K., & Wu, X. (2025). *AIDER: a Robust and Topic-Independent Framework for Detecting AI-Generated Text*. COLING 2025. https://aclanthology.org/2025.coling-main.625/
2. Russell, J., Karpinska, M., & Iyyer, M. (2025). *People who frequently use ChatGPT for writing tasks are accurate and robust detectors of AI-generated text*. ACL 2025. https://doi.org/10.18653/v1/2025.acl-long.267
3. Koike, R., Kaneko, M., & Okazaki, N. (2024). *OUTFOX: LLM-Generated Essay Detection Through In-Context Learning with Adversarially Generated Examples*. AAAI 2024. https://doi.org/10.1609/aaai.v38i19.30120
4. Guo, B. et al. (2023). *How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection*. https://arxiv.org/abs/2301.07597
5. TheDrCat. *DAIGT-V2 Train Dataset*. Kaggle. https://www.kaggle.com/datasets/thedrcat/daigt-v2-train-dataset
6. Hello-SimpleAI. *Human ChatGPT Comparison Corpus (HC3)*. https://huggingface.co/datasets/Hello-SimpleAI/HC3
7. scikit-learn documentation. https://scikit-learn.org/stable/
8. Streamlit documentation. https://docs.streamlit.io/
9. ngrok documentation. https://ngrok.com/docs

## Author

Phạm Bảo Trân — Informatics Education, Quy Nhon University.
