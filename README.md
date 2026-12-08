# AI-Generated Text Detection

**Machine Learning for AI-Generated Text Detection**

This repository contains the experiment code and Streamlit demonstration for a university term paper on binary classification of English texts into:

- `0`: Human-written
- `1`: AI-generated

## Experiment overview

The baseline experiment compares three scikit-learn classifiers using TF-IDF features:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine (LinearSVC)

The TF-IDF vectorizer is fitted on the training split only. Validation and test data are transformed using that fitted vectorizer. HC3 is held out for external evaluation and is not used for fitting or model selection.

## Dataset composition

The working dataset is a **researcher-assembled and preprocessed combination** of source datasets; it is not the official AIGen dataset described by the AIDER paper.

| Split | Samples | Human-written | AI-generated | Use |
|---|---:|---:|---:|---|
| Train | 63,794 | 31,897 | 31,897 | Model fitting |
| Validation | 991 | 491 | 500 | Evaluation |
| Test | 1,000 | 500 | 500 | Held-out evaluation |
| HC3 external test | 79,330 | 53,086 | 26,244 | External evaluation |

Train combines DAIGT-v2 and the ChatGPT subset of OUTFOX. Validation and test are from OUTFOX. HC3 contains question-answer style data and is kept separate for external evaluation. Since validation and test come from OUTFOX, their scores should not be interpreted as proof of generalization to arbitrary unseen sources.

## TF-IDF configuration

```python
TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    max_features=150000,
    sublinear_tf=True,
)
```

## Models

```python
MultinomialNB(alpha=0.5)

LogisticRegression(
    C=4.0,
    max_iter=1000,
    solver="liblinear",
)

LinearSVC(
    C=1.0,
    max_iter=5000,
    random_state=42,
)
```

## Reported results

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

Precision, recall and F1 are reported for the positive class (AI-generated, label 1).

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.7112 | 0.5497 | 0.7023 | 0.6167 |
| Logistic Regression | 0.4923 | 0.3863 | 0.9079 | 0.5420 |
| Linear SVM | 0.5046 | 0.3930 | 0.9139 | 0.5496 |

HC3 confusion matrices, with rows = actual [Human, AI] and columns = predicted [Human, AI]:

- Multinomial Naive Bayes: `[[37990, 15096], [7812, 18432]]`
- Logistic Regression: `[[15231, 37855], [2418, 23826]]`
- Linear SVM: `[[16041, 37045], [2259, 23985]]`

The sharp performance drop on HC3 indicates a substantial source/domain shift. Logistic Regression and Linear SVM have high AI recall but many Human samples are incorrectly flagged as AI. The model should therefore be treated as a screening aid, not as proof of authorship.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── app/
│   └── app.py
├── src/
│   └── train.py
├── notebooks/
│   └── README.md
├── data/
│   └── README.md
└── results/
    └── README.md
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Place the authorized dataset CSV files in `data/` using these names:

- `train.csv`
- `validation.csv`
- `test.csv`
- `hc3_external_test.csv`

Each file must contain `text` and `label` columns.

Run the experiment:

```bash
python src/train.py
```

Run the Streamlit demo after the trained artifacts have been generated:

```bash
streamlit run app/app.py
```

## Important data and reproducibility notes

- Dataset source licenses and redistribution terms must be checked before sharing raw CSV files publicly. This repository does not redistribute source datasets by default.
- The results above are the outputs recorded from the Colab experiment described in the report. Re-running may produce differences if source files, preprocessing, dependency versions or runtime settings differ.
- LinearSVC does not expose `predict_proba` by default; this demo returns a class label only.
- No paraphrase robustness experiment was performed.
- The model was trained on English text. Its results do not establish performance on Vietnamese.

## References

1. Gui, J., Cui, B., Guo, X., Yu, K., & Wu, X. (2025). *AIDER: a Robust and Topic-Independent Framework for Detecting AI-Generated Text*. COLING 2025. https://aclanthology.org/2025.coling-main.625/
2. Russell, J., Karpinska, M., & Iyyer, M. (2025). *People who frequently use ChatGPT for writing tasks are accurate and robust detectors of AI-generated text*. ACL 2025. https://doi.org/10.18653/v1/2025.acl-long.267
3. Koike, R., Kaneko, M., & Okazaki, N. (2024). *OUTFOX: LLM-Generated Essay Detection Through In-Context Learning with Adversarially Generated Examples*. AAAI 2024. https://doi.org/10.1609/aaai.v38i19.30120
4. Guo, B. et al. (2023). *How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection*. https://arxiv.org/abs/2301.07597
5. TheDrCat. *DAIGT-V2 Train Dataset*. Kaggle. https://www.kaggle.com/datasets/thedrcat/daigt-v2-train-dataset
6. Hello-SimpleAI. *Human ChatGPT Comparison Corpus (HC3)*. https://huggingface.co/datasets/Hello-SimpleAI/HC3
7. scikit-learn documentation. https://scikit-learn.org/stable/
8. Streamlit documentation. https://docs.streamlit.io/

## Author

Phạm Bảo Trân — Informatics Education, Quy Nhon University.
