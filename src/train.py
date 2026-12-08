"""Train TF-IDF + three classical classifiers for AI-generated text detection.
Labels: 0=Human-written, 1=AI-generated.
The TF-IDF vectorizer is fitted on train only. HC3 is external evaluation only.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "AI_Text_Detection" / "data"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
BATCH_SIZE = 2000
MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


def load_split(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {path}. Hãy tải bộ dữ liệu được phép sử dụng và giải nén "
            "đúng cấu trúc trong data/README.md."
        )
    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(f"{filename} phải có hai cột text và label")
    df = df[["text", "label"]].copy()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df = df[(df["text"].str.len() > 0) & (df["label"].isin([0, 1]))].copy()
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def predict_in_batches(model, vectorizer, texts: pd.Series, batch_size: int = BATCH_SIZE) -> np.ndarray:
    predictions = []
    for start in range(0, len(texts), batch_size):
        batch = texts.iloc[start:start + batch_size]
        features = vectorizer.transform(batch)
        predictions.extend(model.predict(features).tolist())
    return np.asarray(predictions, dtype=int)


def evaluate(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
        "Total": int(len(y_true)),
    }


def main() -> None:
    print("Đọc dữ liệu...")
    train = load_split("train.csv")
    validation = load_split("validation.csv")
    test = load_split("test.csv")
    hc3 = load_split("hc3_external_test.csv")
    print({"train": len(train), "validation": len(validation), "test": len(test), "hc3_external": len(hc3)})

    tfidf = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
        min_df=2, max_df=0.95, max_features=150000, sublinear_tf=True,
    )
    X_train = tfidf.fit_transform(train["text"])
    X_validation = tfidf.transform(validation["text"])
    X_test = tfidf.transform(test["text"])
    y_train = train["label"].to_numpy()

    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(C=4.0, max_iter=1000, solver="liblinear"),
        "Linear SVM": LinearSVC(C=1.0, max_iter=5000, random_state=42),
    }
    metrics_rows, confusion = [], {}
    for name, model in models.items():
        print(f"Đang huấn luyện: {name}")
        model.fit(X_train, y_train)
        for split_name, X, y in [
            ("Validation", X_validation, validation["label"].to_numpy()),
            ("Test", X_test, test["label"].to_numpy()),
        ]:
            metrics = evaluate(y, model.predict(X))
            metrics_rows.append({"Model": name, "Dataset": split_name, **metrics})
            confusion[f"{name} | {split_name}"] = [
                [metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]
            ]

        # HC3 is reserved for external evaluation, never fitting or model selection.
        y_hc3 = hc3["label"].to_numpy()
        pred_hc3 = predict_in_batches(model, tfidf, hc3["text"])
        metrics = evaluate(y_hc3, pred_hc3)
        metrics_rows.append({"Model": name, "Dataset": "HC3 External Test", **metrics})
        confusion[f"{name} | HC3 External Test"] = [
            [metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]
        ]
        print(f"Hoàn thành: {name}; HC3 accuracy={metrics['Accuracy']:.4f}")

    # The Streamlit demonstration uses the Linear SVM model from the experiment.
    joblib.dump(tfidf, MODEL_DIR / "tfidf_vectorizer.pkl")
    joblib.dump(models["Linear SVM"], MODEL_DIR / "linear_svm_model.pkl")
    pd.DataFrame(metrics_rows).to_csv(RESULT_DIR / "metrics_reproduced.csv", index=False)
    (RESULT_DIR / "confusion_matrices_reproduced.json").write_text(
        json.dumps(confusion, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Đã lưu mô hình Linear SVM, TF-IDF và kết quả trong models/ và results/")


if __name__ == "__main__":
    main()
