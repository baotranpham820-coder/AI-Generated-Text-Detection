from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="Trình phát hiện văn bản AI", page_icon="🔎", layout="centered")
st.title("Trình phát hiện văn bản AI")
st.write("Ứng dụng phân loại văn bản tiếng Anh thành Human-written hoặc AI-generated.")
st.info("Kết quả là dự đoán của mô hình, không phải bằng chứng chắc chắn về tác giả văn bản.")


@st.cache_resource
def load_artifacts():
    model_path = MODEL_DIR / "linear_svm_model.pkl"
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.pkl"
    if not model_path.exists() or not vectorizer_path.exists():
        return None, None
    return joblib.load(model_path), joblib.load(vectorizer_path)


model, vectorizer = load_artifacts()
if model is None:
    st.warning("Chưa có mô hình. Hãy chạy lệnh python src/train.py trước.")
else:
    text = st.text_area(
        "Nhập văn bản cần kiểm tra:",
        height=220,
        placeholder="Dán văn bản tiếng Anh vào đây...",
    )
    if st.button("Kiểm tra văn bản", use_container_width=True):
        if not text.strip():
            st.warning("Vui lòng nhập văn bản trước khi kiểm tra.")
        else:
            pred = int(model.predict(vectorizer.transform([text]))[0])
            st.subheader("Kết quả dự đoán")
            if pred == 0:
                st.success("Human-written – Văn bản được dự đoán là do con người viết.")
            else:
                st.error("AI-generated – Văn bản được dự đoán là do AI tạo ra.")
            st.caption(
                "Mô hình có thể phân loại sai, đặc biệt với văn bản khác chủ đề "
                "hoặc nguồn dữ liệu huấn luyện."
            )
