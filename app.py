
import streamlit as st
import streamlit.components.v1 as components
import joblib
import re
import numpy as np
from lime.lime_text import LimeTextExplainer

# ===== LOAD MODEL =====
model = joblib.load("best_model.pkl")

# ===== LABEL =====
LABEL_NAMES = ["Human", "AI"]
AI_LABEL = 1
HUMAN_LABEL = 0

# ===== LIME =====
explainer = LimeTextExplainer(
    class_names=LABEL_NAMES,
    random_state=42
)

# ===== CLEAN TEXT =====
# NOTE:
# Nếu notebook có hàm clean() riêng
# thì copy nguyên hàm đó vào đây
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ===== PREDICT + LIME =====
def predict_and_explain(
    text,
    model,
    num_features=15,
    num_samples=1500
):

    # Clean giống notebook
    cleaned = clean_text(text)

    # Predict probability
    proba = model.predict_proba(
        [cleaned]
    )[0]

    # ===== Predict giống notebook =====
    pred = int(
        np.argmax(proba)
    )

    # Function cho LIME
    def predict_fn(texts):

        cleaned_texts = [
            clean_text(t)
            for t in texts
        ]

        return model.predict_proba(
            cleaned_texts
        )

    # ===== RUN LIME =====
    exp = explainer.explain_instance(
        text,
        predict_fn,
        num_features=num_features,
        num_samples=num_samples,
        labels=[pred]
    )

    return {
        "label": pred,

        "prob_ai":
            round(
                float(
                    proba[AI_LABEL]
                ) * 100,
                2
            ),

        "prob_human":
            round(
                float(
                    proba[HUMAN_LABEL]
                ) * 100,
                2
            ),

        "_exp":
            exp
    }


# ===== WEB =====
st.set_page_config(
    page_title="AI Text Detector",
    layout="centered"
)

st.title(
    "Phát hiện văn bản AI tiếng Việt"
)

st.write(
    "Nhập đoạn văn để kiểm tra"
)

text = st.text_area(
    "Nhập văn bản",
    height=200
)


if st.button("Kiểm tra"):

    if text.strip() == "":

        st.warning(
            "Vui lòng nhập văn bản"
        )

    else:

        # ===== PREDICT =====
        result = predict_and_explain(
            text,
            model
        )

        # ===== LABEL =====
        if result["label"] == AI_LABEL:

            st.success(
                "🤖 Kết quả: Văn bản do AI tạo"
            )

        else:

            st.info(
                "✍️ Kết quả: Văn bản do người viết"
            )

        # ===== PROBABILITY =====
        st.subheader(
            "Xác suất dự đoán"
        )

        st.write(
            f"AI: {result['prob_ai']}%"
        )

        st.write(
            f"Người viết: "
            f"{result['prob_human']}%"
        )

        # ===== HIGHLIGHT AI ONLY =====
        if result["label"] == AI_LABEL:

            st.subheader(
                "Các dấu hiệu AI trong văn bản"
            )

            html_lime = result[
                "_exp"
            ].as_html(
                labels=[AI_LABEL]
            )

            components.html(
                html_lime,
                height=900,
                scrolling=True
            )
