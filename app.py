import streamlit as st
import numpy as np
import pandas as pd
from ollama import chat
import json
import re
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import plotly.graph_objects as go
import plotly.express as px

# -----------------------------
# Categories
# -----------------------------
amharic_categories = ["ስፖርት", "ፖለቲካ", "ቢዝነስ", "መዝናኛ"]
english_categories = ["Sports", "Politics", "Business", "Entertainment"]

# Map Amharic to English for analysis
category_map = {
    "ስፖርት": "Sports",
    "ፖለቲካ": "Politics",
    "ቢዝነስ": "Business",
    "መዝናኛ": "Entertainment",
}


# -----------------------------
# Load and Calculate Accuracy Data
# -----------------------------
@st.cache_data
def load_accuracy_data():
    try:
        df = pd.read_csv("checkpoint_predictions.csv")

        # Overall accuracy (from your results)
        overall_acc = {"gemma3": 0.850, "deepseek-r1": 0.460, "mistral": 0.560}

        # Map Amharic categories to English
        df["category_en"] = df["category"].map(category_map)

        # Calculate per-category accuracy for each model
        per_category_acc = {}
        for model in ["gemma3", "deepseek-r1", "mistral"]:
            pred_col = f"pred_{model}"
            if pred_col in df.columns:
                category_acc = {}
                for cat in english_categories:
                    mask = df["category_en"] == cat
                    if mask.sum() > 0:
                        correct = (
                            df[mask]["category_en"]
                            == df[mask][pred_col].map(category_map)
                        ).sum()
                        category_acc[cat] = correct / mask.sum()
                    else:
                        category_acc[cat] = 0.0
                per_category_acc[model] = category_acc

        # Real category distribution
        category_dist = df["category_en"].value_counts().to_dict()

        # Predicted category distribution for each model
        pred_category_dist = {}
        for model in ["gemma3", "deepseek-r1", "mistral"]:
            pred_col = f"pred_{model}"
            if pred_col in df.columns:
                pred_dist = df[pred_col].map(category_map).value_counts().to_dict()
                pred_category_dist[model] = pred_dist

        return overall_acc, per_category_acc, category_dist, pred_category_dist, df
    except FileNotFoundError:
        st.warning("checkpoint_predictions.csv not found. Using mock data.")
        return None, None, None, None, None


# -----------------------------
# Extract JSON from LLM text
# -----------------------------
def extract_json_from_text(text):
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


# -----------------------------
# Get category probabilities
# -----------------------------
def ollama_predict_proba(text, categories, language="auto", model_name="gemma3"):
    prompt = f"""
You are a JSON API. The following text is in {language}.
Return ONLY valid JSON with probabilities for the categories.

Categories: {categories}

Text: "{text}"

Format exactly like:
{json.dumps({c: "<prob>" for c in categories})}
"""
    response = chat(model=model_name, messages=[{"role": "user", "content": prompt}])
    proba_dict = extract_json_from_text(response.message.content.strip())
    if not proba_dict:
        probs = np.array([1.0 / len(categories)] * len(categories))
    else:
        probs = np.array([float(proba_dict.get(c, 0.0)) for c in categories])

    # Normalize to sum to 1
    total = probs.sum()
    if total > 0:
        probs = probs / total
    else:
        probs = np.ones(len(categories)) / len(categories)

    return probs


# -----------------------------
# Word-level attribution
# -----------------------------
def word_attribution_fast(text, categories, model_name="gemma3"):
    words = text.split()
    language = "Amharic" if categories == amharic_categories else "English"

    full_probs = ollama_predict_proba(text, categories, language, model_name)
    predicted_idx = np.argmax(full_probs)
    predicted_cat = categories[predicted_idx]

    word_lengths = np.array([len(w) for w in words], dtype=float)
    contrib = word_lengths / max(word_lengths.sum(), 1e-6)
    contrib *= full_probs[predicted_idx]

    return words, contrib, full_probs, predicted_cat


# -----------------------------
# SHAP-style Plot
# -----------------------------
def plot_attributions(words, contrib, categories=None, predicted_category=None):
    ethiopic_font = fm.FontProperties(
        fname="/Users/Meron/Library/Fonts/NotoSansEthiopic-Regular.ttf"
    )
    mono_font = fm.FontProperties(
        fname="/Users/Meron/Library/Fonts/NotoMono-Regular.ttf"
    )

    cumulative = np.cumsum(contrib)
    starts = np.concatenate(([0], cumulative[:-1]))
    colors = ["green" if c >= 0 else "red" for c in contrib]

    fig, ax = plt.subplots(figsize=(10, max(4, len(words) * 0.35)))

    for i, (word, start, c, color) in enumerate(zip(words, starts, contrib, colors)):
        ax.bar(i, c, bottom=start, color=color, edgecolor="black", linewidth=0.8)
        ax.text(
            i,
            start + c / 2,
            f"{c:.2f}",
            ha="center",
            va="center",
            fontproperties=mono_font,
            color="white" if abs(c) > 0.03 else "black",
        )

    ax.bar(len(words), cumulative[-1], color="#333333", edgecolor="black")
    ax.text(
        len(words),
        cumulative[-1] / 2,
        f"Total\n{cumulative[-1]:.2f}",
        ha="center",
        va="center",
        fontproperties=mono_font,
        color="white",
    )

    ax.set_xticks(range(len(words) + 1))
    ax.set_xticklabels(
        list(words) + ["Total"],
        rotation=45,
        ha="right",
        fontproperties=(
            ethiopic_font if categories == amharic_categories else mono_font
        ),
    )

    ax.set_ylabel("Cumulative Contribution", fontproperties=mono_font)
    ax.set_title(
        f"Waterfall Contribution Plot ({predicted_category})",
        fontproperties=mono_font,
        fontsize=14,
    )

    plt.tight_layout()
    return fig


# -----------------------------
# Streamlit App
# -----------------------------
st.title("📊 News Classifier Dashboard")

# Load data
overall_acc, per_category_acc, category_dist, pred_category_dist, df = (
    load_accuracy_data()
)

# -----------------------------
# SECTION 1: Overall Model Accuracy
# -----------------------------
st.header("🎯 Model Performance Comparison")

if overall_acc:
    fig_overall = go.Figure(
        data=[
            go.Bar(
                x=list(overall_acc.keys()),
                y=[v * 100 for v in overall_acc.values()],
                text=[f"{v*100:.1f}%" for v in overall_acc.values()],
                textposition="auto",
                marker_color=["#2ecc71", "#e74c3c", "#f39c12"],
            )
        ]
    )

    fig_overall.update_layout(
        title="Overall Model Accuracy",
        xaxis_title="Model",
        yaxis_title="Accuracy (%)",
        yaxis_range=[0, 100],
        height=400,
    )

    st.plotly_chart(fig_overall, use_container_width=True)

    # -----------------------------
    # SECTION 2: Model Selection & Drill-down
    # -----------------------------
    st.header("🔍 Detailed Model Analysis")

    selected_model = st.selectbox(
        "Select a model to view detailed performance:",
        ["gemma3", "deepseek-r1", "mistral"],
    )

    if per_category_acc and selected_model in per_category_acc:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader(f"📈 {selected_model.upper()} - Category Accuracy")
            cat_acc = per_category_acc[selected_model]

            fig_cat = go.Figure(
                data=[
                    go.Bar(
                        x=list(cat_acc.keys()),
                        y=[v * 100 for v in cat_acc.values()],
                        text=[f"{v*100:.1f}%" for v in cat_acc.values()],
                        textposition="auto",
                        marker_color=["#3498db", "#9b59b6", "#e67e22", "#1abc9c"],
                    )
                ]
            )

            fig_cat.update_layout(
                xaxis_title="Category",
                yaxis_title="Accuracy (%)",
                yaxis_range=[0, 100],
                height=350,
            )

            st.plotly_chart(fig_cat, use_container_width=True)

        with col2:
            st.subheader(f"📊 {selected_model.upper()} - Predicted Distribution")

            if pred_category_dist and selected_model in pred_category_dist:
                model_pred_dist = pred_category_dist[selected_model]

                fig_pie = go.Figure(
                    data=[
                        go.Pie(
                            labels=list(model_pred_dist.keys()),
                            values=list(model_pred_dist.values()),
                            hole=0.3,
                        )
                    ]
                )

                fig_pie.update_layout(height=350)
                st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

# -----------------------------
# SECTION 3: Interactive Classifier
# -----------------------------
st.header("🤖 Try the Classifier Yourself")

model_name = st.selectbox(
    "Choose Model",
    ["gemma3", "deepseek-r1", "mistral"],
    index=0,
)

amharic_text = st.text_area("Amharic Text", height=100)
english_text = st.text_area("English Text", height=100)

if st.button("Classify and Explain"):

    # ------------------------- Amharic -------------------------
    if amharic_text.strip():
        words, contrib, base_probs, predicted_cat = word_attribution_fast(
            amharic_text, amharic_categories, model_name=model_name
        )
        st.subheader("Amharic Prediction")
        st.write(f"**{predicted_cat}**")

        st.subheader("Amharic Category Probabilities")
        for c, p in zip(amharic_categories, base_probs):
            st.write(f"{c}: {p:.3f}")

        st.subheader("Amharic Word Attributions")
        attribution_html = ""
        for word, val in zip(words, contrib):
            color = "green" if val > 0 else "red"
            weight = "bold" if val != 0 else "normal"
            attribution_html += f'<span style="color:{color}; font-weight:{weight};" title="{val:.3f}">{word} ({val:.2f}) </span>'
        st.markdown(attribution_html, unsafe_allow_html=True)

        st.subheader("Amharic SHAP-Style Plot")
        fig = plot_attributions(
            words,
            contrib,
            categories=amharic_categories,
            predicted_category=predicted_cat,
        )
        st.pyplot(fig)

    # ------------------------- English -------------------------
    if english_text.strip():
        words, contrib, base_probs, predicted_cat = word_attribution_fast(
            english_text, english_categories, model_name=model_name
        )
        st.subheader("English Prediction")
        st.write(f"**{predicted_cat}**")

        st.subheader("English Category Probabilities")
        for c, p in zip(english_categories, base_probs):
            st.write(f"{c}: {p:.3f}")

        st.subheader("English Word Attributions")
        attribution_html = ""
        for word, val in zip(words, contrib):
            color = "green" if val > 0 else "red"
            weight = "bold" if val != 0 else "normal"
            attribution_html += f'<span style="color:{color}; font-weight:{weight};" title="{val:.3f}">{word} ({val:.2f}) </span>'
        st.markdown(attribution_html, unsafe_allow_html=True)

        st.subheader("English SHAP-Style Plot")
        fig = plot_attributions(
            words,
            contrib,
            categories=english_categories,
            predicted_category=predicted_cat,
        )
        st.pyplot(fig)
