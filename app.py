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
from libs import (
    load_accuracy_data,
    word_attribution_fast,
    plot_attributions,
    plot_true_category_distribution,
)

# categories
amharic_categories = ["ስፖርት", "ፖለቲካ", "ቢዝነስ", "መዝናኛ"]
english_categories = ["Sports", "Politics", "Business", "Entertainment"]

# Map Amharic to English for analysis
category_map = {
    "ስፖርት": "Sports",
    "ፖለቲካ": "Politics",
    "ቢዝነስ": "Business",
    "መዝናኛ": "Entertainment",
}


# Streamlit App
st.markdown("<h1 style='text-align: center;'>📊 Ge'ez XAI</h1>", unsafe_allow_html=True)
st.subheader("Compare how AI models interpret and classify Amharic")
# Load data
overall_acc, per_category_acc, category_dist, pred_category_dist, df = (
    load_accuracy_data()
)

# Overall Model Accuracy

st.header("🎯 Model Performance Comparison")

if overall_acc:
    fig_overall = go.Figure(
        data=[
            go.Bar(
                x=list(overall_acc.keys()),
                y=[v * 100 for v in overall_acc.values()],
                text=[f"{v*100:.1f}%" for v in overall_acc.values()],
                textposition="auto",
                marker_color=[
                    "#3498DB",  # clean blue
                    "#E67E22",  # soft orange
                    "#9B59B6",
                ],  # calm purple  # warm muted amber
            )
        ]
    )

    fig_overall.update_layout(
        title="Overall Model Accuracy (correct predictions / total predictions)",
        xaxis_title="Model",
        yaxis_title="Accuracy (%)",
        yaxis_range=[0, 100],
        height=400,
    )

    st.plotly_chart(fig_overall, use_container_width=True)

    # Model Selection & Drill-down
    st.markdown("---")
    st.header("🔍 Detailed Model Analysis")

    selected_model = st.selectbox(
        "Select a model to view detailed performance:",
        ["gemma3", "deepseek-r1", "mistral"],
    )
# Define a modern color palette for the 4 categories
category_colors = {
    "Sports": "#1f77b4",  # soft blue
    "Politics": "#ff7f0e",  # muted orange
    "Business": "#2ca02c",  # medium green
    "Entertainment": "#9467bd",  # soft purple
}

# Inside your per-category analysis section
if per_category_acc and selected_model in per_category_acc:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader(f"📈 Category Accuracy ({selected_model.upper()})")
        cat_acc = per_category_acc[selected_model]

        # Assign colors consistently
        colors = [category_colors[c] for c in cat_acc.keys()]

        fig_cat = go.Figure(
            data=[
                go.Bar(
                    x=list(cat_acc.keys()),
                    y=[v * 100 for v in cat_acc.values()],
                    text=[f"{v*100:.1f}%" for v in cat_acc.values()],
                    textposition="auto",
                    marker_color=colors,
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
        st.subheader(f"📊 Predicted Distribution ({selected_model.upper()})")

        if pred_category_dist and selected_model in pred_category_dist:
            model_pred_dist = pred_category_dist[selected_model]
            pie_colors = [category_colors[c] for c in model_pred_dist.keys()]

            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=list(model_pred_dist.keys()),
                        values=list(model_pred_dist.values()),
                        hole=0.3,
                        marker_colors=pie_colors,
                    )
                ]
            )

            fig_pie.update_layout(height=350)
            st.plotly_chart(fig_pie, use_container_width=True)

# Ground-Truth Category Distribution
if category_dist:
    st.subheader("📌 True Category Distribution (Ground Truth)")
    real_colors = [category_colors[c] for c in category_dist.keys()]

    fig_real = go.Figure(
        data=[
            go.Pie(
                labels=list(category_dist.keys()),
                values=list(category_dist.values()),
                hole=0.3,
                marker_colors=real_colors,
            )
        ]
    )

    fig_real.update_layout(height=500)
    st.plotly_chart(fig_real, use_container_width=True)


st.markdown("---")

# Interactive Classifier

st.header("🤖 Try the Classifier Yourself!")

model_name = st.selectbox(
    "Choose Model",
    ["gemma3", "deepseek-r1", "mistral"],
    index=0,
)

amharic_text = st.text_area("Amharic Text", height=100)
english_text = st.text_area("English Text", height=100)

if st.button("Classify and Explain"):

    # Amharic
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

    # English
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

st.markdown("---")

st.subheader("⚠️ Limitations")

st.markdown(
    """
- The classification of the dataset is not completely clear; we assume the manual labels are correct.  
- Potential overlap of classes; categories have been reduced to 4 from the original 6.  
- The live leave-one-out visualization takes a long time because it makes multiple calls to the model (number of words + 1 times).  
- Lack of corresponding English news translations for direct comparison with Amharic as a baseline.  
- The dataset is unbalanced (e.g., 60% of samples are Sports).  
- The current dataset contains only 100 samples, but over 15,000 additional observations could be used for further testing and potential fine-tuning.
"""
)
