# Explainability in Language: Amharic 
## Overview
This project focuses on building an explainable machine learning pipeline for classifying Amharic news articles into predefined categories. The system leverages advanced language models, explainability techniques, and visualization tools to provide insights into model predictions. The primary goal is to ensure transparency and interpretability in the classification process.

## Key Features
1. **Amharic News Classification**
   - Classifies news articles into one of the following categories:
     - ስፖርት (Sports)
     - ፖለቲካ (Politics)
     - ቢዝነስ (Business)
     - መዝናኛ (Entertainment)
   - Supports multiple models, including `gemma3`, `deepseek-r1`, and `mistral`.

2. **Explainability**
   - Compares how different models categorize Amharic news that has been collected and labeled beforehand.
   - Provides word-level attributions to explain the contribution of each word to the predicted category and generates SHAP-style plots to visualize cumulative word contributions.

3. **Interactive Dashboard**
   - Built using Streamlit to allow users to interact with the classifier. Users can input Amharic or English text and view predictions along with SHAP explanations.

4. **Model Evaluation**
   - Compares the performance of different models on a test dataset.
   - Visualizes the distribution of predicted categories across models.

## Project Structure
- **`app.py`** — The main Streamlit app for interactive classification and visualization.  
- **`amh_text_eval.py`** — Utility functions for evaluating models, extracting JSON from model outputs, and generating predictions.

## Installation

### Prerequisites
- Python 3.10  
- Conda or a virtual environment  

### Install Ollama
Download and install Ollama from the [official website](https://ollama.com/download). Then run the following commands:
```bash
ollama run deepseek-r1
ollama run gemma3
ollama run mistral
```

### Required Libraries

Install the required libraries using:
```bash
pip install -r requirements.txt
```

### Fonts for Amharic Visualization

Install the Noto Sans Ethiopic and Noto Mono fonts:
```bash
brew install --cask font-noto-sans-ethiopic
brew install --cask font-noto-mono
```
*if still doesnt work then change 'fname="/Users/Meron/Library/Fonts/NotoSansEthiopic-Regular.ttf"' from app.py to where the fonts are*

## Usage
**Run the Streamlit App**
```bash
streamlit run app.py
```

**Evaluate Models**
Run the evaluation script:
```bash
python amh_text_eval.py
```

Notes
- *Ensure the Ollama models are running before starting the Streamlit app.*
- *If you encounter font rendering issues for Amharic, confirm the fonts are installed and restart your browser or the app.*

*The above readme was generated with co-pilot GPT-4o 6 am on November 24, 2025 using the python files in the document*
