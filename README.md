# NER Model Comparison (Streamlit App)

This project provides an interactive web application to recognize company names (Organizations) from text using various Open Source Named Entity Recognition (NER) models.

## Features
- **Interactive Web App (`app.py`)**: A Streamlit application to compare multiple models:
    - **spaCy Small** (`en_core_web_sm`): Fast and lightweight.
    - **spaCy Large** (`en_core_web_lg`): Higher accuracy.
    - **BERT** (`dslim/bert-base-NER`): State-of-the-art transformer model (Hugging Face).

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository_url>
    cd NER_check
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Download spaCy models**:
    ```bash
    python -m spacy download en_core_web_sm
    python -m spacy download en_core_web_lg
    ```

## Usage

### Run the Web App
```bash
streamlit run app.py
```
This will open `http://localhost:8501` in your browser. You can select which models to run and compare their results side-by-side.

## Dependencies
- Python 3.8+
- [Streamlit](https://streamlit.io/)
- [spaCy](https://spacy.io/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- [PyTorch](https://pytorch.org/)
