import streamlit as st
import spacy
from transformers import pipeline

# Set page configuration
st.set_page_config(page_title="NER Model Comparison", page_icon="🏢", layout="wide")

# App Title and Description
st.title("🏢 NER Model Comparison for Company Names")
st.write("Compare different open-source models to identify Company Names (Organizations).")

# --- Model Loading Functions ---

@st.cache_resource
def load_spacy_small():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")

@st.cache_resource
def load_spacy_large():
    try:
        return spacy.load("en_core_web_lg")
    except OSError:
        # We don't auto-download large model here to avoid UI freeze, 
        # but user has installed it via command line.
        st.error("Model 'en_core_web_lg' not found. Please run `python -m spacy download en_core_web_lg`.")
        return None

@st.cache_resource
def load_bert_pipeline():
    # Load dslim/bert-base-NER for substantial improvements over default
    return pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

# --- Sidebar Controls ---

st.sidebar.header("Model Selection")
use_spacy_sm = st.sidebar.checkbox("spaCy Small (Fast)", value=True)
use_spacy_lg = st.sidebar.checkbox("spaCy Large (More Accurate)", value=True)
use_bert = st.sidebar.checkbox("BERT (Hugging Face)", value=False)

# --- User Input ---

text_input = st.text_area("Enter Text:", height=150, value="Hugging Face is competing with OpenAI and Microsoft in the AI sector.")

if st.button("Analyze & Compare"):
    if not text_input.strip():
        st.warning("Please enter text.")
    else:
        results = {}

        # 1. spaCy Small
        if use_spacy_sm:
            nlp_sm = load_spacy_small()
            doc_sm = nlp_sm(text_input)
            results["spaCy Small"] = list(set([ent.text for ent in doc_sm.ents if ent.label_ == "ORG"]))

        # 2. spaCy Large
        if use_spacy_lg:
            nlp_lg = load_spacy_large()
            if nlp_lg:
                doc_lg = nlp_lg(text_input)
                results["spaCy Large"] = list(set([ent.text for ent in doc_lg.ents if ent.label_ == "ORG"]))
            else:
                results["spaCy Large"] = ["Error loading model"]

        # 3. BERT
        if use_bert:
            with st.spinner("Loading BERT model... this might take a moment"):
                ner_bert = load_bert_pipeline()
                bert_out = ner_bert(text_input)
                # BERT uses different labels, usually I-ORG, B-ORG or just ORG depending on aggregation
                # With aggregation_strategy="simple", entity_group is used.
                bert_orgs = list(set([item['word'] for item in bert_out if item['entity_group'] == 'ORG']))
                results["BERT (dslim/bert-base-NER)"] = bert_orgs

        # Display Results
        st.markdown("### Comparison Results")
        
        cols = st.columns(len(results))
        
        for i, (model_name, orgs) in enumerate(results.items()):
            with cols[i]:
                st.subheader(model_name)
                if orgs and orgs != ["Error loading model"]:
                    st.success(f"Found {len(orgs)}")
                    for org in orgs:
                        st.write(f"- {org}")
                elif orgs == ["Error loading model"]:
                    st.error("Model not found")
                else:
                    st.info("No companies found")
