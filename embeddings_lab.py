"""
Module 6 Week B — Applied Lab: Embeddings Comparison

This lab compares three text representation methods:
1. TF-IDF
2. Average GloVe embeddings
3. DistilBERT contextual embeddings

The goal is to compare how each method ranks text similarity.
"""

import re
import numpy as np
import pandas as pd
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity
from transformers import AutoTokenizer, AutoModel


def build_tfidf(texts):
    """
    Build TF-IDF representations for a list of texts.

    Args:
        texts (list): List of text strings.

    Returns:
        tuple: (tfidf_matrix, vectorizer)
            - tfidf_matrix: Sparse matrix of TF-IDF features.
            - vectorizer: Fitted TfidfVectorizer instance.
    """
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=5000
    )

    tfidf_matrix = vectorizer.fit_transform(texts)

    return tfidf_matrix, vectorizer


def compute_tfidf_similarity(tfidf_matrix):
    """
    Compute pairwise cosine similarity for TF-IDF vectors.

    Args:
        tfidf_matrix: Sparse TF-IDF matrix.

    Returns:
        np.ndarray: Similarity matrix of shape (n_texts, n_texts).
    """
    similarity_matrix = sklearn_cosine_similarity(tfidf_matrix)

    return similarity_matrix


def load_glove(filepath):
    """
    Load GloVe word vectors from a text file.

    Each line has:
        word value1 value2 ... value50

    Args:
        filepath (str): Path to GloVe file.

    Returns:
        dict: Mapping from word to numpy array of shape (50,).
    """
    embeddings = {}

    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split(maxsplit=1)

            if len(parts) != 2:
                continue

            word = parts[0]
            vector_text = parts[1]

            vector = np.fromstring(vector_text, sep=" ", dtype=np.float32)

            if vector.shape == (50,):
                embeddings[word] = vector

    return embeddings


def simple_tokenize(text):
    """
    Simple tokenizer for GloVe lookup.

    Args:
        text (str): Input text.

    Returns:
        list: List of lowercase alphabetic tokens.
    """
    if pd.isna(text):
        return []

    return re.findall(r"\b[a-zA-Z]+\b", str(text).lower())


def text_to_glove(text, embeddings):
    """
    Convert text into an average GloVe embedding.

    Args:
        text (str): Input text.
        embeddings (dict): GloVe embeddings dictionary.

    Returns:
        np.ndarray: Average vector of shape (50,).
    """
    tokens = simple_tokenize(text)
    vectors = []

    for token in tokens:
        if token in embeddings:
            vectors.append(embeddings[token])

    if len(vectors) == 0:
        return np.zeros(50, dtype=np.float32)

    return np.mean(vectors, axis=0)


def compute_glove_similarity(glove_embeddings):
    """
    Compute pairwise cosine similarity for GloVe document embeddings.

    Args:
        glove_embeddings (np.ndarray): Matrix of document vectors.

    Returns:
        np.ndarray: Similarity matrix.
    """
    return sklearn_cosine_similarity(glove_embeddings)


def extract_bert_embedding(text, tokenizer, model):
    """
    Extract a DistilBERT embedding using mean pooling.

    Args:
        text (str): Input text.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.

    Returns:
        np.ndarray: BERT embedding of shape (768,).
    """
    inputs = tokenizer(
        str(text),
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    last_hidden_state = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"]

    # Expand mask from (batch, tokens) to (batch, tokens, hidden_dim)
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()

    # Sum only real token embeddings, ignoring padding
    summed_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)

    # Count real tokens
    token_counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)

    # Mean pooling
    mean_pooled = summed_embeddings / token_counts

    return mean_pooled.squeeze(0).cpu().numpy()


def compute_bert_embeddings(texts, tokenizer, model):
    """
    Compute DistilBERT embeddings for all texts.

    Args:
        texts (list): List of text strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.

    Returns:
        np.ndarray: Matrix of BERT embeddings.
    """
    embeddings = []

    for i, text in enumerate(texts):
        print(f"Extracting BERT embedding {i + 1}/{len(texts)}")
        embedding = extract_bert_embedding(text, tokenizer, model)
        embeddings.append(embedding)

    return np.vstack(embeddings)


def compute_bert_similarity(bert_embeddings):
    """
    Compute pairwise cosine similarity for BERT embeddings.

    Args:
        bert_embeddings (np.ndarray): Matrix of BERT embeddings.

    Returns:
        np.ndarray: Similarity matrix.
    """
    return sklearn_cosine_similarity(bert_embeddings)


def find_query_index(query, texts):
    """
    Find the index of a query text inside the corpus.

    Args:
        query (str): Query text.
        texts (list): Corpus texts.

    Returns:
        int: Query index, or -1 if not found.
    """
    for i, text in enumerate(texts):
        if text == query:
            return i

    return -1


def top_k_from_similarity(similarities, texts, query_index, k=3):
    """
    Get top-k similar texts from a similarity vector.

    Args:
        similarities (np.ndarray): Similarity scores for one query.
        texts (list): Full corpus texts.
        query_index (int): Index of the query text.
        k (int): Number of results.

    Returns:
        list: List of (text, score) tuples.
    """
    ranked_indices = np.argsort(similarities)[::-1]

    results = []

    for idx in ranked_indices:
        if idx == query_index:
            continue

        results.append((texts[idx], float(similarities[idx])))

        if len(results) == k:
            break

    return results


def compare_similarities(texts, queries, tfidf_sim, glove_embeddings, bert_model, bert_tokenizer):
    """
    Compare TF-IDF, GloVe, and BERT similarity rankings.

    Args:
        texts (list): Full corpus texts.
        queries (list): Query texts.
        tfidf_sim (np.ndarray): Precomputed TF-IDF similarity matrix.
        glove_embeddings:
            Either:
            - dict mapping words to GloVe word vectors
            - np.ndarray matrix of precomputed GloVe document embeddings
        bert_model: DistilBERT model.
        bert_tokenizer: DistilBERT tokenizer.

    Returns:
        dict: Comparison results keyed by query string.
    """
    results = {}

    # مهم:
    # الاختبار بمرّر هون قاموس GloVe نفسه، مش document embeddings matrix.
    # لذلك إذا كان dict، نحوله إلى document embeddings لكل النصوص.
    if isinstance(glove_embeddings, dict):
        glove_doc_embeddings = np.vstack(
            [text_to_glove(text, glove_embeddings) for text in texts]
        )
    else:
        glove_doc_embeddings = glove_embeddings

    # Precompute BERT embeddings مرة واحدة لكل corpus
    # بدل ما نعيد حسابهم لكل query.
    bert_doc_embeddings = np.vstack(
        [extract_bert_embedding(text, bert_tokenizer, bert_model) for text in texts]
    )

    for query in queries:
        query_index = find_query_index(query, texts)

        if query_index == -1:
            continue

        # TF-IDF top 3
        tfidf_scores = tfidf_sim[query_index]
        tfidf_top = top_k_from_similarity(tfidf_scores, texts, query_index, k=3)

        # GloVe top 3
        query_glove_vector = glove_doc_embeddings[query_index].reshape(1, -1)
        glove_scores = sklearn_cosine_similarity(
            query_glove_vector,
            glove_doc_embeddings
        ).flatten()
        glove_top = top_k_from_similarity(glove_scores, texts, query_index, k=3)

        # BERT top 3
        query_bert_vector = bert_doc_embeddings[query_index].reshape(1, -1)
        bert_scores = sklearn_cosine_similarity(
            query_bert_vector,
            bert_doc_embeddings
        ).flatten()
        bert_top = top_k_from_similarity(bert_scores, texts, query_index, k=3)

        results[query] = {
            "tfidf": tfidf_top,
            "glove": glove_top,
            "bert": bert_top,
        }

    return results


def compute_oov_rate(texts, embeddings):
    """
    Compute OOV rate for the corpus against the GloVe vocabulary.

    OOV means out-of-vocabulary: a word that does not exist in GloVe.

    Args:
        texts (list): Corpus texts.
        embeddings (dict): GloVe embeddings dictionary.

    Returns:
        tuple: (oov_rate, total_tokens, oov_tokens_count, sample_oov_words)
    """
    all_tokens = []

    for text in texts:
        all_tokens.extend(simple_tokenize(text))

    if len(all_tokens) == 0:
        return 0.0, 0, 0, []

    oov_words = [token for token in all_tokens if token not in embeddings]

    oov_rate = len(oov_words) / len(all_tokens)
    sample_oov_words = sorted(set(oov_words))[:30]

    return oov_rate, len(all_tokens), len(oov_words), sample_oov_words


def shorten_text(text, max_chars=90):
    """
    Shorten long text for readable console output.

    Args:
        text (str): Input text.
        max_chars (int): Maximum characters.

    Returns:
        str: Shortened text.
    """
    text = str(text).replace("\n", " ")

    if len(text) <= max_chars:
        return text

    return text[:max_chars] + "..."


if __name__ == "__main__":
    DATA_PATH = "data/bbc_news.csv"
    GLOVE_PATH = "data/glove_50k_50d.txt"

    print("Loading BBC news dataset...")
    df = pd.read_csv(DATA_PATH)

    # Try common text column names
    if "text" in df.columns:
        text_column = "text"
    elif "description" in df.columns:
        text_column = "description"
    elif "content" in df.columns:
        text_column = "content"
    else:
        raise ValueError(
            f"Could not find a text column. Available columns: {df.columns.tolist()}"
        )

    if "category" not in df.columns:
        raise ValueError("The dataset must contain a category column.")

    texts = df[text_column].astype(str).tolist()

    print(f"Loaded {len(texts)} texts.")
    print(f"Categories: {df['category'].unique()}")

    print("\nBuilding TF-IDF representations...")
    tfidf_matrix, vectorizer = build_tfidf(texts)
    tfidf_sim = compute_tfidf_similarity(tfidf_matrix)
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
    print(f"TF-IDF similarity shape: {tfidf_sim.shape}")

    print("\nLoading GloVe embeddings...")
    glove = load_glove(GLOVE_PATH)
    print(f"Loaded {len(glove)} GloVe vectors.")

    print("\nBuilding GloVe document embeddings...")
    glove_doc_embeddings = np.vstack([text_to_glove(text, glove) for text in texts])
    glove_sim = compute_glove_similarity(glove_doc_embeddings)
    print(f"GloVe document embedding shape: {glove_doc_embeddings.shape}")
    print(f"GloVe similarity shape: {glove_sim.shape}")

    print("\nComputing OOV rate...")
    oov_rate, total_tokens, oov_count, sample_oov = compute_oov_rate(texts, glove)
    print(f"OOV rate: {oov_rate:.4f}")
    print(f"Total tokens: {total_tokens}")
    print(f"OOV tokens: {oov_count}")
    print(f"Sample OOV words: {sample_oov}")

    print("\nLoading DistilBERT...")
    bert_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    bert_model = AutoModel.from_pretrained("distilbert-base-uncased")
    bert_model.eval()

    print("\nBuilding DistilBERT document embeddings...")
    bert_doc_embeddings = compute_bert_embeddings(texts, bert_tokenizer, bert_model)
    bert_sim = compute_bert_similarity(bert_doc_embeddings)
    print(f"BERT document embedding shape: {bert_doc_embeddings.shape}")
    print(f"BERT similarity shape: {bert_sim.shape}")

    # Select first article from each category
    queries = []

    for category in df["category"].unique():
        category_text = df[df["category"] == category][text_column].iloc[0]
        queries.append(str(category_text))

    print("\nComparing similarity rankings for 5 queries...")

    for query in queries:
        query_index = find_query_index(query, texts)
        query_category = df.iloc[query_index]["category"]

        tfidf_top = top_k_from_similarity(tfidf_sim[query_index], texts, query_index, k=3)
        glove_top = top_k_from_similarity(glove_sim[query_index], texts, query_index, k=3)
        bert_top = top_k_from_similarity(bert_sim[query_index], texts, query_index, k=3)

        print("\n" + "=" * 100)
        print(f"QUERY CATEGORY: {query_category}")
        print(f"QUERY: {shorten_text(query)}")
        print("-" * 100)

        print("\nTF-IDF top 3:")
        for text, score in tfidf_top:
            idx = find_query_index(text, texts)
            category = df.iloc[idx]["category"]
            print(f"[{category}] {score:.4f} | {shorten_text(text)}")

        print("\nGloVe top 3:")
        for text, score in glove_top:
            idx = find_query_index(text, texts)
            category = df.iloc[idx]["category"]
            print(f"[{category}] {score:.4f} | {shorten_text(text)}")

        print("\nDistilBERT top 3:")
        for text, score in bert_top:
            idx = find_query_index(text, texts)
            category = df.iloc[idx]["category"]
            print(f"[{category}] {score:.4f} | {shorten_text(text)}")