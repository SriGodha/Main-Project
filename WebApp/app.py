# WebApp/app.py
"""
Flask web app to serve your fake-review detector.
This version:
 - reconstructs TF-IDF / CountVectorizer from saved minimal states
 - loads aux scaler from aux_scaler_compat.npz (numPy-version-safe)
 - lazy-loads SentenceTransformer to avoid long startup times
 - loads fold_*_best.weights.h5 from project root and ensembles predictions
"""

import os
import re
import pickle
import numpy as np
from pathlib import Path
from flask import Flask, render_template, request
from gensim.models.doc2vec import Doc2Vec
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import tensorflow as tf
from tensorflow.keras.optimizers import Adam

# Keras layers (copy of training network)
from tensorflow.keras.layers import TimeDistributed, Dense, Softmax, Multiply, GlobalAveragePooling1D
from tensorflow.keras.layers import Input, Masking, Conv1D, BatchNormalization, MaxPooling1D, Dropout
from tensorflow.keras.layers import Bidirectional, LSTM, Concatenate
from tensorflow.keras.models import Model

# ----------------- helper: model builder & attention (same as training) -----------------
def attention_block(inputs):
    score = TimeDistributed(Dense(1))(inputs)
    weights = Softmax(axis=1)(score)
    weighted = Multiply()([inputs, weights])
    out = GlobalAveragePooling1D()(weighted)
    return out

def build_deep_hybrid_with_aux(timesteps, features, aux_dim, num_classes):
    seq_inp = Input(shape=(timesteps, features), name="seq_input")
    x = Masking(mask_value=0.0)(seq_inp)

    c = Conv1D(128, kernel_size=5, padding="same", activation="relu")(x)
    c = BatchNormalization()(c)
    c = Conv1D(128, kernel_size=3, padding="same", activation="relu")(c)
    c = BatchNormalization()(c)
    p = MaxPooling1D(2)(c)
    p = Dropout(0.25)(p)

    c2 = Conv1D(128, kernel_size=3, padding="same", activation="relu")(p)
    c2 = BatchNormalization()(c2)
    c2 = Conv1D(128, kernel_size=3, padding="same", activation="relu")(c2)
    c2 = BatchNormalization()(c2)
    p2 = MaxPooling1D(2)(c2)
    p2 = Dropout(0.25)(p2)

    bl = Bidirectional(LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.0))(p2)
    att = attention_block(bl)
    gap = GlobalAveragePooling1D()(p2)
    seq_merged = Concatenate()([att, gap])

    aux_inp = Input(shape=(aux_dim,), name="aux_input")
    a = Dense(256, activation="relu")(aux_inp)
    a = Dropout(0.3)(a)
    a = Dense(128, activation="relu")(a)
    a = Dropout(0.2)(a)

    merged = Concatenate()([seq_merged, a])
    d = Dense(256, activation="relu")(merged)
    d = Dropout(0.4)(d)
    d = Dense(128, activation="relu")(d)
    d = Dropout(0.3)(d)
    out = Dense(num_classes, activation="softmax", dtype='float32')(d)
    model = Model(inputs=[seq_inp, aux_inp], outputs=out)
    return model

# ----------------- paths & artifacts -----------------
BASE = Path(__file__).resolve().parents[1]   # project root (Godha Project)
ART = BASE / "web_artifacts"

# ----------------- TFIDF / CountVectorizer reconstruction helpers -----------------
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

def identity_tokenizer(x):
    # training used tokenizer=lambda i:i --- identity_tokenizer replicates that
    return x

def load_tfidf_state(name):
    st_path = ART / f"{name}_state.pkl"
    if not st_path.exists():
        raise FileNotFoundError(f"{st_path} not found")
    st = pickle.load(open(st_path, "rb"))
    tv = TfidfVectorizer(tokenizer=identity_tokenizer, lowercase=False, ngram_range=st.get("ngram_range", (1,1)))
    if st.get("vocabulary_") is not None:
        tv.vocabulary_ = st["vocabulary_"]
    if st.get("idf_") is not None:
        tv.idf_ = np.asarray(st["idf_"], dtype=np.float64)
    return tv

def load_countvect_state(name):
    st_path = ART / f"{name}_state.pkl"
    if not st_path.exists():
        raise FileNotFoundError(f"{st_path} not found")
    st = pickle.load(open(st_path, "rb"))
    cv = CountVectorizer(tokenizer=identity_tokenizer, lowercase=False, ngram_range=st.get("ngram_range",(1,1)))
    if st.get("vocabulary_") is not None:
        cv.vocabulary_ = st["vocabulary_"]
    return cv

# load-vectorizers (must exist)
tfidf1 = load_tfidf_state("tfidf1")
tfidf2 = load_tfidf_state("tfidf2")
tfidf3 = load_tfidf_state("tfidf3")
count_vect = load_countvect_state("count_vect")

# ----------------- aux scaler loading (NumPy-version safe) -----------------
aux_scaler = None
svd_aux = None

if (ART / "aux_scaler_compat.npz").exists():
    data = np.load(ART / "aux_scaler_compat.npz", allow_pickle=True)
    class SimpleScaler: pass
    s = SimpleScaler()
    if "mean_" in data: s.mean_ = np.asarray(data["mean_"], dtype=np.float32)
    if "scale_" in data: s.scale_ = np.asarray(data["scale_"], dtype=np.float32)
    if "var_" in data: s.var_ = np.asarray(data["var_"], dtype=np.float32)
    if "n_features_in_" in data:
        try:
            s.n_features_in_ = int(data["n_features_in_"])
        except Exception:
            s.n_features_in_ = int(np.asarray(data["n_features_in_"]))
    s.with_mean = bool(data["with_mean"]) if "with_mean" in data else True
    s.with_std = bool(data["with_std"]) if "with_std" in data else True
    aux_scaler = s
    print("Loaded aux_scaler from aux_scaler_compat.npz")
elif (ART / "aux_scaler.pkl").exists():
    aux_scaler = pickle.load(open(ART / "aux_scaler.pkl", "rb"))
    print("Loaded aux_scaler from pickle (fallback)")
else:
    print("Warning: no aux_scaler artifact found (aux_scaler is None)")

# load optional svd_aux if present (pickled during save)
if (ART / "svd_aux.pkl").exists():
    svd_aux = pickle.load(open(ART / "svd_aux.pkl", "rb"))
    print("Loaded svd_aux.pkl")
else:
    print("svd_aux not found; will skip svd projection if absent")

# ----------------- load doc2vec (optional) -----------------
d2v = None
if (ART / "doc2vec_opinion.d2v").exists():
    d2v = Doc2Vec.load(str(ART / "doc2vec_opinion.d2v"))
    print("Loaded doc2vec_opinion.d2v")
else:
    print("doc2vec not found; using zero token vectors as fallback")

# ----------------- SBERT & VADER (VADER is small; SBERT lazy-loaded) -----------------
vader = SentimentIntensityAnalyzer()
# sbert will be created lazily inside build_single_aux when first needed
_sbert = None

def get_sbert():
    global _sbert
    if _sbert is None:
        from sentence_transformers import SentenceTransformer
        _sbert = SentenceTransformer("all-MiniLM-L6-v2", device='cpu')
    return _sbert

# ----------------- time_steps, dims, label names -----------------
# time_steps saved earlier by you into web_artifacts/time_steps.pkl
time_steps_path = ART / "time_steps.pkl"
if not time_steps_path.exists():
    raise RuntimeError("web_artifacts/time_steps.pkl not found. Run notebook snippet to save time_steps.")
time_steps = pickle.load(open(time_steps_path, "rb"))

# dims from training constants (ensure these match your training run)
svd_dim = 128     # SVD_DIM (set same as training)
aux_dim = 320     # AUX_FINAL_DIM (set same as training)
num_classes = 4

# label names (list of class strings)
if (ART / "label_encoder_classes.pkl").exists():
    label_names = pickle.load(open(ART / "label_encoder_classes.pkl", "rb"))
else:
    label_names = [f"CLASS_{i}" for i in range(num_classes)]

# ----------------- fold weight files (from project root) -----------------
fold_weights = sorted([str(BASE / f) for f in os.listdir(BASE) if f.startswith("fold_") and f.endswith(".weights.h5")])
if not fold_weights:
    raise FileNotFoundError("No fold_*.weights.h5 found in project root. Put your fold weights there.")
print("Found fold weights:", fold_weights)

# ----------------- text cleaning (same regex + stemming as training) -----------------
import snowballstemmer
stemmer = snowballstemmer.EnglishStemmer()
w_re = re.compile(r"\w+", re.I)

# load stoplist if saved; else fallback to nltk stopwords (best-effort)
if (ART / "stoplist.pkl").exists():
    stop = set(pickle.load(open(ART / "stoplist.pkl", "rb")))
else:
    try:
        from nltk.corpus import stopwords
        stop = set(stopwords.words("english"))
    except Exception:
        import nltk
        nltk.download('stopwords')
        stop = set(nltk.corpus.stopwords.words("english"))

def clean_and_stem(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[!\"#%'\(\)\*\+,\-./:;<=>\?@\[\]^_`{\|}~0-9’”“′‘\\\]]", " ", text)
    toks = [t for t in text.lower().split() if t and t not in stop]
    stems = stemmer.stemWords(toks)
    return " ".join([s for s in stems if s])

# ----------------- build single X sequence -----------------
def build_single_X_seq(tokens, svd_dim, time_steps):
    """
    Build X sequence for one example (1, time_steps, svd_dim).
    This replicates training placement:
      - token vectors for positions 0..seq_len-1 (prefers doc2vec, fallback zeros)
      - positions seq_len .. seq_len+9 map to tfidf SVD slots, avg placeholders, pos/tokens/dep slots
    We fill tfidf->svd for tfidf1 if svd_tfidf1 exists; other slots remain zeros unless additional artifacts saved.
    """
    X = np.zeros((1, time_steps, svd_dim), dtype=np.float32)
    seq_len = len(tokens)
    empty_vec = np.zeros(svd_dim, dtype=np.float32)

    # TF-IDF transforms for this single token list (vectorizers expect token lists)
    tf1 = tfidf1.transform([tokens])
    tf2 = tfidf2.transform([tokens])
    tf3 = tfidf3.transform([tokens])

    # apply svd_tfidf1 if available
    tf1_svd_vec = np.zeros(svd_dim, dtype=np.float32)
    if (ART / "svd_tfidf1.pkl").exists():
        try:
            svd_tfidf1 = pickle.load(open(ART / "svd_tfidf1.pkl", "rb"))
            tf1_svd_vec = svd_tfidf1.transform(tf1).reshape(-1)[:svd_dim]
        except Exception:
            tf1_svd_vec = np.zeros(svd_dim, dtype=np.float32)

    # placeholders for tfidf2/3 svd vectors (if you saved them, add similar logic)
    tf2_svd_vec = np.zeros(svd_dim, dtype=np.float32)
    tf3_svd_vec = np.zeros(svd_dim, dtype=np.float32)

    for j in range(time_steps):
        if j < seq_len:
            tok = tokens[j]
            vec = None
            if d2v is not None:
                try:
                    vec = d2v.wv[tok]
                except Exception:
                    vec = None
            if vec is None:
                vec = np.zeros(svd_dim, dtype=np.float32)
            v = np.asarray(vec, dtype=np.float32)
            if v.shape[0] >= svd_dim:
                X[0, j, :] = v[:svd_dim]
            else:
                tmp = np.zeros(svd_dim, dtype=np.float32)
                tmp[:v.shape[0]] = v
                X[0, j, :] = tmp
        elif j == seq_len:
            X[0, j, :] = tf1_svd_vec
        elif j == seq_len + 1:
            X[0, j, :] = tf2_svd_vec
        elif j == seq_len + 2:
            X[0, j, :] = tf3_svd_vec
        elif j == seq_len + 3:
            X[0, j, :] = np.zeros(svd_dim, dtype=np.float32)  # avg1 placeholder
        elif j == seq_len + 4:
            X[0, j, :] = np.zeros(svd_dim, dtype=np.float32)  # avg2 placeholder
        elif j == seq_len + 5:
            X[0, j, :] = np.zeros(svd_dim, dtype=np.float32)  # avg3 placeholder
        elif j == seq_len + 6:
            X[0, j, :] = np.zeros(svd_dim, dtype=np.float32)  # pos tags slot
        elif j == seq_len + 7:
            X[0, j, :] = np.zeros(svd_dim, dtype=np.float32)  # pos slot
        elif j == seq_len + 8:
            X[0, j, :] = np.zeros(svd_dim, dtype=np.float32)  # tokens slot
        elif j == seq_len + 9:
            X[0, j, :] = np.zeros(svd_dim, dtype=np.float32)  # dep slot
        else:
            X[0, j, :] = empty_vec

    return X

# ----------------- build single AUX vector (robust) -----------------
def build_single_aux(text):
    """
    Build aux features for a single review, then scale and project with SVD.
    This function ensures the produced aux vector length matches what the saved
    aux_scaler / svd_aux expect by padding or truncating as needed.
    """
    # 1) lazy SBERT + VADER features (same as before)
    sbert = get_sbert()  # lazy init
    s = sbert.encode([text], convert_to_numpy=True)[0]         # e.g. 384-d by default
    vs = vader.polarity_scores(text)
    vader_vec = np.array([vs['neg'], vs['neu'], vs['pos'], vs['compound']], dtype=np.float32)
    base = np.concatenate([s.astype(np.float32), vader_vec.astype(np.float32)])   # raw base vector

    # 2) determine expected raw feature length from artifacts (prefer svd_aux, else aux_scaler, else fallback aux_dim)
    expected_from_svd = getattr(svd_aux, "n_features_in_", None) if svd_aux is not None else None
    expected_from_scaler = getattr(aux_scaler, "n_features_in_", None) if aux_scaler is not None else None
    expected = expected_from_svd or expected_from_scaler or aux_dim

    # debug print (helpful in logs)
    print(f"[build_single_aux] raw base length={base.shape[0]}, expected={expected}, "
          f"svd_n={expected_from_svd}, scaler_n={expected_from_scaler}")

    # 3) pad or truncate the base to match expected length
    if base.shape[0] == expected:
        aligned = base
    elif base.shape[0] < expected:
        tmp = np.zeros(expected, dtype=np.float32)
        tmp[:base.shape[0]] = base
        aligned = tmp
        print(f"[build_single_aux] PADDING aux vector: from {base.shape[0]} -> {expected}")
    else:  # base longer than expected
        aligned = base[:expected]
        print(f"[build_single_aux] TRUNCATING aux vector: from {base.shape[0]} -> {expected}")

    arr = aligned.reshape(1, -1).astype(np.float32)  # shape (1, expected)

    # 4) apply aux_scaler if available (robust handling if saved as SimpleScaler-like)
    aux_scaled = arr
    if aux_scaler is not None:
        # attempt to use mean_/scale_ if present, else try var_ -> compute scale
        try:
            if hasattr(aux_scaler, "mean_") and hasattr(aux_scaler, "scale_"):
                mean = np.asarray(aux_scaler.mean_, dtype=np.float32).reshape(1, -1)
                scale = np.asarray(aux_scaler.scale_, dtype=np.float32).reshape(1, -1)
                scale = np.where(scale == 0, 1.0, scale)
                aux_scaled = (arr - mean) / scale
            elif hasattr(aux_scaler, "mean_") and hasattr(aux_scaler, "var_"):
                mean = np.asarray(aux_scaler.mean_, dtype=np.float32).reshape(1, -1)
                var = np.asarray(aux_scaler.var_, dtype=np.float32).reshape(1, -1)
                std = np.sqrt(np.where(var == 0, 1.0, var)).reshape(1, -1)
                aux_scaled = (arr - mean) / std
            else:
                # unknown scaler shape: attempt naive subtraction if lengths match
                print("[build_single_aux] aux_scaler present but missing mean_/scale_/var_. Skipping scaling.")
                aux_scaled = arr
        except Exception as e:
            print(f"[build_single_aux] Exception while applying aux_scaler: {e}. Proceeding without scaling.")
            aux_scaled = arr

    # 5) apply svd projection if available
    if svd_aux is not None:
        try:
            aux_proj = svd_aux.transform(aux_scaled)
        except Exception as e:
            # If transform fails due to shape mismatch, show detailed info and fallback to aux_scaled
            print("[build_single_aux] svd_aux.transform failed:", e)
            print("svd_aux.n_features_in_:", getattr(svd_aux, "n_features_in_", None))
            print("aux_scaled.shape:", aux_scaled.shape)
            aux_proj = aux_scaled
    else:
        aux_proj = aux_scaled

    return aux_proj.astype(np.float32)

# ----------------- ensemble prediction -----------------
def ensemble_predict(X_seq, aux_vec):
    preds = np.zeros((1, num_classes), dtype=np.float32)
    for ck in fold_weights:
        tf.keras.backend.clear_session()
        model = build_deep_hybrid_with_aux(time_steps, svd_dim, aux_dim, num_classes)
        model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy')
        model.load_weights(ck)
        p = model.predict([X_seq, aux_vec], verbose=0)
        preds += p
        del model
    preds /= max(1, len(fold_weights))
    return preds

# ----------------- Flask app & routes -----------------
app = Flask(__name__, template_folder=str(BASE / "WebApp" / "templates"))

# --- Startup debug info for aux artifacts ---
print("=== AUX ARTIFACTS INFO ===")
print("aux_dim (code constant):", aux_dim)
if aux_scaler is not None:
    print("aux_scaler.n_features_in_:", getattr(aux_scaler, "n_features_in_", None))
    try:
        print("aux_scaler.mean_.shape:", np.asarray(aux_scaler.mean_).shape)
    except Exception:
        print("aux_scaler.mean_: unavailable or not array-like")
else:
    print("aux_scaler: None")

if svd_aux is not None:
    print("svd_aux.n_features_in_:", getattr(svd_aux, "n_features_in_", None))
    print("svd_aux.n_components_:", getattr(svd_aux, "n_components_", None))
else:
    print("svd_aux: None")
print("===========================")

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    review = request.form.get("review", "")
    cleaned = clean_and_stem(review)
    tokens = re.findall(w_re, cleaned.lower())
    X_seq = build_single_X_seq(tokens, svd_dim, time_steps)
    aux_vec = build_single_aux(review)
    preds = ensemble_predict(X_seq, aux_vec)
    probs = preds[0].tolist()
    top_idx = int(np.argmax(probs))
    label = label_names[top_idx] if label_names else f"Class_{top_idx}"
    confidence = round(100.0 * float(probs[top_idx]), 2)
    return render_template("result.html", review=review, label=label, confidence=confidence, probs=probs)

if __name__ == "__main__":
    print("Starting Flask app (visit http://127.0.0.1:5000/ )")
    app.run(debug=False, port=5000, use_reloader=False)
