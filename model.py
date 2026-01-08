import pandas as pd
import numpy as np
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel, pipeline
import torch

# TEXT PREPROCESSING

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9.,!? ]", "", text)
    return text.strip()

with open(".txt", "r", encoding="utf-8") as f:
    full_narrative = clean_text(f.read())

# Chunking 

def chunk_text(text, max_words=200):
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunks.append(" ".join(words[i:i+max_words]))
    return chunks


narrative_chunks = chunk_text(full_narrative)

# Sort

df = pd.read_csv("train.csv")

df["narrative"] = df["narrative"].apply(clean_text)
df["backstory"] = df["backstory"].apply(clean_text)

# Optional sorting
df = df.sort_values(by="label")


# Transformer

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")


def embed_text(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).numpy()


def build_features(backstory, narrative_chunks):
    back_vec = embed_text(backstory)
    sims = []

    for chunk in narrative_chunks:
        chunk_vec = embed_text(chunk)
        sim = cosine_similarity(chunk_vec, back_vec)[0][0]
        sims.append(sim)

    return [
        np.mean(sims),                                # consistency
        np.max(sims),                                 # strongest evidence
        np.std(sims),                                 # stability
        np.percentile(sims, 75)
    ]

# model

X = []
y = df["label"].values

#MEOW

for _, row in df.iterrows():
    feats = build_features(row["backstory"], narrative_chunks)
    X.append(feats)

X = np.array(X)

X_train, X_test, y_train, y_test = train_test_split(       # test and train are sep.
    X, y, test_size=0.2, random_state=42
)

clf = LogisticRegression()
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)                      # only take the x as input which contains both the novel and narrative
print(classification_report(y_test, y_pred))

# Rationale Generator

rationale_generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)

def generate_rationale(backstory, narrative_chunks):
    top_chunks = sorted(
        narrative_chunks,
        key=lambda c: cosine_similarity(embed_text(c), embed_text(backstory))[0][0],
        reverse=True
    )[:3]

    prompt = f"""
Backstory:
{backstory}

Narrative Evidence:
{top_chunks}

Explain whether the backstory is supported or contradicted.
"""

    return rationale_generator(prompt, max_length=200)[0]["generated_text"]

# prediction

def predict(backstory):
    feats = np.array(build_features(backstory, narrative_chunks)).reshape(1, -1)
    label = clf.predict(feats)[0]
    rationale = generate_rationale(backstory, narrative_chunks)

    return {
        "Consistency Label": int(label),
        "Evidence Rationale": rationale
    }

result = predict("The character fears abandonment and avoids conflict.")
print(result)