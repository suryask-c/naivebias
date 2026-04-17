import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score

df = pd.read_csv("all-data.csv", encoding="latin-1", header=None,
names=["sentiment", "text"])

print(f"Dataset shape : {df.shape}")
print(f"Class distribution:\n{df['sentiment'].value_counts()}\n")



def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)      
    text = re.sub(r"@\w+|\$[A-Z]+", "", text)        
    text = re.sub(r"[^a-z\s]", "", text)             
    text = re.sub(r"\s+", " ", text).strip()          
    return text

df["clean"] = df["text"].apply(clean_text)



X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["sentiment"],
    test_size=0.2,
    random_state=42,
    stratify=df["sentiment"],
)

print(f"Train size : {len(X_train)}")
print(f"Test size  : {len(X_test)}\n")



model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),      
        sublinear_tf=True,      
    )),
    ("nb", MultinomialNB(alpha=0.5)),  
])

model.fit(X_train, y_train)
print("Model trained.\n")



y_pred = model.predict(X_test)

print("=" * 45)
print("CLASSIFICATION REPORT")
print("=" * 45)
print(classification_report(y_test, y_pred))
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")


fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    display_labels=model.classes_,
    cmap="Blues",
    ax=ax,
)
ax.set_title("Confusion Matrix — Financial Sentiment NB")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Confusion matrix saved to confusion_matrix.png\n")



new_headlines = [
    "$AAPL crushes earnings, iPhone demand surges — strong buy",
    "$TSLA misses delivery targets again, stock tanks in after-hours",
    "$AMZN quarterly revenue in line with analyst estimates",
    "Fed rate hike fears drag markets lower across the board",
    "Biotech firm wins FDA approval, shares rocket 40 percent",
]

print("=" * 45)
print("PREDICTIONS ON NEW HEADLINES")
print("=" * 45)

labels = model.predict(new_headlines)
probs  = model.predict_proba(new_headlines)
classes = model.classes_

for headline, label, prob in zip(new_headlines, labels, probs):
    confidence = max(prob) * 100
    prob_str = "  |  ".join(
        f"{c}: {p*100:.0f}%" for c, p in zip(classes, prob)
    )
    print(f"\nHeadline  : {headline}")
    print(f"Prediction: {label.upper()} ({confidence:.0f}% confidence)")
    print(f"Breakdown : {prob_str}")





print("\n" + "=" * 45)
print("TOP 10 WORDS PER SENTIMENT CLASS")
print("=" * 45)

vectorizer = model.named_steps["tfidf"]
nb_model   = model.named_steps["nb"]
feature_names = vectorizer.get_feature_names_out()

for i, cls in enumerate(nb_model.classes_):
    top_idx = nb_model.feature_log_prob_[i].argsort()[-10:][::-1]
    top_words = [feature_names[j] for j in top_idx]
    print(f"\n{cls.upper():10s}: {', '.join(top_words)}")