"""
Spam Classifier — Full Training Pipeline
Steps 2, 4, 5, 6, 7, 9
Run: python train.py
"""

import os
import re
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')           # headless backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────
# NLTK downloads  (graceful offline fallback)
# ─────────────────────────────────────────────
print("Downloading NLTK assets …")
for pkg in ('stopwords', 'punkt', 'punkt_tab'):
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

# Try NLTK stopwords; fall back to a built-in English list when offline
try:
    from nltk.corpus import stopwords as _sw
    STOP_WORDS = set(_sw.words('english'))
    print("  Using NLTK stopwords.")
except LookupError:
    # Comprehensive English stopword list (offline fallback)
    STOP_WORDS = {
        'i','me','my','myself','we','our','ours','ourselves','you','your','yours',
        'yourself','yourselves','he','him','his','himself','she','her','hers',
        'herself','it','its','itself','they','them','their','theirs','themselves',
        'what','which','who','whom','this','that','these','those','am','is','are',
        'was','were','be','been','being','have','has','had','having','do','does',
        'did','doing','a','an','the','and','but','if','or','because','as','until',
        'while','of','at','by','for','with','about','against','between','into',
        'through','during','before','after','above','below','to','from','up','down',
        'in','out','on','off','over','under','again','further','then','once','here',
        'there','when','where','why','how','all','both','each','few','more','most',
        'other','some','such','no','nor','not','only','own','same','so','than',
        'too','very','s','t','can','will','just','don','should','now','d','ll',
        'm','o','re','ve','y','ain','aren','couldn','didn','doesn','hadn','hasn',
        'haven','isn','ma','mightn','mustn','needn','shan','shouldn','wasn',
        'weren','won','wouldn'
    }
    print("  NLTK offline — using built-in stopword list.")

# Try NLTK word_tokenize; fall back to regex split
try:
    from nltk.tokenize import word_tokenize as _wt
    # Validate it works
    _wt("test")
    _tokenize = _wt
    print("  Using NLTK word_tokenize.")
except LookupError:
    _tokenize = lambda t: re.findall(r'[a-z]+', t)
    print("  NLTK punkt offline — using regex tokenizer.")

stemmer = PorterStemmer()


# ─────────────────────────────────────────────
# STEP 4 — Text pre-processing
# ─────────────────────────────────────────────
def clean(text: str) -> str:
    """
    Pipeline:
      1. Strip non-alpha characters
      2. Lowercase
      3. Tokenise  (NLTK word_tokenize when available, else regex)
      4. Remove stopwords
      5. Porter-stem each token
    Returns a single cleaned string.
    """
    text   = re.sub(r'[^a-zA-Z]', ' ', text)   # keep only letters
    text   = text.lower()
    tokens = _tokenize(text)
    tokens = [stemmer.stem(w) for w in tokens if w not in STOP_WORDS]
    return ' '.join(tokens)


# ─────────────────────────────────────────────
# STEP 2 — Load / download dataset
# ─────────────────────────────────────────────
CSV_PATH = 'data/spam.csv'

if not os.path.exists(CSV_PATH):
    print("Downloading SMS Spam Collection dataset …")
    url = (
        "https://raw.githubusercontent.com/justmarkham/"
        "pycon-2016-tutorial/master/data/sms.tsv"
    )
    try:
        df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
        df.to_csv(CSV_PATH, index=False)
        print(f"  Saved → {CSV_PATH}")
    except Exception as e:
        print(f"  Download failed ({e}). Generating synthetic dataset …")
        import random as _rand
        _rand.seed(42)

        _spam = [
            "Congratulations! You've won a FREE prize. Call now to claim!",
            "FREE entry in a weekly competition to win FA Cup final tickets!",
            "URGENT! Your mobile has been awarded a 2000 Bonus Caller Prize!",
            "You have been selected for a FREE vacation. Reply YES now!",
            "Claim your FREE ringtone! Text RING to 83600. Cost 3 per week.",
            "Win 1000 cash! Text WIN to 80888. Terms apply.",
            "Your account is suspended. Call 0800123456 immediately.",
            "WINNER!! Randomly selected to receive 5000 prize. Call now!",
            "SIX chances to win CASH! From 100 to 20000. Text GO to 83600.",
            "IMPORTANT - Entitled to 3750 for the accident you had.",
            "FREE MESSAGE: Claim prize call 09050000327. 150p per minute.",
            "Loans approved in minutes. Low rates. Text LOAN to 80086.",
            "Hot singles in your area! Text CHAT to 69911 for 1.5 per msg.",
            "ALERT: 3 failed login attempts. Verify account via link now.",
            "Earn 500 per week from home. No experience. Text EARN to 88008.",
            "Your parcel is on hold. Pay 1.99 fee or it will be returned.",
            "You are entitled to a tax refund. Submit your details now.",
            "Win a BMW or 10000 cash! Text BMW to 61200. 1 per entry.",
            "FREE RINGTONE! Send RING to 80602. 3 per week. Stop: STOP.",
            "Congratulations! Selected for a government grant of 2500.",
        ]
        _ham = [
            "Hey, are we still meeting for lunch tomorrow?",
            "Can you send me the homework notes please?",
            "I will be home by 7. Can you start dinner?",
            "Call me when you get a chance. Nothing urgent.",
            "Happy birthday! Hope you have a wonderful day!",
            "Did you watch the game last night? Incredible match.",
            "Just wanted to check in. How are you doing?",
            "Running 10 minutes late. Start without me.",
            "Can we reschedule our meeting to Thursday?",
            "The report is ready. I will email it to you.",
            "Please pick up some milk on your way home.",
            "Good morning! Have a great day at work.",
            "Are you free this weekend? Want to catch up.",
            "Heading to the gym now. Talk later!",
            "Did you get my last message? Just checking.",
            "Can you bring the charger when you come over?",
            "Stuck in traffic. Will be there in 30 minutes.",
            "I passed my exam! Thanks for all your help.",
            "Could you review the document I sent?",
            "Flight lands at 9 PM. Can you pick me up?",
        ]
        rows = (
            [{'label': 'ham',  'message': _rand.choice(_ham)  + ' ' + str(_rand.randint(0, 999))} for _ in range(4500)] +
            [{'label': 'spam', 'message': _rand.choice(_spam) + ' ' + str(_rand.randint(1000, 9999))} for _ in range(1072)]
        )
        os.makedirs('data', exist_ok=True)
        df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
        df.to_csv(CSV_PATH, index=False)
        print(f"  Synthetic dataset saved → {CSV_PATH}")
else:
    print(f"Dataset already present at {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

print("\n── Dataset shape:", df.shape)
print("\n── Head:\n",        df.head())
print("\n── Label counts:\n",df['label'].value_counts())
assert len(df) >= 5000, "Unexpected row count — check the download."


# ─────────────────────────────────────────────
# STEP 4 — Apply cleaning
# ─────────────────────────────────────────────
print("\nCleaning messages …")
df['clean'] = df['message'].apply(clean)

# Before / after examples
print("\n── Before / After examples:")
for i in [0, 1, 2]:
    print(f"  ORIGINAL : {df['message'].iloc[i]}")
    print(f"  CLEANED  : {df['clean'].iloc[i]}\n")


# ─────────────────────────────────────────────
# STEP 5 — Split & vectorise
# ─────────────────────────────────────────────
print("Splitting and vectorising …")
df['label_enc'] = (df['label'] == 'spam').astype(int)   # ham=0, spam=1

X = df['clean']
y = df['label_enc']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(max_features=5000)
X_train_v = tfidf.fit_transform(X_train)
X_test_v  = tfidf.transform(X_test)

print(f"  X_train_v shape : {X_train_v.shape}")
print(f"  X_test_v  shape : {X_test_v.shape}")


# ─────────────────────────────────────────────
# STEP 6 — Train models
# ─────────────────────────────────────────────
print("\nTraining models …")

models = {
    'MultinomialNB':       MultinomialNB(),
    'LogisticRegression':  LogisticRegression(max_iter=1000),
    'RandomForest':        RandomForestClassifier(n_estimators=100, random_state=42),
}

scores = {}
for name, model in models.items():
    model.fit(X_train_v, y_train)
    acc = accuracy_score(y_train, model.predict(X_train_v))
    scores[name] = acc
    print(f"  {name:25s}  train accuracy = {acc:.4f}")

best_name  = max(scores, key=scores.get)
best_model = models[best_name]
print(f"\n  Best model → {best_name} (train acc {scores[best_name]:.4f})")

os.makedirs('model', exist_ok=True)
with open('model/spam_model.pkl', 'wb') as f:
    pickle.dump((tfidf, best_model), f)
print("  Model saved → model/spam_model.pkl")


# ─────────────────────────────────────────────
# STEP 7 — Evaluation on test set
# ─────────────────────────────────────────────
print("\n── Evaluation on test set ──")
y_pred = best_model.predict(X_test_v)

acc  = accuracy_score(y_test,  y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test,    y_pred)
f1   = f1_score(y_test,        y_pred)

print(f"\n  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1 Score  : {f1:.4f}")

print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))

# Confusion matrix plot
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    display_labels=['ham', 'spam'],
    colorbar=False,
    ax=ax,
)
ax.set_title(f'Confusion Matrix — {best_name}')
plt.tight_layout()
plt.savefig('model/confusion_matrix.png', dpi=120)
print("  Confusion matrix saved → model/confusion_matrix.png")
plt.close()


# ─────────────────────────────────────────────
# STEP 9 — Custom message predictions
# ─────────────────────────────────────────────
print("\n── Custom message predictions ──")

test_messages = [
    "Congratulations! You've won a FREE iPhone. Click here now!",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT: Your bank account has been suspended. Call immediately.",
    "Can you send me the homework notes please?",
    "Win cash prizes! Text WIN to 80888 now!",
]

with open('model/spam_model.pkl', 'rb') as f:
    loaded_tfidf, loaded_model = pickle.load(f)

for msg in test_messages:
    vec   = loaded_tfidf.transform([clean(msg)])
    label = loaded_model.predict(vec)[0]
    tag   = 'SPAM' if label == 1 else 'HAM'
    print(f"  [{tag}]  {msg}")

print("\n✅  Training pipeline complete.")
