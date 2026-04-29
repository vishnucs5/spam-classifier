"""
Spam Classifier — Flask Web App
Run: python app/app.py
"""

import os
import re
import sys
import pickle

# Allow importing clean() from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import nltk
from nltk.stem import PorterStemmer
from flask import Flask, request, render_template_string

# ── NLTK setup (offline-safe) ─────────────────────────────────────────────────
for pkg in ('stopwords', 'punkt', 'punkt_tab'):
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

try:
    from nltk.corpus import stopwords as _sw
    STOP_WORDS = set(_sw.words('english'))
except LookupError:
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

try:
    from nltk.tokenize import word_tokenize as _wt
    _wt("test")
    _tokenize = _wt
except LookupError:
    _tokenize = lambda t: re.findall(r'[a-z]+', t)

stemmer = PorterStemmer()


def clean(text: str) -> str:
    """
    Identical pre-processing used during training (offline-safe).
    """
    text   = re.sub(r'[^a-zA-Z]', ' ', text)
    text   = text.lower()
    tokens = _tokenize(text)
    tokens = [stemmer.stem(w) for w in tokens if w not in STOP_WORDS]
    return ' '.join(tokens)


# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'spam_model.pkl')

with open(MODEL_PATH, 'rb') as f:
    tfidf, model = pickle.load(f)

print("✅  Model loaded from", os.path.abspath(MODEL_PATH))

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>📩 Spam Classifier</title>
  <style>
    /* ── Reset & base ── */
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
      min-height: 100vh;
      background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 2rem;
    }

    .card {
      background: rgba(255, 255, 255, 0.05);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 20px;
      padding: 2.5rem 3rem;
      width: 100%;
      max-width: 620px;
      box-shadow: 0 25px 60px rgba(0, 0, 0, 0.4);
    }

    h1 {
      font-size: 1.9rem;
      font-weight: 700;
      color: #e0e0ff;
      margin-bottom: 0.4rem;
      letter-spacing: -0.5px;
    }

    .subtitle {
      color: rgba(200, 200, 255, 0.55);
      font-size: 0.9rem;
      margin-bottom: 2rem;
    }

    label {
      display: block;
      color: #c8c8ff;
      font-size: 0.85rem;
      font-weight: 600;
      letter-spacing: 0.5px;
      text-transform: uppercase;
      margin-bottom: 0.5rem;
    }

    textarea {
      width: 100%;
      min-height: 140px;
      background: rgba(255,255,255,0.07);
      border: 1px solid rgba(255,255,255,0.15);
      border-radius: 12px;
      color: #e8e8ff;
      font-size: 0.97rem;
      padding: 0.85rem 1rem;
      resize: vertical;
      outline: none;
      transition: border-color 0.2s;
    }
    textarea::placeholder { color: rgba(200,200,255,0.3); }
    textarea:focus { border-color: rgba(120,120,255,0.6); }

    button {
      margin-top: 1.2rem;
      width: 100%;
      padding: 0.85rem;
      border: none;
      border-radius: 12px;
      background: linear-gradient(135deg, #7c3aed, #4f46e5);
      color: #fff;
      font-size: 1rem;
      font-weight: 600;
      letter-spacing: 0.3px;
      cursor: pointer;
      transition: opacity 0.2s, transform 0.15s;
    }
    button:hover  { opacity: 0.9; transform: translateY(-1px); }
    button:active { transform: translateY(0); }

    /* ── Result banner ── */
    .result {
      margin-top: 1.6rem;
      padding: 1.2rem 1.5rem;
      border-radius: 14px;
      text-align: center;
    }
    .result .verdict {
      font-size: 1.6rem;
      font-weight: 800;
      letter-spacing: 1px;
    }
    .result .message-preview {
      margin-top: 0.5rem;
      font-size: 0.82rem;
      opacity: 0.65;
      color: #fff;
      font-style: italic;
      word-break: break-word;
    }

    .spam-result {
      background: linear-gradient(135deg, rgba(220,38,38,0.25), rgba(239,68,68,0.1));
      border: 1px solid rgba(220,38,38,0.4);
    }
    .spam-result .verdict { color: #f87171; }
    .spam-result .icon    { font-size: 2rem; }

    .ham-result {
      background: linear-gradient(135deg, rgba(16,185,129,0.25), rgba(52,211,153,0.1));
      border: 1px solid rgba(16,185,129,0.4);
    }
    .ham-result .verdict { color: #34d399; }
    .ham-result .icon    { font-size: 2rem; }

    .footer {
      margin-top: 2rem;
      text-align: center;
      color: rgba(200,200,255,0.3);
      font-size: 0.75rem;
    }
  </style>
</head>
<body>
  <div class="card">
    <h1>📩 Spam Classifier</h1>
    <p class="subtitle">Paste any SMS message to check if it's spam or ham.</p>

    <form method="POST" action="/">
      <label for="message">Your Message</label>
      <textarea
        id="message"
        name="message"
        placeholder="e.g. Congratulations! You've won a FREE prize…"
      >{{ message or '' }}</textarea>
      <button type="submit">Classify →</button>
    </form>

    {% if result %}
      {% if result == 'SPAM' %}
        <div class="result spam-result">
          <div class="icon">🚨</div>
          <div class="verdict"><strong>SPAM</strong></div>
          <div class="message-preview">"{{ message }}"</div>
        </div>
      {% else %}
        <div class="result ham-result">
          <div class="icon">✅</div>
          <div class="verdict"><strong>HAM</strong></div>
          <div class="message-preview">"{{ message }}"</div>
        </div>
      {% endif %}
    {% endif %}

    <p class="footer">Powered by TF-IDF + Naive Bayes / Logistic Regression · scikit-learn</p>
  </div>
</body>
</html>
"""


@app.route('/', methods=['GET', 'POST'])
def index():
    result  = None
    message = None

    if request.method == 'POST':
        message = request.form.get('message', '').strip()
        if message:
            cleaned = clean(message)
            vec     = tfidf.transform([cleaned])
            pred    = model.predict(vec)[0]
            result  = 'SPAM' if pred == 1 else 'HAM'

    return render_template_string(HTML_TEMPLATE, result=result, message=message)


if __name__ == '__main__':
    print("\n🌐  Flask Spam Classifier running at  http://127.0.0.1:5000\n")
    app.run(debug=True)
