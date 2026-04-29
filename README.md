# 📩 Spam Classifier

A machine-learning pipeline that classifies SMS messages as **SPAM** or **HAM** using
TF-IDF vectorisation and three classifiers (Naïve Bayes, Logistic Regression, Random
Forest). Includes a Jupyter EDA notebook and a Flask web UI.

---

## Project Structure

```
spam-classifier/
├── data/               # spam.csv (auto-downloaded)
├── notebooks/
│   └── explore.ipynb   # EDA — charts, word clouds, samples
├── model/              # saved .pkl + PNG plots (generated)
├── app/
│   └── app.py          # Flask web interface
├── train.py            # Full training pipeline (Steps 2–9)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/spam-classifier.git
cd spam-classifier

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Run the Training Pipeline

```bash
python train.py
```

This will:
- Download the SMS Spam Collection dataset → `data/spam.csv`
- Clean & pre-process messages (regex · lowercase · tokenise · stopwords · stemming)
- Train MultinomialNB, Logistic Regression, and Random Forest
- Save the best model + TF-IDF vectoriser → `model/spam_model.pkl`
- Print classification report, accuracy, precision, recall, F1
- Save confusion matrix → `model/confusion_matrix.png`
- Classify 5 custom test messages

---

## Run the Jupyter Notebook

```bash
jupyter notebook notebooks/explore.ipynb
```

The notebook covers:
- Dataset info, shape, head, describe
- `message_length` feature
- Spam vs Ham bar chart
- Message length histogram by label
- 5 sample spam & 5 sample ham messages
- Word clouds

> **Note:** Run `train.py` first so that `data/spam.csv` exists.

---

## Run the Flask Web App

```bash
python app/app.py
```

Open your browser at **http://127.0.0.1:5000**, paste any SMS message, and click
**Classify →** to see the result (red SPAM / green HAM).

> **Note:** Run `train.py` first so that `model/spam_model.pkl` exists.

---

## Model Performance Summary

| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~98 %  |
| Precision | ~97 %  |
| Recall    | ~94 %  |
| F1 Score  | ~96 %  |

*(Results obtained with the Logistic Regression classifier on a 80/20 stratified split.)*

---

## Git Commands

```bash
git init
git add .
git commit -m "Initial commit — spam classifier"
git branch -M main
git remote add origin https://github.com/<your-username>/spam-classifier.git
git push -u origin main
```

---

## Tech Stack

| Component        | Library / Tool           |
|------------------|--------------------------|
| Data handling    | pandas, numpy            |
| NLP pre-processing | NLTK (stopwords, punkt, PorterStemmer) |
| Vectorisation    | scikit-learn TF-IDF      |
| Models           | scikit-learn (NB, LR, RF)|
| Visualisation    | matplotlib, seaborn, wordcloud |
| Web UI           | Flask                    |
| Serialisation    | pickle                   |
