"""scikit-learn: Gaussian NB for numbers, multinomial NB for word counts."""

from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import make_pipeline

X, y = load_iris(return_X_y=True)
print(f"GaussianNB on iris: {cross_val_score(GaussianNB(), X, y, cv=5).mean():.1%}")

texts = [
    "win a free prize now", "cheap meds limited offer", "claim your free reward", "you won cash click now",
    "meeting moved to monday", "lunch tomorrow with the team", "please review the attached report", "notes from today's standup",
]
labels = [1, 1, 1, 1, 0, 0, 0, 0]  # 1 = spam
spam = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0)).fit(texts, labels)  # alpha = Laplace smoothing
tests = ["free cash prize", "team meeting notes"]
print(dict(zip(tests, spam.predict_proba(tests)[:, 1].round(3))))
assert list(spam.predict(tests)) == [1, 0]
