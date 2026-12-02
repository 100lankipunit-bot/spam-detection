from pathlib import Path
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA = Path(__file__).resolve().parent / 'data' / 'SMSSpamCollection'
URLS = (
    'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip',
    'https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip',
)


def download_dataset(path=DATA):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for url in URLS:
        try:
            print('Downloading UCI SMS Spam Collection...', flush=True)
            with urlopen(url, timeout=25) as response:
                archive = response.read()
            with ZipFile(BytesIO(archive)) as z:
                name = next(n for n in z.namelist() if n.rsplit('/', 1)[-1] == 'SMSSpamCollection')
                raw = z.read(name)
            path.write_bytes(raw)
            return
        except Exception as exc:
            print(f'Download failed: {exc}', flush=True)
    raise RuntimeError('Download the UCI ZIP manually, extract SMSSpamCollection into data/, and run again.')


def load_dataset(path):
    rows = {}
    conflicts = set()
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        label, sep, message = line.partition('\t')
        message = message.strip()
        if not sep or label not in ('ham', 'spam') or not message:
            continue
        key = ' '.join(message.lower().split())
        if key in rows and rows[key][0] != label:
            conflicts.add(key)
        else:
            rows[key] = (label, message)
    clean = [row for key, row in rows.items() if key not in conflicts]
    labels = [label for label, _ in clean]
    if min(Counter(labels).get('ham', 0), Counter(labels).get('spam', 0)) < 5:
        raise ValueError('Dataset must contain at least five unique messages in each class.')
    return [message for _, message in clean], labels


def train_model(path=DATA):
    messages, labels = load_dataset(path)
    X_train, X_test, y_train, y_test = train_test_split(
        messages, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)),
    ])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    matrix = confusion_matrix(y_test, predicted, labels=['ham', 'spam'])
    stats = {
        'total': len(labels), 'ham': labels.count('ham'), 'spam': labels.count('spam'),
        'train': len(y_train), 'test': len(y_test),
        'accuracy': float(accuracy_score(y_test, predicted)),
        'precision': float(precision_score(y_test, predicted, pos_label='spam', zero_division=0)),
        'recall': float(recall_score(y_test, predicted, pos_label='spam', zero_division=0)),
        'f1': float(f1_score(y_test, predicted, pos_label='spam', zero_division=0)),
        'matrix': matrix.tolist(),
    }
    return model, stats


def predict(model, message):
    message = message.strip()
    if not message or len(message) > 5000:
        raise ValueError('Enter a message between 1 and 5000 characters.')
    probabilities = dict(zip(model.classes_, model.predict_proba([message])[0]))
    label = str(model.predict([message])[0])
    return {'label': label, 'confidence': float(probabilities[label]),
            'spam_probability': float(probabilities['spam'])}


if __name__ == '__main__':
    download_dataset()
    _, stats = train_model()
    for key, value in stats.items():
        print(f'{key}: {value:.2%}' if isinstance(value, float) else f'{key}: {value}')
