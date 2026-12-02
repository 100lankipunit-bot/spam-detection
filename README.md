# SpamCheck — SMS Spam Detection

A local machine learning web application that classifies English SMS messages as spam or ham (normal messages). Built with Python, scikit-learn, HTML, CSS and JavaScript. No API key or database is needed.

## Run on macOS

Use Python 3.10–3.13 (3.12 recommended). If needed, install Python from https://www.python.org/downloads/macos/.

Open Terminal inside the extracted project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

The application opens at http://127.0.0.1:8501. Internet is required for installing dependencies and downloading the dataset on the first run only. If the download fails, follow [data/README.md](data/README.md). If port 8501 is busy, run `python app.py --port 8502`. Stop the server using Ctrl+C.

On subsequent runs, enter the folder, activate `.venv`, and run `python app.py` again.

## How it works

1. Download and load the UCI SMS Spam Collection (originally 5,574 messages).
2. Remove duplicate messages and conflicting labels.
3. Use a reproducible stratified 80:20 train-test split.
4. Fit a TF-IDF vectorizer on training text to convert words and two-word phrases into numeric features.
5. Train Logistic Regression with balanced class weights.
6. Evaluate on the test set: accuracy, spam precision, spam recall, F1 and confusion matrix.
7. Classify a new message and display its estimated probabilities.

The model is trained at startup and remains in memory. Test data is not used to fit the vectorizer or classifier. Metrics are calculated on the actual data, never hard-coded.

## Examples

- Spam: `Congratulations! You have won a free cash prize. Call now to claim your reward!`
- Ham: `Hey, are we meeting at college tomorrow morning?`

These are intended demonstration examples, not guaranteed predictions. Confidence is the model's estimated probability, not a certainty or accuracy score.

## Files

- `app.py`: local HTTP server and prediction API
- `model.py`: data loading, training, evaluation and prediction
- `index.html`: browser dashboard and message input
- `requirements.txt`: Python dependencies
- `tests/test_app.py`: offline smoke tests using original synthetic test messages
- `data/README.md`: dataset attribution and download instructions

## Test

```bash
python -m unittest discover -s tests -v
```

Run `python model.py` to train on the full downloaded dataset and print held-out evaluation metrics in Terminal. The synthetic smoke tests verify code and API behavior; they do not establish real-world accuracy.

## Publish to GitHub

Create an empty public repository called `spam-detection` on GitHub. Do not initialize it with a README. Then run the following from the project folder, replacing `YOUR_USERNAME` with your GitHub username:

```bash
git init
git add .
git commit -m "Initial SMS spam detection project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/spam-detection.git
git push -u origin main
```

Alternatively, use the GitHub website's Add file > Upload files and upload the project contents (not the ZIP or the `.venv` folder). If using the web interface, make sure `.gitignore` is uploaded too. GitHub hosts the source code; it does not automatically run the Python server.

## Limitations and privacy

Designed for English SMS, not all email, modern scams, or Hinglish. False positives and false negatives are possible. The model is not probability-calibrated separately. Inputs are processed locally and not intentionally saved. Do not enter sensitive messages or use this as your sole security filter.

## Dataset credit

Almeida, T. & Hidalgo, J. (2012). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84. Dataset license: CC BY 4.0. See https://archive.ics.uci.edu/dataset/228/sms+spam+collection.
