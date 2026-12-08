# GTA VI Review Sentiment Analysis

ReDI School Machine Learning final project - Ajay Kuruvilla Johnson (Autumn 2026).

## Project overview
Classifies GTA VI user reviews (Metacritic, PS5 + Xbox Series X, 19-24 Nov 2026) as negative / mixed / positive
from the review text, using TF-IDF features and Logistic Regression, compared with Naive Bayes and a Linear SVM.
It also analyses which topics (performance, bugs, story, price, ...) are linked to positive or negative reviews,
and checks the model for bias and limitations.

Labels come from the user's own 0-10 score: 0-4 negative, 5-7 mixed, 8-10 positive.

## Files
- `gta6_sentiment_analysis.ipynb` - all code, analysis and documentation
- `text_utils.py` - text cleaning + label function
- `data/reviews_original.csv` - original dataset
- `data/reviews_cleaned.csv` - cleaned dataset (deduplicated, English only, labelled)
- `models/sentiment_pipeline.joblib` - trained TF-IDF + Logistic Regression pipeline
- `figures/` - saved plots
- `requirements.txt` - Python libraries
- `app.py` - Webapp file
- Presentation Folder

## How to run
1. `pip install -r requirements.txt`
2. `jupyter notebook gta6_sentiment_analysis.ipynb` and run all cells (about 3-4 minutes).
   Run it from this folder so `data/` and `text_utils.py` are found.

## Data source

KAGGLE: https://www.kaggle.com/datasets/ektarr/gta-vi-user-reviews/data

## Webapp

The file app.py is the streamlit webapp application which can be run via VScode in a new terminal. 

NOTE: Only run the app.py file after the gta6_sentiment_analysis.ipynb file has been run
