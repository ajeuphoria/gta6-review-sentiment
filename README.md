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

## AI use

AI use disclosure

I used Claude (Anthropic) as a learning and debugging assistant. The problem, dataset, model choice and conclusions are my own decisions.

**How I used it?**

- Explaining metrics (confusion matrix, precision, recall, macro-F1, ROC-AUC) in simple terms.
- Suggesting ideas to improve the weak "mixed" class, and help with the ROC curve code.
- Debugging setup errors (missing packages, file paths in VS Code and Colab).
- Showing example wording for my interpretation sections, which I then rewrote in my own words from my own outputs.
- For helping me build the WebApp.

**Where I questioned or corrected the AI?**

- It described the open world as what fans were "happiest" about with an average of 6.3/10. I pointed out that this is only a moderate score, and it's better described as the best-received topic relative to the others.
- It suggested class weights and bigrams, which my code already used. It also suggested boosting mixed predictions, which I rejected because my model already over-predicts mixed (873 predictions for 579 real reviews).
- I traced its numbers back to my notebook outputs, for example the 67% negative share for bug reviews.

**What I verified myself**

- Re-ran the full notebook and compared every number in my write-up with the output.
- Read misclassified reviews and checked the error patterns.
- Cross-checked metric definitions against scikit-learn documentation.

**Limits:** AI explanations can be wrong or overconfident, so I treated them as suggestions, not facts.

## Data source

KAGGLE: https://www.kaggle.com/datasets/ektarr/gta-vi-user-reviews/data

## Webapp

The file app.py is the streamlit webapp application which can be run via VScode in a new terminal. 

NOTE: Only run the app.py file after the gta6_sentiment_analysis.ipynb file has been run