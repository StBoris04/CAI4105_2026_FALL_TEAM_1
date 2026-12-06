# Challenge 3: Rating prediction

Predict ratings for the user-item pairs in the test data. The workspace contains:

- `data/challenge3_train.csv`: labeled ratings used for model development.
- `data/challenge3_test.csv`: user-item pairs for final predictions.
- `models/challenge3_recommender.py`: exploration, cross-validation, model selection, and prediction workflow.
- `submissions/`: final prediction files.

Install the dependencies and run the model from the repository root:

```bash
python -m pip install numpy pandas scikit-learn matplotlib
python challenge3/models/challenge3_recommender.py
```

The workflow performs extensive model tuning and may take considerable time.
It writes `submissions/predictions.csv` with `ID` and `rating` columns.
