"""Refit the selected SVD++ model on all training ratings and export predictions.

Run after the training-only model comparisons; imports the exact implementation
used in challenge3_svdpp_experiment.py. Test interactions are only prediction
queries, never implicit feedback or fitting data.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from challenge3_svdpp_experiment import prediction_curve


def predict_svdpp(train, queries):
    """Return clipped predictions in query row order for the fixed configuration."""
    users = pd.Index(sorted(train.user_id.unique()))
    items = pd.Index(sorted(train.item_id.unique()))
    u, i = users.get_indexer(train.user_id), items.get_indexer(train.item_id)
    r = train.rating.to_numpy(float)
    vu, vi = users.get_indexer(queries.user_id), items.get_indexer(queries.item_id)
    if (vu < 0).any() or (vi < 0).any():
        raise ValueError('Prediction query contains an unknown user or item.')
    # Same factors, penalties, epochs, learning rate and seeds as validation.
    predictions = np.mean([
        prediction_curve(u, i, r, vu, vi, len(users), len(items),
                         100, .2, .2, 73, seed)[-1]
        for seed in range(42, 47)
    ], axis=0)
    return np.clip(predictions, 1, 5)


def main():
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=base / 'data' / 'challenge3_train.csv')
    parser.add_argument('--test', type=Path, default=base / 'data' / 'challenge3_test.csv')
    parser.add_argument('--output', type=Path, default=base / 'experiments' / 'svdpp_candidate_predictions.csv')
    args = parser.parse_args()
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    if len(train) != 7500 or train.duplicated(['user_id', 'item_id']).any() or not train.rating.between(1, 5).all():
        raise ValueError('Training data failed validation.')
    if len(test) != 2500 or not test.ID.is_unique or test.ID.isna().any():
        raise ValueError('Test IDs or row count failed validation.')
    predicted = predict_svdpp(train, test)
    output = pd.DataFrame({'ID': test.ID, 'rating': predicted})
    if output.shape != (2500, 2) or not np.isfinite(predicted).all() or not output.rating.between(1, 5).all():
        raise ValueError('Predictions failed validation.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    saved = pd.read_csv(args.output)
    assert saved.shape == (2500, 2)
    assert list(saved.columns) == ['ID', 'rating']
    assert saved.ID.equals(test.ID)
    assert saved.rating.between(1, 5).all()
    print(f'Wrote {len(saved)} predictions to {args.output}')
    print(saved.rating.describe().to_string())
    print('All submission checks passed.')


if __name__ == '__main__':
    main()
