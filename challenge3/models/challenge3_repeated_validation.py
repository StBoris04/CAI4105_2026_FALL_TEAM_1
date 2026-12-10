"""Compare fixed MF and SVD++ configurations on new training-only splits.

Run beside challenge3_mf_regularization.py and challenge3_svdpp_experiment.py.
The model hyperparameters and 50/50 blend are fixed before these runs.
No test file is loaded. Split 42 is the original tuning split, not fresh evidence.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from challenge3_mf_regularization import curve
from challenge3_svdpp_experiment import prediction_curve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path, default=Path(__file__).resolve().parent.parent / 'data' / 'challenge3_train.csv')
    p.add_argument('--output', type=Path, default=Path('repeated_validation_results.csv'))
    p.add_argument('--split-seeds', type=int, nargs='+', default=[17, 123])
    args = p.parse_args()
    df = pd.read_csv(args.train)
    users = pd.Index(sorted(df.user_id.unique()))
    items = pd.Index(sorted(df.item_id.unique()))
    assert (len(users), len(items)) == (200, 200), 'MF implementation expects 200 users and items'
    assert not df.duplicated(['user_id', 'item_id']).any()
    u, i = users.get_indexer(df.user_id), items.get_indexer(df.item_id)
    r = df.rating.to_numpy(float)
    results = []
    for split_seed in args.split_seeds:
        for fold, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=split_seed).split(df), 1):
            mf = np.clip(np.mean([curve(u[tr], i[tr], r[tr], u[va], i[va], .2, s, k=100, bias_reg=.2)[82] for s in range(42, 47)], axis=0), 1, 5)
            svdpp = np.clip(np.mean([prediction_curve(u[tr], i[tr], r[tr], u[va], i[va], len(users), len(items), 100, .2, .2, 73, s)[72] for s in range(42, 47)], axis=0), 1, 5)
            blend = .5 * mf + .5 * svdpp
            scores = {name: float(np.sqrt(np.mean((pred - r[va])**2))) for name, pred in [('mf_rmse', mf), ('svdpp_rmse', svdpp), ('blend_rmse', blend)]}
            row = dict(split_seed=split_seed, fold=fold, **scores, svdpp_minus_mf=scores['svdpp_rmse']-scores['mf_rmse'], blend_minus_mf=scores['blend_rmse']-scores['mf_rmse'])
            results.append(row)
            print(row, flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(results).to_csv(args.output, index=False)
    table = pd.DataFrame(results)
    cols = ['mf_rmse', 'svdpp_rmse', 'blend_rmse']
    print('\nMean RMSE by split seed:')
    print(table.groupby('split_seed')[cols].mean().to_string())
    print('\nOverall mean fold RMSE:')
    print(table[cols].mean().sort_values().to_string())
    print('SVD++ folds better than MF:', int((table.svdpp_minus_mf < 0).sum()), '/', len(table))
    print('Blend folds better than MF:', int((table.blend_minus_mf < 0).sum()), '/', len(table))
    print('Repeated CV reuses ratings across splits; these are not independent test results.')


if __name__ == '__main__':
    main()
