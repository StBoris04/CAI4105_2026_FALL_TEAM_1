"""Training-only SVD++ experiment using the team's five validation folds.

The implicit feedback is the set of items each user rated in the current
training fold, never the validation or test interactions. Each SGD update
uses the SVD++ prediction mu + bu + bi + qi @ (pu + sum(yj)/sqrt(|Iu|)).
The shared implicit-factor updates are accumulated exactly within each user
block to avoid repeatedly updating every item in the block.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from sklearn.model_selection import KFold


@njit
def train_epoch(u, i, r, order, bounds, items, offsets, mu, bu, bi, P, Q, Y,
                lr, reg, bias_reg, implicit_reg):
    k = P.shape[1]
    decay = 1.0 - lr * implicit_reg
    for a in order:
        start, end = offsets[a], offsets[a + 1]
        n = end - start
        if n == 0:
            continue
        root = np.sqrt(n)
        implicit = np.zeros(k)
        shift = np.zeros(k)
        multiplier = 1.0
        for j in range(start, end):
            implicit += Y[items[j]] / root
        # Rating order is reshuffled each epoch; rows remain grouped by user.
        for t in range(bounds[a], bounds[a + 1]):
            z = i[t]
            v = P[a] + implicit
            error = r[t] - mu - bu[a] - bi[z] - np.dot(v, Q[z])
            bu[a] += lr * (error - bias_reg * bu[a])
            bi[z] += lr * (error - bias_reg * bi[z])
            for f in range(k):
                q = Q[z, f]
                P[a, f] += lr * (error * q - reg * P[a, f])
                Q[z, f] += lr * (error * v[f] - reg * q)
                shift[f] = decay * shift[f] + lr * error * q / root
                implicit[f] = decay * implicit[f] + lr * error * q
            multiplier *= decay
        for j in range(start, end):
            z = items[j]
            for f in range(k):
                Y[z, f] = multiplier * Y[z, f] + shift[f]


def prediction_curve(u, i, r, vu, vi, n_users, n_items, factors, reg,
                     implicit_reg, epochs, seed):
    rng = np.random.default_rng(seed)
    mu = r.mean()
    bu, bi = np.zeros(n_users), np.zeros(n_items)
    P = rng.normal(0, .1, (n_users, factors))
    Q = rng.normal(0, .1, (n_items, factors))
    Y = np.zeros((n_items, factors))
    counts = np.bincount(u, minlength=n_users)
    offsets = np.r_[0, counts.cumsum()].astype(np.int64)
    grouped = np.argsort(u, kind='stable')
    items = i[grouped].copy()
    history = []
    for _ in range(epochs):
        perm = rng.permutation(len(r))
        shuffled = perm[np.argsort(u[perm], kind='stable')]
        train_epoch(u[shuffled], i[shuffled], r[shuffled], rng.permutation(n_users),
                    offsets, items, offsets, mu, bu, bi, P, Q, Y,
                    .01, reg, .2, implicit_reg)
        combined = P.copy()
        for a in range(n_users):
            if counts[a]:
                combined[a] += Y[items[offsets[a]:offsets[a+1]]].sum(axis=0) / np.sqrt(counts[a])
        history.append(mu + bu[vu] + bi[vi] + np.sum(combined[vu] * Q[vi], axis=1))
    return np.asarray(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=Path(__file__).resolve().parent.parent / 'data' / 'challenge3_train.csv')
    parser.add_argument('--output', type=Path, default=Path('svdpp_results.csv'))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--quick', action='store_true', help='Smoke test one configuration.')
    args = parser.parse_args()
    if args.epochs < 1 or args.seeds < 1:
        parser.error('epochs and seeds must be positive')
    df = pd.read_csv(args.train)
    assert not df.duplicated(['user_id','item_id']).any()
    users = pd.Index(sorted(df.user_id.unique()))
    items = pd.Index(sorted(df.item_id.unique()))
    u, i = users.get_indexer(df.user_id), items.get_indexer(df.item_id)
    r = df.rating.to_numpy(float)
    folds = list(KFold(5, shuffle=True, random_state=42).split(df))
    configs = [(20,.1,.2), (50,.1,.2), (100,.1,.2), (50,.2,.2),
               (100,.2,.2), (100,.2,.5), (100,.2,1.), (100,.3,.5)]
    if args.quick:
        configs = configs[:1]
    results = []
    for k, reg, implicit_reg in configs:
        scores = []
        for tr, va in folds:
            pred = np.mean([prediction_curve(u[tr], i[tr], r[tr], u[va], i[va],
                len(users), len(items), k, reg, implicit_reg, args.epochs, seed)
                for seed in range(42, 42 + args.seeds)], axis=0)
            scores.append(np.sqrt(np.mean((np.clip(pred, 1, 5) - r[va])**2, axis=1)))
        scores = np.asarray(scores)
        means = scores.mean(axis=0)
        j = int(means.argmin())
        row = dict(factors=k, factor_reg=reg, bias_reg=.2, implicit_reg=implicit_reg,
                   learning_rate=.01, seeds=args.seeds, best_epoch=j+1,
                   mean_rmse=means[j], std_rmse=scores[:,j].std(),
                   **{f'fold_{f+1}': s for f,s in enumerate(scores[:,j])})
        results.append(row)
        print(row, flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results).sort_values('mean_rmse').to_csv(args.output, index=False)
    print('\nBest configurations:')
    print(pd.DataFrame(results).sort_values('mean_rmse').to_string(index=False))
    print('\nTeam benchmark: 0.889665 (five-fold mean RMSE).')


if __name__ == '__main__':
    main()
