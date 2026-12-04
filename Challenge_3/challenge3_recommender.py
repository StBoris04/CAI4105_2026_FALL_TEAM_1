# %% [markdown]
# # Challenge 3 - Recommender System: Item Rating Prediction
#
# **Goal:** Predict the rating (1 to 5) a user would give an item, using only historical user-item ratings.
# We compare collaborative filtering and matrix factorization models with cross-validated RMSE,
# tune them, select a final model, and generate `predictions.csv` for `challenge3_test.csv`.
#
# **Workflow**
#
# | Section | What happens |
# |---|---|
# | 1 | Load and explore the data (rating distribution, user and item activity, sparsity) |
# | 2 | Prepare the data and define the validation strategy (5-fold CV on observed ratings) |
# | 3 | Mean-based baselines (global mean, user mean, item mean, regularized bias baseline) |
# | 4 | User-based KNN (lab version with `KNNImputer` + improved version with similarity measures) |
# | 5 | Item-based KNN (same two versions) |
# | 6 | Matrix factorization (`TruncatedSVD` lab version + biased MF trained with SGD) |
# | 7 | Compare all models with default settings |
# | 8 | Improve the models with hyperparameter tuning |
# | 9 | Blend the best models |
# | 10 | Select the final model |
# | 11 | Train on the full training set and generate predictions |

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
pd.set_option("display.precision", 4)

# %% [markdown]
# ## 1. Load and explore the data
#
# * `challenge3_train.csv`: 7,500 ratings with the target `rating`. Used for everything: exploration, validation, tuning and final training.
# * `challenge3_test.csv`: 2,500 user-item pairs without ratings. Used **only** at the very end to generate predictions.
# * `ID` identifies each observation. It is not a predictor.

# %%
ratings = pd.read_csv("challenge3_train.csv")
test_data = pd.read_csv("challenge3_test.csv")

print("Training data:", ratings.shape)
print("Test data:    ", test_data.shape)
ratings.head()

# %% [markdown]
# ### Data quality checks
#
# The data were already cleaned, but we confirm there are no missing values, no duplicated
# user-item pairs, and that ratings are integers from 1 to 5.

# %%
print("Missing values in training data:\n", ratings.isna().sum(), "\n")
print("Missing values in test data:\n", test_data.isna().sum(), "\n")
print("Duplicated user-item pairs (train):", ratings.duplicated(["user_id", "item_id"]).sum())
print("Rating values:", sorted(ratings.rating.unique()))
print("Users:", ratings.user_id.nunique(), "| Items:", ratings.item_id.nunique())

# %% [markdown]
# ### Rating distribution
#
# Ratings are skewed toward the high end (4 and 5 are most common). The global mean is close to 3.9.
# Any useful model must beat simply predicting this mean.

# %%
rating_counts = ratings.rating.value_counts().sort_index()
print(pd.DataFrame({"count": rating_counts, "share": (rating_counts / len(ratings)).round(3)}))
print(f"\nMean rating: {ratings.rating.mean():.3f} | Std: {ratings.rating.std():.3f}")

# %% [markdown]
# ### User and item activity
#
# * **User activity:** how many ratings each user gave.
# * **Item activity:** how many ratings each item received.
# * The spread of **average rating per user** and **per item** tells us how much of the rating is explained by
#   "this user is generous / harsh" and "this item is good / bad". These are the user and item **biases**
#   used later by the bias baseline and matrix factorization.

# %%
user_activity = ratings.groupby("user_id").size()
item_activity = ratings.groupby("item_id").size()
user_mean = ratings.groupby("user_id").rating.mean()
item_mean = ratings.groupby("item_id").rating.mean()

print(pd.DataFrame({
    "ratings per user": user_activity.describe(),
    "ratings per item": item_activity.describe(),
    "mean rating per user": user_mean.describe(),
    "mean rating per item": item_mean.describe(),
}).round(2))

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
rating_counts.plot.bar(ax=axes[0], color="steelblue")
axes[0].set(title="Rating distribution", xlabel="Rating", ylabel="Count")
axes[1].hist(user_activity, bins=20, color="steelblue")
axes[1].set(title="Ratings per user", xlabel="Number of ratings", ylabel="Users")
axes[2].hist(item_activity, bins=20, color="steelblue")
axes[2].set(title="Ratings per item", xlabel="Number of ratings", ylabel="Items")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(user_mean, bins=20, color="darkorange")
axes[0].set(title="Average rating per user", xlabel="Average rating", ylabel="Users")
axes[1].hist(item_mean, bins=20, color="darkorange")
axes[1].set(title="Average rating per item", xlabel="Average rating", ylabel="Items")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Sparsity of the user-item matrix
#
# * **Sparsity** is the percentage of missing cells in the user-item matrix.
# * 200 users x 200 items = 40,000 cells, but only 7,500 are observed, so about 81% are missing.
# * Each user rated only about 37 of 200 items on average, so neighbors share few co-rated items.
#   That makes similarity estimates noisy and is a key reason to use regularization and shrinkage later.

# %%
ratings_as_matrix = ratings.pivot(index="user_id", columns="item_id", values="rating")
print("Matrix shape:", ratings_as_matrix.shape)
print(f"Sparsity: {ratings_as_matrix.isna().mean().mean():.1%}")

# Users and items in the test set must exist in training (no cold start problem)
print("All test users seen in training:", test_data.user_id.isin(ratings.user_id).all())
print("All test items seen in training:", test_data.item_id.isin(ratings.item_id).all())
print("Test pairs already rated in training:",
      len(test_data.merge(ratings, on=["user_id", "item_id"])))
ratings_as_matrix

# %% [markdown]
# **Exploration takeaways**
#
# * Ratings are concentrated at 3 to 5, so predicting the mean already gives an RMSE close to 1.
# * Users differ in how generous they are and items differ in quality: biases should help.
# * The matrix is very sparse: models must estimate the 81% of missing cells using limited overlap.
# * Every test user and item appears in training, so every test rating can be personalized.

# %% [markdown]
# ## 2. Prepare the data and define the validation strategy
#
# ### Preprocessing
#
# * Ratings are already numeric on a 1 to 5 scale, so no encoding or scaling of the target is needed.
# * **Missing ratings are not zero ratings.** Each model handles them explicitly:
#   KNN ignores them when computing similarities, TruncatedSVD needs them filled first,
#   and SGD matrix factorization learns only from observed ratings.
# * `ID` is dropped as a predictor.
# * The user-item matrix always has the same shape (all 200 users x all 200 items, using the IDs in the training data),
#   so a cell position always refers to the same user and item, whatever fold we are in.
#
# ### Validation strategy: 5-fold cross-validation over observed ratings
#
# * We split **observed ratings**, not users or items, because the task is to fill in missing cells for known users and items.
# * With only 7,500 ratings, a single 80/20 split gives an RMSE estimate that moves by about 0.01 to 0.02 depending on the split.
#   Many models here differ by less than that, so we use **5-fold CV** and report the mean and standard deviation.
# * For each fold, the user-item matrix and every model are built **only from the 4 training folds**.
#   Validation ratings are never placed in the training matrix (no leakage).
# * The same 5 folds (fixed `random_state`) are used for every model and every hyperparameter setting,
#   so comparisons are fair.
# * We record **training RMSE** too. A large gap between training and validation RMSE indicates overfitting;
#   both being high indicates underfitting.
# * The test file is not touched until Section 11.

# %%
ALL_USERS = pd.Index(np.sort(ratings.user_id.unique()), name="user_id")
ALL_ITEMS = pd.Index(np.sort(ratings.item_id.unique()), name="item_id")
N_USERS, N_ITEMS = len(ALL_USERS), len(ALL_ITEMS)


def build_matrix(df):
    """User-item matrix (users x items) from the given ratings only. Unrated cells are NaN."""
    return df.pivot(index="user_id", columns="item_id", values="rating").reindex(index=ALL_USERS, columns=ALL_ITEMS)


def positions(df):
    """Row and column positions of each (user, item) pair in the user-item matrix (same idea as get_indexer in the lab)."""
    return ALL_USERS.get_indexer(df.user_id), ALL_ITEMS.get_indexer(df.item_id)


def rmse(actual, predicted):
    return np.sqrt(mean_squared_error(actual, predicted))


kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
FOLDS = list(kfold.split(ratings))

for k, (train_idx, val_idx) in enumerate(FOLDS, start=1):
    fold_train = ratings.iloc[train_idx]
    print(f"Fold {k}: train={len(train_idx)}, validation={len(val_idx)}, "
          f"users in train={fold_train.user_id.nunique()}, items in train={fold_train.item_id.nunique()}")

# %% [markdown]
# Every training fold contains all 200 users and all 200 items, so every validation pair can be located in the
# training matrix.
#
# ### The cross-validation helper
#
# Like in the lab, every model returns a **full matrix of estimated ratings** (users x items).
# The helper then pulls out the cells for the validation ratings using their row and column positions:
#
# 1. Build the model from the training folds only.
# 2. Clip predictions to the valid 1 to 5 range.
# 3. Extract the predicted cells for validation ratings (validation RMSE) and for training ratings (training RMSE).
# 4. Store the out-of-fold predictions so we can blend models later.

# %%
def cross_validate(model_fn, **params):
    """5-fold CV of a model function that maps a training DataFrame to a full prediction matrix."""
    val_scores, train_scores = [], []
    oof_predictions = np.zeros(len(ratings))
    start = time.time()
    for train_idx, val_idx in FOLDS:
        fold_train, fold_val = ratings.iloc[train_idx], ratings.iloc[val_idx]
        prediction_matrix = np.clip(model_fn(fold_train, **params), 1, 5)

        val_rows, val_cols = positions(fold_val)
        train_rows, train_cols = positions(fold_train)
        oof_predictions[val_idx] = prediction_matrix[val_rows, val_cols]

        val_scores.append(rmse(fold_val.rating, prediction_matrix[val_rows, val_cols]))
        train_scores.append(rmse(fold_train.rating, prediction_matrix[train_rows, train_cols]))
    return {
        "Val RMSE": np.mean(val_scores),
        "Val Std": np.std(val_scores),
        "Train RMSE": np.mean(train_scores),
        "Seconds": (time.time() - start) / len(FOLDS),
        "oof": oof_predictions,
        "Fold RMSEs": np.array(val_scores),
    }


def summarize(results):
    """Turn a dict of CV results into a readable table sorted by validation RMSE."""
    hidden = ("oof", "Fold RMSEs")
    table = pd.DataFrame({name: {k: v for k, v in res.items() if k not in hidden}
                          for name, res in results.items()}).T.astype(float)
    table["Gap (Val - Train)"] = table["Val RMSE"] - table["Train RMSE"]
    return table.sort_values("Val RMSE")


results = {}  # every evaluated model goes here

# %% [markdown]
# ## 3. Mean-based baselines
#
# Baselines tell us how much the collaborative models actually add.
#
# | Model | Prediction for user u, item i |
# |---|---|
# | Global mean | $\mu$ (same number for everyone) |
# | User mean | average rating of user u |
# | Item mean | average rating of item i |
# | Bias baseline | $\mu + b_u + b_i$ |
#
# The **bias baseline** estimates a user offset $b_u$ (generous or harsh rater) and an item offset $b_i$
# (better or worse than average) together. They are fitted by alternating regularized averages:
#
# $$ b_i = \frac{\sum_{u}(r_{ui} - \mu - b_u)}{n_i + \lambda_i}, \qquad b_u = \frac{\sum_{i}(r_{ui} - \mu - b_i)}{n_u + \lambda_u} $$
#
# The regularization $\lambda$ shrinks the offset of users or items with few ratings toward 0,
# because an average based on few ratings is unreliable. This baseline is also reused inside the improved KNN
# and matrix factorization models.

# %%
def global_mean_model(train_df):
    return np.full((N_USERS, N_ITEMS), train_df.rating.mean())


def user_mean_model(train_df):
    means = train_df.groupby("user_id").rating.mean().reindex(ALL_USERS).fillna(train_df.rating.mean())
    return np.repeat(means.to_numpy()[:, None], N_ITEMS, axis=1)


def item_mean_model(train_df):
    means = train_df.groupby("item_id").rating.mean().reindex(ALL_ITEMS).fillna(train_df.rating.mean())
    return np.repeat(means.to_numpy()[None, :], N_USERS, axis=0)


def fit_biases(train_df, reg_user=10, reg_item=10, n_iter=15):
    """Regularized user and item biases (alternating least squares on the biases only)."""
    rows, cols = positions(train_df)
    r = train_df.rating.to_numpy(float)
    mu = r.mean()
    b_user, b_item = np.zeros(N_USERS), np.zeros(N_ITEMS)
    n_user = np.bincount(rows, minlength=N_USERS)
    n_item = np.bincount(cols, minlength=N_ITEMS)
    for _ in range(n_iter):
        b_item = np.bincount(cols, r - mu - b_user[rows], minlength=N_ITEMS) / (n_item + reg_item)
        b_user = np.bincount(rows, r - mu - b_item[cols], minlength=N_USERS) / (n_user + reg_user)
    return mu, b_user, b_item


def bias_baseline_model(train_df, reg_user=10, reg_item=10):
    mu, b_user, b_item = fit_biases(train_df, reg_user, reg_item)
    return mu + b_user[:, None] + b_item[None, :]


results["Global mean"] = cross_validate(global_mean_model)
results["User mean"] = cross_validate(user_mean_model)
results["Item mean"] = cross_validate(item_mean_model)
results["Bias baseline (reg=10)"] = cross_validate(bias_baseline_model)
summarize(results)

# %% [markdown]
# **Interpretation:** the global mean is the floor every model must beat. Combining user and item biases gives
# a large improvement over any single mean, which confirms what the exploration showed: a big part of each rating
# is explained by who is rating and what is being rated.

# %% [markdown]
# ## 4. User-based KNN
#
# ### 4a. Lab version: `KNNImputer`
#
# Rows are users and columns are items. To estimate a missing rating, `KNNImputer`:
#
# 1. Calculates `nan_euclidean` distances between users over the items both users rated.
# 2. Finds the `n_neighbors` nearest users who rated the target item.
# 3. Averages their ratings (uniform weights by default).
#
# `KNNImputer` keeps observed training ratings unchanged, so its **training RMSE is 0 by construction**
# and cannot be used to judge overfitting. Only validation RMSE is meaningful for it.

# %%
def knn_imputer_model(train_df, n_neighbors=5, weights="uniform", kind="user"):
    """User-based (kind='user') or item-based (kind='item') KNN using scikit-learn's KNNImputer."""
    matrix = build_matrix(train_df)
    if kind == "item":
        matrix = matrix.T  # rows become items so neighbors are similar items
    imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights, keep_empty_features=True)
    filled = imputer.fit_transform(matrix)
    return filled.T if kind == "item" else filled


results["User KNN - KNNImputer (k=5)"] = cross_validate(knn_imputer_model, n_neighbors=5, kind="user")
summarize(results)

# %% [markdown]
# ### 4b. Improved version: similarity measures + mean-centering
#
# `KNNImputer` has two weaknesses for ratings:
#
# * It only supports Euclidean distance, which treats "user A rates everything 1 point higher than user B" as dissimilar.
# * It averages raw ratings, so a harsh neighbor pulls the prediction down even if they agree with the target user's taste.
#
# Our own KNN collaborative filtering fixes both, following the standard "KNN with baseline" approach:
#
# **Similarity measures** (computed only on co-rated items):
#
# | Measure | Idea |
# |---|---|
# | `cosine` | cosine of the angle between the raw rating vectors |
# | `msd` | $1 / (1 + \text{mean squared difference})$ |
# | `pearson` | correlation after subtracting each user's own mean |
# | `pearson_baseline` | correlation of residuals after removing the bias baseline $\mu + b_u + b_i$ |
#
# **Shrinkage:** a similarity based on 3 co-rated items is unreliable, so it is multiplied by
# $\frac{n_{common}}{n_{common} + \text{shrinkage}}$.
#
# **Prediction (mean-centered):** start from the bias baseline and add the similarity-weighted residuals of the
# k most similar users who rated the item:
#
# $$ \hat r_{ui} = b_{ui} + \frac{\sum_{v \in N_k(u,i)} s_{uv}\,(r_{vi} - b_{vi})}{\sum_{v \in N_k(u,i)} s_{uv}}, \qquad b_{ui} = \mu + b_u + b_i $$
#
# Only neighbors with positive similarity are used. If no neighbor qualifies, the prediction falls back to the baseline,
# so every missing cell gets a sensible estimate. The target user is never their own neighbor, so the training RMSE
# for this model is a genuine (not trivially 0) error.
#
# The same function handles item-based KNN by transposing the matrix (Section 5).

# %%
def similarity_matrix(X, observed, measure, shrinkage=0):
    """Similarity between rows of X using only co-observed columns.
    X has 0 in unobserved cells, observed is a boolean mask of the same shape."""
    M = observed.astype(float)
    n_common = M @ M.T
    if measure in ("cosine", "pearson", "pearson_baseline"):
        numerator = X @ X.T
        squares = X ** 2
        denominator = np.sqrt((squares @ M.T) * (M @ squares.T))  # norms over co-rated columns only
        sim = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    elif measure == "msd":
        squares = X ** 2
        sum_sq_diff = squares @ M.T + M @ squares.T - 2 * X @ X.T
        msd = np.divide(sum_sq_diff, n_common, out=np.full_like(sum_sq_diff, np.inf), where=n_common > 0)
        sim = 1 / (1 + msd)
    else:
        raise ValueError(measure)
    if shrinkage:
        sim = sim * n_common / (n_common + shrinkage)
    return sim


def knn_cf_model(train_df, kind="user", k=40, measure="pearson_baseline", shrinkage=100, centered=True):
    """User- or item-based KNN collaborative filtering with a chosen similarity measure."""
    matrix = build_matrix(train_df).to_numpy()
    mu, b_user, b_item = fit_biases(train_df)
    baseline = mu + b_user[:, None] + b_item[None, :]
    if kind == "item":  # rows become items, columns become users
        matrix, baseline = matrix.T, baseline.T

    observed = ~np.isnan(matrix)
    if measure == "pearson":
        row_means = np.nanmean(matrix, axis=1, keepdims=True)
        X = np.where(observed, matrix - row_means, 0)
    elif measure == "pearson_baseline":
        X = np.where(observed, matrix - baseline, 0)
    else:
        X = np.nan_to_num(matrix)

    sim = similarity_matrix(X, observed, measure, shrinkage)
    np.fill_diagonal(sim, -np.inf)  # a row is never its own neighbor

    # values contributed by neighbors: residuals (centered) or raw ratings
    values = np.where(observed, matrix - baseline, 0) if centered else np.nan_to_num(matrix)

    predictions = baseline.copy()
    for col in range(matrix.shape[1]):
        donors = np.flatnonzero(observed[:, col])  # rows that rated this column
        if len(donors) == 0:
            continue
        n_neighbors = min(k, len(donors))
        donor_sims = sim[:, donors]
        top = np.argpartition(-donor_sims, n_neighbors - 1, axis=1)[:, :n_neighbors]
        weights = np.take_along_axis(donor_sims, top, axis=1)
        weights = np.where(weights > 0, weights, 0)  # keep only positively similar neighbors
        neighbor_values = values[donors, col][top]
        numerator = (weights * neighbor_values).sum(axis=1)
        denominator = weights.sum(axis=1)
        has_neighbors = denominator > 0
        if centered:
            predictions[has_neighbors, col] += numerator[has_neighbors] / denominator[has_neighbors]
        else:
            predictions[has_neighbors, col] = numerator[has_neighbors] / denominator[has_neighbors]
    return predictions.T if kind == "item" else predictions


results["User KNN - raw avg, cosine (k=40)"] = cross_validate(knn_cf_model, kind="user", measure="cosine", centered=False)
results["User KNN - centered, pearson_baseline (k=40)"] = cross_validate(knn_cf_model, kind="user")
summarize(results)

# %% [markdown]
# **Interpretation:** averaging raw neighbor ratings (with more neighbors and a better similarity) helps compared with
# `KNNImputer`, but it is still worse than the bias baseline. Mean-centering on the bias baseline lets the neighbors only
# correct what the baseline misses, which is why the centered version scores much better.
# Its training RMSE is far below its validation RMSE, a sign that neighbor corrections partly fit noise;
# the number of neighbors and the shrinkage are tuned in Section 8 to control that.

# %% [markdown]
# ## 5. Item-based KNN
#
# Same models, but neighbors are **items** instead of users. We transpose the matrix:
#
# | | User-based KNN | Item-based KNN |
# |---|---|---|
# | Rows | Users | Items |
# | Columns | Items | Users |
# | Neighbors | Similar users | Similar items |
#
# To estimate user u's rating of item i, item-based KNN looks at the items most similar to i **that user u already rated**
# and uses u's own ratings of them. The second transpose restores the users x items orientation so the same
# row and column positions can be used for evaluation.
#
# Item-based models are often more stable than user-based ones because each item here has at least 23 ratings
# (users have as few as 13), so item similarities rest on more data.

# %%
results["Item KNN - KNNImputer (k=5)"] = cross_validate(knn_imputer_model, n_neighbors=5, kind="item")
results["Item KNN - raw avg, cosine (k=40)"] = cross_validate(knn_cf_model, kind="item", measure="cosine", centered=False)
results["Item KNN - centered, pearson_baseline (k=40)"] = cross_validate(knn_cf_model, kind="item")
summarize(results)

# %% [markdown]
# ## 6. Matrix factorization
#
# Matrix factorization represents each user and each item with a small number of **latent factors**:
#
# $$ \underbrace{R}_{200 \times 200} \approx \underbrace{P}_{200 \times k} \times \underbrace{Q^T}_{k \times 200} $$
#
# The predicted rating is the dot product of the user's factor vector and the item's factor vector.
# The number of factors $k$ controls complexity: too few underfit, too many can memorize noise.
#
# ### 6a. Lab version: `TruncatedSVD`
#
# `TruncatedSVD` cannot handle `NaN`, so missing cells must be filled first.
#
# * **Mean fill (lab):** fill with the global mean. The model then learns from 81% artificial values.
# * **Baseline fill (improvement):** subtract the bias baseline, fill missing **residuals** with 0
#   (that is, "no information beyond the baseline"), factorize the residual matrix, then add the baseline back.
#   This keeps the strong user and item effects and lets SVD model only the interactions.
#
# Like in the lab, `TruncatedSVD` reconstructs the whole matrix, so observed training ratings also change and the
# training RMSE is a real reconstruction error.

# %%
def truncated_svd_model(train_df, n_components=5, fill="mean"):
    matrix = build_matrix(train_df).to_numpy()
    if fill == "mean":
        offset = 0
        filled = np.where(np.isnan(matrix), train_df.rating.mean(), matrix)
    else:  # "baseline": factorize residuals from the bias baseline
        mu, b_user, b_item = fit_biases(train_df)
        offset = mu + b_user[:, None] + b_item[None, :]
        filled = np.nan_to_num(matrix - offset)
    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
    user_factors = svd.fit_transform(filled)
    return svd.inverse_transform(user_factors) + offset


results["TruncatedSVD - mean fill (k=5)"] = cross_validate(truncated_svd_model, n_components=5, fill="mean")
results["TruncatedSVD - baseline fill (k=5)"] = cross_validate(truncated_svd_model, n_components=5, fill="baseline")
summarize(results)

# %% [markdown]
# ### 6b. Biased matrix factorization with SGD (lecture approach, same model as Surprise's `SVD`)
#
# This is the matrix factorization from the lecture. It learns **only from observed ratings**, so no filling is needed:
#
# $$ \hat r_{ui} = \mu + b_u + b_i + p_u \cdot q_i $$
#
# It minimizes the regularized squared error over observed ratings:
#
# $$ \sum_{(u,i)\,\text{observed}} (r_{ui} - \hat r_{ui})^2 + \lambda\,(b_u^2 + b_i^2 + \lVert p_u \rVert^2 + \lVert q_i \rVert^2) $$
#
# using stochastic gradient descent: for each observed rating (in random order), compute the error $e_{ui}$ and nudge
# the parameters in the direction that reduces it:
#
# * $b_u \leftarrow b_u + \eta\,(e_{ui} - \lambda b_u)$, and the same for $b_i$
# * $p_u \leftarrow p_u + \eta\,(e_{ui}\,q_i - \lambda p_u)$, and the same for $q_i$
#
# | Hyperparameter | Meaning |
# |---|---|
# | `n_factors` | number of latent factors $k$ (complexity) |
# | `reg` | regularization $\lambda$ (higher = simpler, smoother model) |
# | `lr` | learning rate $\eta$ |
# | `n_epochs` | passes over the training ratings (more epochs = closer fit to training data) |
#
# We implement it in NumPy instead of installing Surprise, because Surprise needs a C compiler on recent Python versions.
# Our implementation follows the same update rules, so the notebook runs with only the packages in `requirements.txt`.

# %%
def train_sgd_mf(train_df, n_factors=20, n_epochs=30, lr=0.01, reg=0.05, init_std=0.1,
                 random_state=RANDOM_STATE, eval_df=None):
    """Biased MF trained with SGD on observed ratings. Optionally tracks RMSE on eval_df after each epoch."""
    rng = np.random.default_rng(random_state)
    rows, cols = positions(train_df)
    r = train_df.rating.to_numpy(float)
    mu = r.mean()
    b_user, b_item = np.zeros(N_USERS), np.zeros(N_ITEMS)
    P = rng.normal(0, init_std, (N_USERS, n_factors))
    Q = rng.normal(0, init_std, (N_ITEMS, n_factors))

    history = {"train": [], "eval": []}
    for _ in range(n_epochs):
        for idx in rng.permutation(len(r)):
            u, i = rows[idx], cols[idx]
            p_u, q_i = P[u], Q[i]
            error = r[idx] - (mu + b_user[u] + b_item[i] + p_u @ q_i)
            b_user[u] += lr * (error - reg * b_user[u])
            b_item[i] += lr * (error - reg * b_item[i])
            P[u] = p_u + lr * (error * q_i - reg * p_u)
            Q[i] = q_i + lr * (error * p_u - reg * q_i)
        if eval_df is not None:
            full = np.clip(mu + b_user[:, None] + b_item[None, :] + P @ Q.T, 1, 5)
            history["train"].append(rmse(r, full[rows, cols]))
            e_rows, e_cols = positions(eval_df)
            history["eval"].append(rmse(eval_df.rating, full[e_rows, e_cols]))
    prediction_matrix = mu + b_user[:, None] + b_item[None, :] + P @ Q.T
    return prediction_matrix, history


def sgd_mf_model(train_df, n_seeds=1, **params):
    """SGD MF prediction matrix. With n_seeds > 1, averages models trained from different random starts."""
    matrices = [train_sgd_mf(train_df, random_state=RANDOM_STATE + s, **params)[0] for s in range(n_seeds)]
    return np.mean(matrices, axis=0)


results["SGD MF (k=20, reg=0.05, 30 epochs)"] = cross_validate(sgd_mf_model, n_factors=20, reg=0.05, n_epochs=30)
summarize(results)

# %% [markdown]
# ## 7. Compare the models (default settings)
#
# All models below were evaluated with the **same 5 folds**. `Val RMSE` is the primary metric;
# `Val Std` shows how much it moves across folds; `Gap` is validation minus training RMSE
# (large gap = overfitting; `KNNImputer` models have Train RMSE 0 by design, so their gap is not informative).

# %%
default_table = summarize(results)
default_table

# %% [markdown]
# **Interpretation**
#
# * **Global mean:** the reference point. Every personalized model should beat it.
# * **Bias baseline:** a big jump, because user generosity and item quality explain most of the predictable variation.
# * **KNNImputer (user and item):** worse than the bias baseline. Averaging raw ratings of only 5 neighbors that share few
#   items is noisy, and Euclidean distance ignores rating scale differences between users.
# * **Centered KNN with pearson_baseline:** clearly better than the raw versions, because neighbors only correct the baseline.
# * **TruncatedSVD with mean fill:** learns mostly from artificial values; baseline fill helps substantially.
# * **SGD MF with defaults:** overfits (small training RMSE, higher validation RMSE). Regularization and epochs need tuning.
#
# Next we tune the most promising families.

# %% [markdown]
# ## 8. Improve the models: hyperparameter tuning
#
# Every configuration is evaluated with the same 5-fold CV. We tune:
#
# | Model | Hyperparameters explored |
# |---|---|
# | Bias baseline | regularization $\lambda$ |
# | KNNImputer (user / item) | number of neighbors, uniform vs distance weights |
# | KNN CF (user / item) | similarity measure, number of neighbors $k$, shrinkage |
# | TruncatedSVD | number of components, fill strategy |
# | SGD MF | number of factors, regularization, number of epochs |
#
# ### 8a. Bias baseline regularization

# %%
bias_search = {}
for reg in [0, 2, 5, 10, 15, 20, 30]:
    bias_search[reg] = cross_validate(bias_baseline_model, reg_user=reg, reg_item=reg)
bias_table = summarize(bias_search)
bias_table.index.name = "reg"
best_bias_reg = bias_table.index[0]
print("Best bias regularization:", best_bias_reg)
bias_table

# %% [markdown]
# With $\lambda = 0$ the biases of users and items with few ratings are over-trusted (overfitting); with large
# $\lambda$ the biases shrink too much toward 0 (underfitting). The best value sits in between.

# %% [markdown]
# ### 8b. KNNImputer: number of neighbors and weighting

# %%
imputer_search = {}
for kind in ["user", "item"]:
    for weights in ["uniform", "distance"]:
        for k in [5, 10, 20, 40, 80]:
            imputer_search[(kind, weights, k)] = cross_validate(
                knn_imputer_model, n_neighbors=k, weights=weights, kind=kind)
imputer_table = summarize(imputer_search)
imputer_table.index.names = ["kind", "weights", "k"]
imputer_table.head(10)

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for (kind, weights), group in imputer_table.reset_index().groupby(["kind", "weights"]):
    group = group.sort_values("k")
    ax.plot(group.k, group["Val RMSE"], marker="o", label=f"{kind}-based, {weights}")
ax.set(xscale="log", xlabel="Number of neighbors (k)", ylabel="Validation RMSE", title="KNNImputer tuning")
ax.legend()
plt.show()

# %% [markdown]
# Small k averages very few, noisy neighbors (high variance). Larger k averages more neighbors and the prediction
# moves toward the item (or user) mean, which reduces variance. This version stays limited by raw averaging.

# %% [markdown]
# ### 8c. KNN CF: similarity measure and number of neighbors
#
# All four similarity measures, for user-based and item-based KNN, across several k (mean-centered, shrinkage 100).

# %%
knn_search = {}
for kind in ["user", "item"]:
    for measure in ["cosine", "msd", "pearson", "pearson_baseline"]:
        for k in [10, 20, 40, 80, 160]:
            knn_search[(kind, measure, k)] = cross_validate(knn_cf_model, kind=kind, measure=measure, k=k, shrinkage=100)
knn_table = summarize(knn_search)
knn_table.index.names = ["kind", "measure", "k"]
knn_table.head(10)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, kind in zip(axes, ["user", "item"]):
    subset = knn_table.reset_index().query("kind == @kind")
    for measure, group in subset.groupby("measure"):
        group = group.sort_values("k")
        ax.plot(group.k, group["Val RMSE"], marker="o", label=measure)
    ax.axhline(bias_table["Val RMSE"].min(), color="gray", linestyle="--", label="bias baseline")
    ax.set(xscale="log", xlabel="Number of neighbors (k)", title=f"{kind.capitalize()}-based KNN CF")
    ax.legend()
axes[0].set_ylabel("Validation RMSE")
plt.tight_layout()
plt.show()

# %% [markdown]
# Next, the amount of similarity shrinkage for the best measure of each kind.

# %%
shrink_search = {}
for kind in ["user", "item"]:
    best_measure, best_k = knn_table.xs(kind, level="kind").index[0]
    for shrinkage in [0, 10, 25, 50, 100, 200]:
        shrink_search[(kind, best_measure, best_k, shrinkage)] = cross_validate(
            knn_cf_model, kind=kind, measure=best_measure, k=best_k, shrinkage=shrinkage)
shrink_table = summarize(shrink_search)
shrink_table.index.names = ["kind", "measure", "k", "shrinkage"]
shrink_table

# %% [markdown]
# **Reading the KNN results**
#
# * `msd` works best for both kinds here. `cosine` on raw ratings mostly measures "both users rate high", which carries
#   little information when most ratings are 4 or 5.
# * Validation RMSE stops changing above roughly k = 40: an item has only about 30 raters in a training fold, and only
#   those with positive similarity are used, so larger k includes no additional neighbors.
# * Too few neighbors (k = 10 or 20) gives noisier corrections and a larger train-validation gap (overfitting).
# * Some shrinkage beats none, because it down-weights similarities computed from only a handful of co-rated items.
# * Item-based KNN beats user-based KNN, as expected from the larger minimum number of ratings per item.

# %%
best_user_knn = shrink_table.xs("user", level="kind").index[0]   # (measure, k, shrinkage)
best_item_knn = shrink_table.xs("item", level="kind").index[0]
print("Best user-based KNN (measure, k, shrinkage):", best_user_knn)
print("Best item-based KNN (measure, k, shrinkage):", best_item_knn)

# %% [markdown]
# ### 8d. TruncatedSVD: number of components and fill strategy
#
# As in the lab, we plot training and validation RMSE as the number of components grows. Training RMSE always falls
# (more capacity to reconstruct the matrix); validation RMSE falls while the model captures real patterns, then rises
# once extra components start fitting noise.

# %%
svd_search = {}
for fill in ["mean", "baseline"]:
    for k in [1, 2, 3, 5, 10, 20, 50, 100]:
        svd_search[(fill, k)] = cross_validate(truncated_svd_model, n_components=k, fill=fill)
svd_table = summarize(svd_search)
svd_table.index.names = ["fill", "n_components"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, fill in zip(axes, ["mean", "baseline"]):
    group = svd_table.xs(fill, level="fill").sort_index()
    ax.plot(group.index, group["Train RMSE"], marker="o", label="Training RMSE")
    ax.plot(group.index, group["Val RMSE"], marker="o", label="Validation RMSE")
    ax.set(xscale="log", xlabel="Number of latent components", title=f"TruncatedSVD, {fill} fill")
    ax.legend()
axes[0].set_ylabel("RMSE")
plt.tight_layout()
plt.show()
svd_table.head(8)

# %% [markdown]
# ### 8e. SGD matrix factorization: factors, regularization and epochs
#
# For each (n_factors, reg) pair we train on each fold and record the validation RMSE **after every epoch**.
# Averaging those curves over the 5 folds gives the best number of epochs for that pair (a form of early stopping
# chosen by cross-validation, not by the test set).

# %%
MAX_EPOCHS = 100
mf_curves = {}
for n_factors in [2, 10, 50, 100]:
    for reg in [0.02, 0.05, 0.1, 0.2, 0.3]:
        train_curves, val_curves = [], []
        for train_idx, val_idx in FOLDS:
            _, history = train_sgd_mf(ratings.iloc[train_idx], n_factors=n_factors, reg=reg,
                                      n_epochs=MAX_EPOCHS, lr=0.01, eval_df=ratings.iloc[val_idx])
            train_curves.append(history["train"])
            val_curves.append(history["eval"])
        mf_curves[(n_factors, reg)] = (np.mean(train_curves, axis=0), np.mean(val_curves, axis=0))

mf_grid = pd.DataFrame(
    [(k, reg, int(np.argmin(val)) + 1, val.min(), train[np.argmin(val)], val[-1])
     for (k, reg), (train, val) in mf_curves.items()],
    columns=["n_factors", "reg", "best_epoch", "Val RMSE", "Train RMSE", f"Val RMSE @ {MAX_EPOCHS}"],
).sort_values("Val RMSE")
mf_grid.head(10)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
epochs = np.arange(1, MAX_EPOCHS + 1)
for reg in [0.02, 0.1, 0.3]:
    train, val = mf_curves[(50, reg)]
    axes[0].plot(epochs, val, label=f"val, reg={reg}")
    axes[0].plot(epochs, train, linestyle=":", label=f"train, reg={reg}")
axes[0].set(xlabel="Epoch", ylabel="RMSE", title="SGD MF learning curves (50 factors)", ylim=(0.5, 1.05))
axes[0].legend(fontsize=8)

pivot = mf_grid.pivot(index="reg", columns="n_factors", values="Val RMSE")
im = axes[1].imshow(pivot, cmap="viridis_r", aspect="auto")
axes[1].set(xticks=range(len(pivot.columns)), xticklabels=pivot.columns,
            yticks=range(len(pivot.index)), yticklabels=pivot.index,
            xlabel="n_factors", ylabel="reg", title="Best validation RMSE per configuration")
for (i, j), v in np.ndenumerate(pivot.to_numpy()):
    axes[1].text(j, i, f"{v:.4f}", ha="center", va="center", color="black", fontsize=8,
                 bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"))
plt.tight_layout()
plt.show()

# %% [markdown]
# **Reading the curves:** with weak regularization (reg = 0.02) training RMSE keeps dropping while validation RMSE
# turns upward after a few epochs: the factors memorize noise in the training ratings (overfitting).
# Stronger regularization keeps training and validation RMSE closer together and reaches a lower validation minimum.
# The best configuration is re-run through `cross_validate` below so it is evaluated exactly like every other model.

# %%
best_mf = mf_grid.iloc[0]
best_mf_params = dict(n_factors=int(best_mf.n_factors), reg=float(best_mf.reg),
                      n_epochs=int(best_mf.best_epoch), lr=0.01)
print("Best SGD MF parameters:", best_mf_params)

# %% [markdown]
# ### 8f. SGD MF: averaging several random starts
#
# SGD depends on the random initialization of the factors and the random order of the ratings. Two runs with
# different seeds give slightly different factor matrices, and part of their difference is noise.
# Averaging the predictions of several runs (same hyperparameters, different seeds) cancels part of that noise
# (variance reduction, the same idea as bagging) without making any single model more complex.

# %%
mf_seed_search = {}
for n_seeds in [1, 3, 5]:
    mf_seed_search[n_seeds] = cross_validate(sgd_mf_model, n_seeds=n_seeds, **best_mf_params)
mf_seed_table = summarize(mf_seed_search)
mf_seed_table.index.name = "n_seeds"
mf_seed_table

# %%
best_mf_seeds = int(mf_seed_table.index[0])
print("Best number of seeds:", best_mf_seeds)

# %% [markdown]
# ### 8g. Tuned models side by side
#
# The best configuration of each family, evaluated with the same 5-fold CV.

# %%
best_svd_fill, best_svd_k = svd_table.index[0]
best_imputer_user = imputer_table.xs("user", level="kind").index[0]   # (weights, k)
best_imputer_item = imputer_table.xs("item", level="kind").index[0]

tuned = {
    "Global mean": results["Global mean"],
    f"Bias baseline (reg={best_bias_reg})": bias_search[best_bias_reg],
    f"User KNN - KNNImputer ({best_imputer_user[0]}, k={best_imputer_user[1]})":
        imputer_search[("user", *best_imputer_user)],
    f"Item KNN - KNNImputer ({best_imputer_item[0]}, k={best_imputer_item[1]})":
        imputer_search[("item", *best_imputer_item)],
    f"User KNN CF ({best_user_knn[0]}, k={best_user_knn[1]}, shrink={best_user_knn[2]})":
        shrink_search[("user", *best_user_knn)],
    f"Item KNN CF ({best_item_knn[0]}, k={best_item_knn[1]}, shrink={best_item_knn[2]})":
        shrink_search[("item", *best_item_knn)],
    f"TruncatedSVD ({best_svd_fill} fill, k={best_svd_k})": svd_search[(best_svd_fill, best_svd_k)],
    "SGD MF ({n_factors} factors, reg={reg}, {n_epochs} epochs)".format(**best_mf_params): mf_seed_search[1],
}
if best_mf_seeds > 1:
    tuned["SGD MF avg of {s} seeds ({n_factors} factors, reg={reg}, {n_epochs} epochs)".format(
        s=best_mf_seeds, **best_mf_params)] = mf_seed_search[best_mf_seeds]
tuned_table = summarize(tuned)
tuned_table

# %% [markdown]
# ## 9. Blend the best models
#
# The KNN models and matrix factorization make different kinds of errors: KNN uses local neighborhoods, MF and
# TruncatedSVD use global latent patterns. A weighted average of their predictions can sometimes beat each model alone.
#
# * The inputs are the **out-of-fold** predictions saved by `cross_validate`: each training rating was predicted by
#   models that never saw it.
# * A linear regression with non-negative weights learns how much to trust each model.
# * To evaluate the blend fairly, the weights themselves are also cross-validated: for each fold, the weights are fitted
#   on the other 4 folds' out-of-fold predictions and applied to the held-out fold.

# %%
user_knn_name = [n for n in tuned if n.startswith("User KNN CF")][0]
item_knn_name = [n for n in tuned if n.startswith("Item KNN CF")][0]
svd_name = [n for n in tuned if n.startswith("TruncatedSVD")][0]
mf_name = [n for n in tuned if n.startswith("SGD MF")][-1]  # seed-averaged version if it won 8f
blend_components = [mf_name, item_knn_name, user_knn_name, svd_name]

oof_matrix = np.column_stack([tuned[name]["oof"] for name in blend_components])
y = ratings.rating.to_numpy(float)

blend_oof = np.zeros(len(y))
blend_scores = []
for train_idx, val_idx in FOLDS:
    blender = LinearRegression(positive=True).fit(oof_matrix[train_idx], y[train_idx])
    blend_oof[val_idx] = np.clip(blender.predict(oof_matrix[val_idx]), 1, 5)
    blend_scores.append(rmse(y[val_idx], blend_oof[val_idx]))

final_blender = LinearRegression(positive=True).fit(oof_matrix, y)
print("Blend weights:", dict(zip(blend_components, final_blender.coef_.round(3))))
print("Intercept:", round(final_blender.intercept_, 3))
print(f"Blend validation RMSE: {np.mean(blend_scores):.4f} (std {np.std(blend_scores):.4f})")

tuned["Blend: SGD MF + Item KNN + User KNN + TruncatedSVD"] = {
    "Val RMSE": np.mean(blend_scores), "Val Std": np.std(blend_scores),
    "Train RMSE": np.nan, "Seconds": sum(tuned[n]["Seconds"] for n in blend_components),
    "oof": blend_oof, "Fold RMSEs": np.array(blend_scores),
}

# %% [markdown]
# ## 10. Select the final model
#
# ### Final comparison table (5-fold CV, same folds for every model)

# %%
final_table = summarize(tuned)
final_table

# %%
fig, ax = plt.subplots(figsize=(9, 5))
plot_table = final_table.sort_values("Val RMSE", ascending=False)
ax.barh(plot_table.index, plot_table["Val RMSE"], xerr=plot_table["Val Std"], color="steelblue")
ax.set(xlabel="Validation RMSE (5-fold CV, lower is better)", title="Tuned model comparison",
       xlim=(plot_table["Val RMSE"].min() - 0.05, plot_table["Val RMSE"].max() + 0.02))
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Paired comparison against the best model
#
# `Val Std` (about 0.02) mostly reflects that some folds are harder than others **for every model**.
# Because all models use the same folds, a fairer test is the **per-fold difference** between each model and the best one:
# if a model is worse on every fold, the gap is real even when it is smaller than `Val Std`.

# %%
best_name = final_table.index[0]
paired = pd.DataFrame({
    name: {
        "Mean diff vs best": (res["Fold RMSEs"] - tuned[best_name]["Fold RMSEs"]).mean(),
        "Std of diff": (res["Fold RMSEs"] - tuned[best_name]["Fold RMSEs"]).std(),
        "Folds where worse": int((res["Fold RMSEs"] > tuned[best_name]["Fold RMSEs"]).sum()),
    }
    for name, res in tuned.items()
}).T.loc[final_table.index]
paired

# %% [markdown]
# ### Selection criteria
#
# We pick the model with the lowest cross-validated RMSE, checking that it is consistently better than the simpler
# alternatives across folds and that it is not overfitting badly. The justification (validation performance, over and
# underfitting, complexity, computation and interpretability) is discussed in the README using these results.

# %%
final_model_name = final_table.index[0]
runner_up = final_table.index[1]
print("Selected final model:", final_model_name)
print(f"Validation RMSE: {final_table.loc[final_model_name, 'Val RMSE']:.4f} "
      f"(std across folds {final_table.loc[final_model_name, 'Val Std']:.4f})")
print(f"Runner-up: {runner_up} with {final_table.loc[runner_up, 'Val RMSE']:.4f}")
print(f"Improvement over global mean: "
      f"{final_table.loc['Global mean', 'Val RMSE'] - final_table.loc[final_model_name, 'Val RMSE']:.4f}")
print(f"Improvement over bias baseline: "
      f"{final_table.loc[f'Bias baseline (reg={best_bias_reg})', 'Val RMSE'] - final_table.loc[final_model_name, 'Val RMSE']:.4f}")

# %% [markdown]
# ### Justification of the final model: SGD matrix factorization, average of 5 seeds
#
# (Numbers refer to the run above; seeds are fixed so the run is reproducible.)
#
# * **Validation performance:** lowest 5-fold CV RMSE (about 0.890), about 0.11 better than the global mean and
#   0.0065 better than the bias baseline. In the paired comparison it beats the bias baseline, both KNN CF models
#   and TruncatedSVD on 4 or 5 of the 5 folds, so the gain is consistent and not just fold-to-fold noise.
# * **Over and underfitting:** training RMSE (about 0.68) is below validation RMSE, as expected for a model with
#   many parameters, but the number of epochs and the regularization were selected by validation RMSE, which is
#   exactly where the validation curve bottoms out. Weaker regularization overfit visibly (Section 8e), and the
#   very simple models (global mean, bias baseline) underfit because they ignore user-item interactions.
# * **Blend vs single model:** the 4-model blend scored about the same (0.0002 worse on average, worse on 3 of 5
#   folds). It needs four models and a stacking layer for no measurable gain, so the simpler model is preferred.
# * **Complexity and computation:** each of the 5 runs has 100 factors for 200 users and 200 items (about 40,000
#   parameters plus 400 biases), kept in check by regularization. Training all 5 takes about 10 seconds on a laptop
#   and predicting is a single matrix product, so it is cheap to retrain.
# * **Interpretability:** less transparent than KNN ("users like you rated it 4"), but the bias terms are directly
#   interpretable (user generosity, item quality), and the latent factors summarize taste patterns. For a rating
#   prediction competition judged on RMSE, accuracy is the priority.

# %% [markdown]
# ## 11. Train on the full training set and generate predictions
#
# Now, and only now, the test file is used:
#
# 1. Refit every component of the final model on **all 7,500 training ratings** with the selected hyperparameters
#    (more data than any CV fold, so slightly better estimates).
# 2. Locate the 2,500 test user-item pairs in the prediction matrix.
# 3. Combine the component predictions with the blend weights learned from the out-of-fold predictions
#    (if the final model is a single model, use its predictions directly).
# 4. Clip to the valid 1 to 5 range. Predictions are **not** rounded, because rounding increases RMSE.
# 5. Save `predictions.csv` with columns `ID` and `rating`, in the original test order.

# %%
component_fns = {
    [n for n in tuned if n.startswith("SGD MF")][0]: lambda df: sgd_mf_model(df, **best_mf_params),
    mf_name: lambda df: sgd_mf_model(df, n_seeds=best_mf_seeds, **best_mf_params),
    svd_name: lambda df: truncated_svd_model(df, n_components=best_svd_k, fill=best_svd_fill),
    item_knn_name: lambda df: knn_cf_model(df, kind="item", measure=best_item_knn[0], k=best_item_knn[1],
                                           shrinkage=best_item_knn[2]),
    user_knn_name: lambda df: knn_cf_model(df, kind="user", measure=best_user_knn[0], k=best_user_knn[1],
                                           shrinkage=best_user_knn[2]),
}

test_rows, test_cols = positions(test_data)
assert (test_rows >= 0).all() and (test_cols >= 0).all(), "Every test user and item must exist in training"

if final_model_name.startswith("Blend"):
    component_preds = np.column_stack([
        np.clip(component_fns[name](ratings), 1, 5)[test_rows, test_cols] for name in blend_components
    ])
    test_predictions = final_blender.predict(component_preds)
elif final_model_name in component_fns:
    test_predictions = component_fns[final_model_name](ratings)[test_rows, test_cols]
else:
    raise ValueError(f"Add a refit function for {final_model_name}")

test_predictions = np.clip(test_predictions, 1, 5)
predictions = pd.DataFrame({"ID": test_data.ID, "rating": test_predictions})
predictions.to_csv("predictions.csv", index=False)
predictions.head()

# %% [markdown]
# ### Sanity checks on `predictions.csv`

# %%
saved = pd.read_csv("predictions.csv")
assert saved.shape == (2500, 2), saved.shape
assert list(saved.columns) == ["ID", "rating"]
assert saved.ID.equals(test_data.ID), "IDs must match the test file in the original order"
assert saved.ID.is_unique
assert saved.rating.notna().all()
assert saved.rating.between(1, 5).all()
print("predictions.csv passed all checks:", saved.shape)
print(saved.rating.describe().round(3))

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(saved.rating, bins=40, color="steelblue")
ax.set(title="Distribution of predicted test ratings", xlabel="Predicted rating", ylabel="Count")
plt.show()

# %% [markdown]
# Predicted ratings are concentrated around the mean (about 3.9) and spread less than actual ratings. That is expected
# for an RMSE-optimized model: when unsure, the best guess is close to the conditional average, not an extreme value.
