# Challenge 3 — Additional recommender experiments

## Model development and validation

Additional experiments evaluate regularized user/item biases, alternating least squares (ALS), interaction ridge, SGD matrix factorization with separate bias/factor regularization, and SVD++. The original comparison uses five-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) on the 7,500 training ratings. All reported scores are means of fold RMSE. Each model uses only the training portion of each fold, including implicit interaction histories. ID is not a predictor. No external data or hidden ratings are used.

| Model / configuration | Mean original-fold RMSE |
|---|---:|
| Global mean | 0.998454 |
| Bias baseline (user=6, item=6) | 0.896357 |
| Item interaction ridge (reg=10) | 0.895661 |
| ALS (50 factors, reg=6) | 0.892277 |
| SGD MF, separate regularization (factor=0.2, bias=0.1) | 0.889916 |
| Reproduced SGD MF benchmark | 0.889665 |
| SVD++ | **0.889075** |

The best SVD++ configuration uses 100 latent factors, learning rate 0.01, factor/bias/implicit regularization 0.2, 73 epochs, and prediction averaging over initialization seeds 42–46. Its original-fold RMSE standard deviation is 0.019986. The original split was used for tuning; its performance estimate is not independent of hyperparameter selection.

## Stability of fixed configurations

Two further shuffled five-fold splits (seeds 17 and 123) compare the fixed SVD++ configuration with the fixed SGD MF benchmark (100 factors, regularization 0.2, 83 epochs, seeds 42–46) and their equal-weight blend.

| Model | Seed 17 | Seed 123 | Mean across ten folds |
|---|---:|---:|---:|
| SGD MF | 0.892450 | 0.895139 | 0.893795 |
| Equal-weight blend | 0.892130 | 0.894517 | 0.893323 |
| SVD++ | **0.891872** | **0.893956** | **0.892914** |

SVD++ wins 10/10 additional fold comparisons against SGD MF. The average reduction is approximately 0.000881 RMSE. These are repeated splits of the same ratings, not independent external tests. Neither the modest reduction nor the win count guarantees a better hidden-test score.

## Proposed final model

Recommend SVD++ for team review. It incorporates the items a user rated in the current training set into the user representation, alongside explicit user/item latent factors and regularized biases. The implicit factors and five seeds add complexity and computation relative to a bias model; interpretation is less direct than KNN. The selected regularization and epoch limit mitigate overfitting. The original learned stacking experiment is excluded from the proposed notebook's selection table because its OOF meta-validation does not fully isolate outer validation ratings. The fixed equal-weight blend above does not fit meta-weights.

The proposed notebook retains the original required-model comparisons, recomputes the fixed SVD++ score, reads the experimental CSVs, and loads the test file only for final prediction. The candidate CSV contains 2,500 rows, original IDs in order, and finite unrounded ratings in [1, 5]. It is a candidate until the team approves adoption. The full integrated notebook still needs an end-to-end rerun in the team's environment.

## Reproduction

From the repository root, in a compatible Python environment (development environment: Python 3.13.5):

```sh
python -m pip install -r challenge3/requirements-svdpp.txt
python challenge3/models/challenge3_advanced_experiments.py --output challenge3/experiments/advanced_cv_results.csv
python challenge3/models/challenge3_mf_regularization.py --output challenge3/experiments/mf_regularization_results.csv
python challenge3/models/challenge3_svdpp_experiment.py --output challenge3/experiments/svdpp_results.csv
python challenge3/models/challenge3_repeated_validation.py --output challenge3/experiments/repeated_validation_results.csv
python challenge3/models/challenge3_svdpp_final.py --output challenge3/experiments/svdpp_candidate_predictions.csv
```

Open `challenge3/models/challenge3_recommender_svdpp.ipynb` in Jupyter or VS Code and run all cells after generating the experimental CSVs. The proposed notebook exports to `challenge3/experiments/svdpp_candidate_predictions.csv`, leaving the existing submission untouched. After team approval, set `SUBMISSION_PATH` to `challenge3/submissions/predictions.csv` and use the approved predictions. Package pins describe the available development environment, not a verified full Colab environment lock. The experiment scripts were also run in Colab; record its package versions if needed. Follow the course policy on attribution and AI assistance.
