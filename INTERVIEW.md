# Learning and interview guide (45–60 minutes)

1. Run `python churn.py --output output.json`. Find the train and test cohort ranges, row counts, churn rates and two model outputs.
2. Explain why all 900 holdout rows are later than training data. Identify which fields are omitted from FEATURES and why an ID, cohort, or future target could create leakage.
3. Compute precision and recall in plain English. Precision answers “Of predicted churners, how many actually churn?” Recall answers “Of actual churners, how many are detected?” Explain why the prior baseline has 78% accuracy but zero recall.
4. Reconstruct the local logit from the intercept and contributions in JSON. Apply sigmoid 1/(1+exp(-logit)); you should obtain about 0.369382 for the first sample. Verify against the model with the unit tests.
5. Predict what happens if a model uses a lower decision threshold: generally more customers will be classified as at risk, changing precision and recall. On a copied project, implement a threshold parameter and experiment on a separate validation cohort, rather than tuning the final holdout.
6. Read `permutation_roc_auc_decrease_mean`: which simulated feature caused the largest mean AUC decrease when shuffled? Explain why permutation importance can understate correlated features and cannot establish causation.
7. Run `python -m unittest discover -s tests -v`. Add a test that rejects a bad column or duplicate ID. Try seed 43 separately to observe sampling variability; do not choose seeds to maximize results.

## Interview questions

- **Why logistic regression?** A simple transparent probability model makes exact log-odds contributions possible and establishes a baseline for more complex models.
- **How would you avoid time leakage?** Construct snapshot features strictly from events available then, allow the target window to mature, isolate later held-out observations and fit every preprocessing stage on earlier training data.
- **What about real campaign design?** The model ranks potential risk, not who will benefit from an intervention. Establish costs and constraints and use randomized tests to evaluate retention actions.
- **Why not SHAP?** This model permits exact linear standardized-feature contributions; global importance is permutation-based. SHAP is a distinct attribution method and is not used.
- **What did you personally build?** Explain which steps you ran and changes you implemented. This is AI-assisted educational code; do not claim independent or production experience before actually demonstrating it.

## Official documentation

- scikit-learn logistic regression: https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- Permutation importance: https://scikit-learn.org/stable/modules/permutation_importance.html
- Model evaluation: https://scikit-learn.org/stable/modules/model_evaluation.html
- Common pitfalls and data leakage: https://scikit-learn.org/stable/common_pitfalls.html
