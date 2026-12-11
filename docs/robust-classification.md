# Task 2: Robust Classification under Noisy Labels

## 1. Methodology

The main challenge in Task 2 is to train a reliable classifier when approximately 35% of the training labels are incorrect. Instead of treating all training samples equally, we use the noise probabilities estimated in Task 1 to reduce the influence of potentially mislabeled samples.

The dataset contains 7,216 training samples, 763 clean development samples, and 2,320 test samples, with 160 features and six classes. Before training the classifiers, the features are standardized using the statistics of the training set.

### 1.1 Baseline Models

We first trained Random Forest, XGBoost, Logistic Regression (LR), and Linear Discriminant Analysis (LDA) directly on the noisy training data. These models were selected to compare the performance of tree-based and linear classification methods.

The initial experiments showed that LDA performed better than the other baseline models. Therefore, the subsequent experiments mainly focused on improving LDA while exploring different ways of handling noisy labels.

### 1.2 Learning with Noisy Labels

We investigated three main approaches: sample weighting, sample filtering, and label correction.

For sample weighting, the weight of each training sample is calculated from its estimated noise probability:

\[
w_i=\max(0.05,(1-p_i)^\gamma),
\]

where \(p_i\) represents the estimated probability that the label of sample \(i\) is incorrect. The parameter \(\gamma\) controls how strongly potentially noisy samples are down-weighted. In this way, samples with less reliable labels contribute less to model training without being completely discarded.

Another approach is to remove samples with high noise probabilities. Given a threshold \(\tau\), the retained training subset is defined as

\[
D_\tau=\{(x_i,y_i):p_i<\tau\}.
\]

Although filtering reduces the amount of available training data, it can also improve the reliability of the remaining samples. Different thresholds were tested to find a suitable balance between data quantity and label quality.

We also experimented with label correction using group-based out-of-fold predictions. A training label was replaced when its estimated noise probability was sufficiently high, the predicted class differed from the original label, and the prediction confidence exceeded a predefined threshold.

In addition, Soft Label LDA, Gaussian EM, Noise-guided Soft LDA, and Regularized QDA were investigated to determine whether more flexible class distributions or soft label estimates could further improve classification performance.

### 1.3 Final Classification Model

Based on the experimental results, we selected a combination of filtered LDA and weighted Logistic Regression as the final model.

For LDA, training samples with noise probabilities below 0.3 are retained. The class means and shared covariance matrix are estimated from these samples. A small diagonal regularization term of \(10^{-6}\) is added to the covariance matrix for numerical stability.

For Logistic Regression, the filtering threshold is set to 0.4. The remaining samples are weighted by their estimated label reliability, using \(\gamma=1\). The regularization parameter \(C\) is set to 0.01, and the maximum number of iterations is 3,000.

Since LDA achieved better individual performance than Logistic Regression, a larger weight was assigned to its predictions. The final class probabilities are calculated as

\[
P(y|x)=0.9P_{\mathrm{LDA}}(y|x)
+0.1P_{\mathrm{LR}}(y|x).
\]

The predicted label is the class with the highest combined probability:

\[
\hat{y}=\arg\max_c P(y=c|x).
\]

This approach combines noise filtering, sample weighting, and probability fusion while keeping the final classification model relatively simple.

## 2. Experimental Results and Discussion

All classification methods were evaluated on the clean development set using Macro-F1 as the main evaluation metric. A total of 51 experimental configurations were evaluated. Table 1 presents representative results from the experiments.

**Table 1. Comparison of classification methods.**

| Method | Macro-F1 |
|---|---:|
| Random Forest | 0.5899 |
| XGBoost | 0.6534 |
| Logistic Regression | 0.7178 |
| Noise-weighted XGBoost | 0.7438 |
| LDA | 0.7798 |
| Gaussian EM | 0.7989 |
| Regularized QDA | 0.8148 |
| Noise-weighted LR | 0.8171 |
| Noise-weighted LDA | 0.8340 |
| Label-corrected LDA | 0.8369 |
| Filtered LDA | 0.8549 |
| Soft Label LDA | 0.8600 |
| Noise-guided Soft LDA | 0.8616 |
| Optimized Filtered LDA | 0.8674 |
| **Final Ensemble (LDA + LR)** | **0.8674** |

The baseline results show that the linear classifiers, particularly LDA, perform better than the tree-based models on this dataset. Random Forest and XGBoost achieve Macro-F1 scores of 0.5899 and 0.6534, respectively, while baseline LDA achieves 0.7798.

Introducing noise-based sample weights improves the performance of several classifiers. For example, the Macro-F1 of XGBoost increases from 0.6534 to 0.7438, an improvement of approximately 9.04 percentage points. This indicates that the noise probabilities obtained from Task 1 provide useful information for classification.

Among the investigated noise-handling strategies, sample filtering is particularly effective for LDA. The optimized filtered LDA achieves a Macro-F1 of 0.867350, which is approximately 8.75 percentage points higher than baseline LDA. A possible explanation is that removing potentially mislabeled samples allows more reliable estimation of the class means and shared covariance matrix.

Although label correction and soft label learning allow more training samples to be reused, they do not outperform the optimized filtering approach. Incorrect label corrections or inaccurate soft label estimates may introduce additional errors into the training process. Gaussian EM and Regularized QDA also achieve lower scores than the optimized LDA model under the evaluated configurations.

The final ensemble achieves a Macro-F1 of 0.867428, slightly higher than the individual filtered LDA model. However, the improvement from probability fusion is marginal. Most of the performance gain comes from noise-aware filtering and the improved LDA classifier rather than the ensemble itself.

### 2.1 Classification Performance

The overall performance of the final model is presented in Table 2.

**Table 2. Performance of the final classification model.**

| Metric | Score |
|---|---:|
| Accuracy | 0.8729 |
| Macro Precision | 0.8839 |
| Macro Recall | 0.8664 |
| Macro-F1 | 0.8674 |

The final model achieves an accuracy of 87.29% and a Macro-F1 of 86.74% on the clean development set. However, its performance varies across the six classes.

**Table 3. Class-wise classification results.**

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0 | 0.9360 | 0.9360 | 0.9360 |
| 1 | 0.7651 | 0.9828 | 0.8604 |
| 2 | 0.9714 | 0.6602 | 0.7861 |
| 3 | 0.8319 | 0.7557 | 0.7920 |
| 4 | 0.7987 | 0.8639 | 0.8301 |
| 5 | 1.0000 | 1.0000 | 1.0000 |

Classes 0 and 5 achieve relatively high F1-scores, while Classes 2 and 3 remain more difficult to classify. In particular, Class 2 has a precision of 0.9714 but a recall of only 0.6602. This means that most samples predicted as Class 2 are correct, but a considerable number of actual Class 2 samples are classified as other classes.

Class 1 shows the opposite pattern, with high recall but lower precision. These differences suggest that there is still room for improvement in distinguishing certain classes.

### 2.2 Generalization across Groups

Since the test samples come from unseen groups, we also examined the classification performance separately for the two development groups.

**Table 4. Group-wise classification performance.**

| Method | DVG00 | DVG01 | Overall Macro-F1 |
|---|---:|---:|---:|
| Filtered LDA (\(\tau=0.2\)) | 0.8228 | 0.9113 | 0.8664 |
| Filtered LDA (\(\tau=0.3\)) | 0.8154 | 0.9201 | 0.867350 |
| Final Ensemble | 0.8156 | 0.9201 | 0.867428 |

The final model achieves a Macro-F1 of 0.8156 on DVG00 and 0.9201 on DVG01. The difference between the two groups indicates that the model does not perform equally well across different groups.

Interestingly, using a lower filtering threshold of 0.2 improves the performance on the more difficult group, DVG00, although its overall Macro-F1 is slightly lower. This shows a possible trade-off between overall classification performance and robustness across groups.

As Macro-F1 is the primary evaluation metric, the ensemble model was selected to generate the final test predictions. Nevertheless, only two clean development groups are available, and the same development set was used for model selection. Therefore, the reported results should not be interpreted as an independent estimate of test performance.

## 3. Conclusion

In Task 2, we investigated several approaches to learning from noisy labels. The experiments showed that directly training classifiers on noisy data leads to lower classification performance, while using the estimated noise probabilities can substantially improve the results.

Among the evaluated methods, noise-aware filtering combined with LDA was the most effective approach. The final ensemble of filtered LDA and weighted Logistic Regression achieved a development Macro-F1 of 0.867428 and an accuracy of 87.29%.

The final model was used to generate predictions for all 2,320 test samples. The predictions were saved in `test_predictions.csv` according to the provided submission template.