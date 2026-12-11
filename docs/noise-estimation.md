# Task 1 — Training-label error detection

## Objective and validation split

For each of the 7,216 training samples, we estimate the probability that its observed six-class label is wrong. The inputs are the 160 numeric features. `sample_id` joins the scores to the submission template, and `group_id` controls cross-validation. Both identifiers are excluded from the model features.

We use five-fold `StratifiedGroupKFold` with seed 42. Each training row receives one out-of-fold (OOF) prediction from models fitted without any samples from its group. Scaling, the transition matrix, and model weights are fitted inside each outer training fold. The 763 clean development samples from two separate groups are used for comparison and method selection. Test data are unused in Task 1.

| Outer fold | Fit rows | Held-out rows | Group overlap |
| --- | ---: | ---: | ---: |
| 1 | 5,849 | 1,367 | 0 |
| 2 | 5,560 | 1,656 | 0 |
| 3 | 5,808 | 1,408 | 0 |
| 4 | 5,824 | 1,392 | 0 |
| 5 | 5,823 | 1,393 | 0 |

## Detection methods

Let $y$ be the observed label and $z$ the latent clean label. The baselines fit logistic regression, shrinkage LDA, or Extra Trees to the observed labels. Self-confidence assigns a score of $1-q_y(x)$, where $q_y$ is the model's OOF probability for the observed label. The logistic margin instead compares the observed label to the most probable alternative and assigns $(1+\max_{k\ne y}q_k-q_y)/2$. Out-of-sample label confidence and high-confidence examples for estimating label noise are motivated by Confident Learning. [Northcutt et al. (2021)](https://research.google/pubs/confident-learning-estimating-uncertainty-in-dataset-labels/).

The forward-corrected model uses a transition matrix $T_{kj}=P(y=j\mid z=k)$ and a linear softmax model $p_\theta(k\mid x)$ for the clean class. It minimizes the L2-regularized negative log likelihood of the observed labels under $P(y=j\mid x)=\sum_k p_\theta(k\mid x)T_{kj}$. The L2 coefficient is 0.005 on standardized feature weights. We compare a uniform matrix with 0.65 on the diagonal and 0.07 per alternative against a data-estimated matrix. [Patrini et al. (2017)](https://openaccess.thecvf.com/content_cvpr_2017/html/Patrini_Making_Deep_Neural_CVPR_2017_paper.html).

For the data-estimated matrix, an inner four-fold grouped split produces logistic OOF probabilities on the outer fit rows. In each predicted class, we take the top 22% by the gap between the two largest predicted probabilities, using at least 40 candidates when available. We count their observed labels, add a prior equivalent to 16 observations from the uniform matrix, and normalize the row. The five outer estimates put the largest off-diagonal mass on $0\to1$, $1\to2$, $2\to1$, $3\to4$, $4\to3$, and $5\to3$. These entries range from 0.234 to 0.285 across the fold-averaged matrix. Anchor contamination and group shift can affect these estimates.

Given the model and transition matrix, Bayes' rule yields the score for each sample's observed class:

$$
\widehat{P}(z\ne y\mid x,y)
=1-\frac{p_\theta(y\mid x)T_{yy}}{\sum_k p_\theta(k\mid x)T_{ky}}.
$$

We also fit a Gaussian discriminant model by expectation-maximization (EM) with the same estimated transition matrix and a shared, regularized covariance. EM assigns soft clean labels in its E-step and refits the class priors, means, and covariance in its M-step. An ensemble averages its posterior error score with that of the forward-corrected model.

## Experiments and selection

Training-label correctness is hidden. We therefore evaluate noise ranking on the clean development set with two simulated corruption scenarios. In each of 30 draws per scenario, we flip 267 of 763 labels (35.0%). The uniform scenario chooses one of the other five classes equally. The structured scenario sends 80% of flips to the dominant alternative listed above and distributes the other 20% uniformly across alternatives. The dominant flips were informed by the training anchors, so this scenario tests a training-informed hypothesis about the corruption mechanism. Each method sees the same simulated labels, and no model is refit on them. The development scores average predictions from the five outer-fold models.

| Method | Uniform AP | Structured AP | Mean AP | Mean precision at 35% | Mean Brier | Clean-dev macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic self-confidence | 0.9409 | 0.7352 | 0.8381 | 0.7715 | 0.1771 | 0.7380 |
| Logistic margin | 0.8954 | 0.7451 | 0.8202 | 0.7706 | 0.1575 | 0.7380 |
| LDA self-confidence | **0.9702** | 0.8529 | 0.9115 | 0.8227 | 0.1204 | 0.7724 |
| Extra Trees self-confidence | 0.9185 | 0.5902 | 0.7543 | 0.6574 | 0.2445 | 0.5767 |
| Forward correction with uniform transition | 0.9427 | 0.7413 | 0.8420 | 0.7750 | 0.1267 | 0.7314 |
| **Forward correction with estimated transition** | 0.9512 | **0.9006** | **0.9259** | **0.8466** | **0.0777** | **0.8188** |
| Gaussian EM with estimated transition | 0.9611 | 0.8415 | 0.9013 | 0.8111 | 0.1347 | 0.7788 |
| Forward correction and EM ensemble | 0.9572 | 0.8912 | 0.9242 | 0.8313 | 0.0893 | 0.7895 |

Average Precision (AP) ranks flipped labels as positives. Precision at 35% is the fraction of true flips in the 267 highest-scored development rows. The Brier score is the mean squared difference between the error score and the binary flip indicator, so smaller is better. The clean-dev macro-F1 is an auxiliary measure of class prediction quality. The experiment CSV records means and AP standard deviations across repeated corruptions of the same development set.

We select forward correction with the estimated transition matrix by mean AP across scenarios. It gains 0.1592 AP over its uniform-transition counterpart under structured corruption. LDA self-confidence leads under uniform corruption, while the estimated-transition forward model has the lowest Brier score across the two scenarios. Its OOF output has a mean error probability of 0.2860. The data card estimates about 35% corruption, so the model may understate absolute risk in the training set. The training-label AP and probability calibration remain unverified because individual clean training labels are unavailable. The simulation also cannot establish how well a class-conditional transition model handles feature-dependent corruption.

## Reproduction and handoff

From the repository root run `python task1.py --data-dir data --output-dir outputs/task1` with the pinned environment. The submitted run used Python 3.13, NumPy 2.5.0, pandas 3.0.3, SciPy 1.18.0 and scikit-learn 1.9.0, with four worker threads.

- `train_noise_scores.csv` contains 7,216 rows with columns `sample_id` and `noise_probability`. The IDs match `data/noise_score_template.csv` in value and order, and every score is finite and in $[0,1]$.
- `outputs/task1/outputs/task1_experiments.csv` contains scenario-level AP, precision, Brier score, and clean development macro-F1.
- Task 2 can join `train_noise_scores.csv` to `data/train_noisy.csv` by `sample_id`. Higher scores correspond to more suspected label errors.
