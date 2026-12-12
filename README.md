# Machine Learning

This repository contains mathematical derivations and Python implementations of machine learning methods for biomedical engineering and computational neuroscience. The work starts with the statistical assumptions and optimization objective of each model, then examines its numerical behavior and performance on synthetic or biomedical data.

## Projects

| Project | Methods | Core notebooks | Status |
| --- | --- | ---: | --- |
| [01- Support Vector Machines and Regression](01-%20Support%20Vector%20Machines%20and%20Regression/) | Convex duality, SMO, linear and kernel SVMs, multiclass classification, epsilon-SVR, nu-SVC, nu-SVR and one-class SVM, primal optimization, LS-SVM, direct multiclass and cost-sensitive SVM | 12 | 10 available |
| [02- Statistical Learning and Discriminant Analysis](02-%20Statistical%20Learning%20and%20Discriminant%20Analysis/) | Bayesian decision theory, MLE and MAP, Gaussian discriminants, Fisher LDA, covariance shrinkage, KNN | 4 | Planned |
| [03- Generalized Linear Models](03-%20Generalized%20Linear%20Models/) | Linear, logistic, multinomial and Poisson regression, regularization, point-process GLMs | 4 | Planned |
| [04- Latent Variable Models and Subspace Methods](04-%20Latent%20Variable%20Models%20and%20Subspace%20Methods/) | PCA, PPCA, factor analysis, EM, GMM, ICA, CCA, reduced-rank regression, dPCA, PCR and PLS | 4 | Planned |
| [05- Bayesian Inference and State Space Models](05-%20Bayesian%20Inference%20and%20State%20Space%20Models/) | Posterior inference, HMMs, GLM-HMMs, Kalman filtering, RTS smoothing, particle filtering, variational inference and MCMC | 5 | Planned |
| [06- Riemannian Machine Learning](06-%20Riemannian%20Machine%20Learning/) | SPD covariance geometry, AIRM, Log-Euclidean and Bures-Wasserstein distances, Riemannian means, tangent-space classification | 4 | Planned |
| [07- Gaussian Processes and Bayesian Optimization](07-%20Gaussian%20Processes%20and%20Bayesian%20Optimization/) | GP regression and classification, marginal likelihood, predictive uncertainty, expected improvement and UCB | 3 | Planned |
| [08- Decision Trees and Ensemble Learning](08-%20Decision%20Trees%20and%20Ensemble%20Learning/) | CART, random forests, bagging, AdaBoost and gradient boosting | 2 | Planned |
| [09- Neural Networks and Numerical Optimization](09-%20Neural%20Networks%20and%20Numerical%20Optimization/) | MLPs, backpropagation, gradient-based optimization, RNNs, BPTT and autoencoders | 3 | Planned |

Ten notebooks on support vector methods are available, including the existing medical benchmark. Probabilistic SVM and kernel approximation are planned. The planned collection comprises 41 core notebooks across the nine studies.

## Biomedical benchmarks

UCI Dermatology (366 records, 34 features and six diagnostic classes) provides a common classification task. NHANES anthropometry provides a body-weight regression task with six body measurements and sex as predictors. The existing SVM/SVR experiments use both datasets; their results and protocols are described in the first project.

Later studies will compare applicable models under shared preprocessing, data partitions and evaluation metrics. Sequential neural data and EEG will be used where the statistical structure of the model requires them. Dataset selection for those studies is still open.

## Implementation and evaluation

The methods are developed from their mathematical objectives, with numerical tests on controlled examples and comparisons against established implementations. For data-dependent experiments, preprocessing and model selection belong within the training partitions. The planned comparisons use stratified nested cross-validation for classification and grouped or temporal partitions when the data permit them. Model assessment includes convergence, uncertainty and sensitivity to assumptions where relevant.

Each study keeps its notebooks, implementation, tests, data notes, figures and numerical results together. Experiments are intended to fit within the memory and disk limits of Google Colab Free.

### Limitations

The existing Dermatology test results come from a small historical partition. The secondary NHANES development CSVs lack participant identifiers and do not establish the original survey cycle. A common regression benchmark requires documented CDC source records and a check of participant and survey-cycle separation before new comparative evaluations.
