# Support Vector Machines and Regression

Python implementations of support vector classification, regression, and one-class novelty detection, including probability calibration and Gaussian kernel approximation with Nyström and random Fourier features. The solvers use sequential minimal optimization, fixed-mass pairwise updates, primal splitting, least-squares linear systems, and joint multiclass margin optimization. The medical benchmark compares predictions on UCI Dermatology and NHANES anthropometric data with scikit-learn under matching model parameters and data partitions.

## Mathematical methods

The binary SVM solves the dual problem

$$
\max_{\alpha}\left[\sum_i\alpha_i-\frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j K(x_i,x_j)\right],
\qquad 0\leq\alpha_i\leq C,\quad \sum_i\alpha_i y_i=0.
$$

Epsilon-SVR uses the loss max(0, |y − f(x)| − ε) and a quadratic penalty on the RKHS weight vector. The implementations include linear, polynomial and Gaussian kernels. Small numerical examples examine feature maps, margins, primal-dual agreement and support-vector coefficients.

## Notebooks

| Notebook | Content |
| --- | --- |
| [01 - Optimization and duality](Notebooks/01-%20Optimization%20And%20Duality.ipynb) | Linear and quadratic programming, [Lagrange duality](#optimization-and-duality) |
| [02 - Linear SVM](Notebooks/02-%20Linear%20SVM.ipynb) | Binary SMO, [soft margins and regularization](#linear-svm) |
| [03 - Kernel SVM](Notebooks/03-%20Kernel%20SVM.ipynb) | Explicit feature maps, Gaussian and polynomial kernels, [XOR and rings](#kernel-svm) |
| [04 - Multiclass SVM](Notebooks/04-%20Multiclass%20SVM.ipynb) | [OVO voting and OVR decision scores](#multiclass-svm) |
| [05 - Support vector regression](Notebooks/05-%20Support%20Vector%20Regression.ipynb) | [Epsilon-insensitive loss, working-set updates and sample weights](#support-vector-regression) |
| [06 - Nu support vector machines and regression](Notebooks/06-%20Nu%20Support%20Vector%20Machines%20and%20Regression.ipynb) | Fixed-mass dual optimization, margin and tube-width recovery, [synthetic experiments](#nu-support-vector-machines-and-regression) |
| [07 - One-class SVM and anomaly detection](Notebooks/07-%20One%20Class%20SVM%20and%20Anomaly%20Detection.ipynb) | Support estimation, kernel geometry and [training contamination](#one-class-svm-and-anomaly-detection) |
| [08 - Primal optimization and least squares SVM](Notebooks/08-%20Primal%20Optimization%20and%20Least%20Squares%20SVM.ipynb) | ADMM, four margin losses, LS-SVM, [conditioning and response contamination](#primal-optimization-and-least-squares-svm) |
| [09 - Direct multiclass and cost-sensitive SVM](Notebooks/09-%20Direct%20Multiclass%20and%20Cost%20Sensitive%20SVM.ipynb) | Joint margin optimization, class weights and [asymmetric costs](#direct-multiclass-and-cost-sensitive-svm) |
| [10 - Probabilistic SVM](Notebooks/10-%20Probabilistic%20SVM.ipynb) | Platt scaling, isotonic regression and [pairwise probability coupling](#probabilistic-svm) |
| [11 - Scalable SVM and kernel approximation](Notebooks/11-%20Scalable%20SVM%20and%20Kernel%20Approximation.ipynb) | Nyström and random Fourier features, [accuracy and storage](#scalable-svm-and-kernel-approximation) |
| [12 - Medical benchmark](Notebooks/12-%20Medical%20SVM%20And%20SVR%20Benchmark.ipynb) | [Dermatology classification](#dermatology-nested-classification), [NHANES regression](#nhanes-grouped-regression), probability calibration, novelty detection, solver comparisons and feature sensitivity |

Earlier benchmark results are reported separately in [Notebook 12](Notebooks/12-%20Medical%20SVM%20And%20SVR%20Benchmark.ipynb#historical-benchmark).

## Optimization and duality

[Notebook 01](Notebooks/01-%20Optimization%20And%20Duality.ipynb) uses two-variable solvers for linear programming and strictly convex quadratic programming. The LP solver evaluates feasible vertices, while the QP solver also considers stationary points in the interior and on active boundaries.

![Feasible sets and objective contours for linear and quadratic programming](Figures/Optimization%20Feasible%20Regions.png)

The equality constraint in the linear program reduces the feasible set to a line segment, with the minimum at one endpoint. The quadratic program reaches its minimum at the intersection of x₁ + x₂ = 2 and −x₁ + 2x₂ = 2.

![Primal and Lagrange dual objective functions](Figures/Primal%20Dual%20Objectives.png)

For the scalar problem min x² subject to x ≥ 1, the primal minimum occurs at x = 1 and the dual maximum at α = 2. Both objective values equal 1, and the stationarity and complementary slackness residuals are zero.

## Linear SVM

[Notebook 02](Notebooks/02-%20Linear%20SVM.ipynb) solves the soft-margin dual problem by sequential minimal optimization. On six separable observations, the recovered weight vector is (1, 0) and the margin width is 2. The primal and dual objectives both equal 0.5.

![Linear decision boundary and margins on separable data](Figures/Linear%20SVM%20Separable%20Margin.png)

The second experiment uses two overlapping Gaussian classes with 60 training and 20 test observations. Four values of C are fitted to the same training sample.

![Decision boundaries and margins for four values of C](Figures/Linear%20SVM%20Margin%20Tradeoff.png)

| C | Margin width | Support vectors | Mean training slack | Test accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 | 2.3831 | 49 | 0.5488 | 0.95 |
| 0.5 | 1.3785 | 34 | 0.4676 | 0.90 |
| 5 | 1.0899 | 30 | 0.4559 | 0.90 |
| 50 | 1.0875 | 29 | 0.4559 | 0.90 |

The margin narrows with increasing C, and fewer training points retain nonzero dual coefficients. The decision boundary changes little between C = 5 and C = 50. Test accuracy is measured on a single synthetic split.

## Kernel SVM

[Notebook 03](Notebooks/03-%20Kernel%20SVM.ipynb) extends SMO to polynomial and Gaussian kernels. The degree-two polynomial kernel is compared with its explicit six-dimensional feature map. The two inner products agree to floating-point precision.

### XOR

The XOR sample contains 64 points in four Gaussian clusters. With 48 training and 16 test observations (seed 2026), the linear, quadratic and Gaussian classifiers use C = 10.

![Linear, polynomial and Gaussian decision regions for XOR](Figures/Kernel%20SVM%20XOR.png)

The cross term in the quadratic feature map separates the alternating quadrants. Both nonlinear classifiers correctly label all 16 test points.

### Concentric rings

The ring sample contains 80 points, split into 60 training and 20 test observations (seed 2027). The Gaussian bandwidth varies while C remains fixed at 10.

![Linear and Gaussian decision regions for concentric rings](Figures/Kernel%20SVM%20Concentric%20Rings.png)

| Dataset | Kernel | Test accuracy | Support vectors |
| --- | --- | ---: | ---: |
| XOR | Linear | 0.6875 | 46 |
| XOR | Polynomial (d = 2) | 1.00 | 4 |
| XOR | RBF (σ = 0.5) | 1.00 | 17 |
| Rings | Linear | 0.50 | 47 |
| Rings | RBF (σ = 0.15) | 0.95 | 51 |
| Rings | RBF (σ = 0.5) | 0.95 | 14 |
| Rings | RBF (σ = 2.5) | 1.00 | 37 |

The intermediate Gaussian bandwidth uses the fewest support vectors on the rings. The broader kernel also separates both rings on the held-out sample. All seven fits have KKT residuals below 10⁻³; these comparisons use synthetic data and one split per dataset.

## Multiclass SVM

[Notebook 04](Notebooks/04-%20Multiclass%20SVM.ipynb) compares one-vs-one (OVO) and one-vs-rest (OVR) classification using the binary SMO solver. OVO fits k(k − 1)/2 classifiers and resolves tied votes by summing signed margins. OVR fits k classifiers and selects the largest decision score.

### Gaussian classes

Three Gaussian clusters contain 72 observations, split into 54 training and 18 test points (seed 2026). The linear OVO and OVR classifiers both classify every test observation correctly, although their decision regions differ.

![OVO and OVR decision regions for three Gaussian classes](Figures/Multiclass%20SVM%20Gaussian%20Regions.png)

### Concentric classes

Four concentric rings contain 112 observations, with 84 for training and 28 for testing (seed 2027). The comparison uses C = 10 and a Gaussian bandwidth of σ = 0.7. Crosses indicate held-out observations in both figures.

![Multiclass decision regions for linear and Gaussian kernels](Figures/Multiclass%20SVM%20Concentric%20Rings.png)

| Dataset | Strategy | Kernel | Test accuracy | Macro-F1 |
| --- | --- | --- | ---: | ---: |
| Gaussian | OVO | Linear | 1.0000 | 1.0000 |
| Gaussian | OVR | Linear | 1.0000 | 1.0000 |
| Rings | OVO | Linear | 0.2857 | 0.2534 |
| Rings | OVO | RBF | 0.9643 | 0.9641 |
| Rings | OVR | Linear | 0.2857 | 0.1681 |
| Rings | OVR | RBF | 0.9643 | 0.9641 |

Both Gaussian-kernel classifiers misclassify the same single observation from the third ring. The linear decision regions fail to follow the radial class structure. The maximum component KKT residual stays below the solver tolerance of 10⁻³ in all six fits. The results describe two simulated samples; the six-class Dermatology comparison is in Notebook 12.

## Support vector regression

[Notebook 05](Notebooks/05-%20Support%20Vector%20Regression.ipynb) implements ε-SVR by working-set SMO, with sample weights entering the upper bounds on the dual multipliers. On the noiseless line y = 2x + 1, the solver recovers a slope of 1.95 and an intercept of 1 at ε = 0.10. The weighted example uses three identical inputs with conflicting targets to examine the effect of changing the penalty assigned to one observation.

### Epsilon-insensitive tubes

A noisy sine sample contains 80 observations (noise standard deviation 0.12). The shuffled split uses 60 training and 20 test observations (seed 2026). The four fits share C = 5 and σ = 0.8.

![Regression functions and epsilon-insensitive tubes for four tube widths](Figures/SVR%20Epsilon%20Tubes.png)

The shaded bands extend ε above and below each fitted function. Open circles mark support vectors, and crosses identify test observations.

| ε | Support vectors | Test MAE | Test RMSE | Test R² |
| ---: | ---: | ---: | ---: | ---: |
| 0.02 | 56 | 0.1033 | 0.1424 | 0.9542 |
| 0.10 | 25 | 0.1053 | 0.1367 | 0.9578 |
| 0.25 | 8 | 0.1752 | 0.2224 | 0.8882 |
| 0.50 | 5 | 0.2927 | 0.3556 | 0.7141 |

Widening the tube reduces the number of support vectors. The two largest widths flatten the fitted function near the extrema and increase test RMSE on this split.

### Convergence and sparsity

![Dual objective, working-set gap, support-vector count and test RMSE](Figures/SVR%20Convergence%20and%20Sparsity.png)

The recorded dual objective for ε = 0.10 increases monotonically over 309 pair updates. Across the four fits, the maximum KKT residual is 6.08 × 10⁻⁴ and the maximum relative primal-dual gap is 7.99 × 10⁻⁴. These experiments use simulated one-dimensional data; Notebook 12 applies the regression solver to NHANES anthropometry.

## Nu support vector machines and regression

[Notebook 06](Notebooks/06-%20Nu%20Support%20Vector%20Machines%20and%20Regression.ipynb) uses a fixed-mass dual formulation for ν-SVC and ν-SVR. In classification, each class carries multiplier mass ν/2 under the normalized cap 1/n. In regression, the two multiplier groups each carry mass Cnν/2, and the tube half-width ε is recovered from the optimality conditions. Both solvers use pairwise coordinate updates in [nu_svm.py](Code/nu_svm.py).

### Classification

A two-moons sample contains 140 observations, with 105 for training and 35 for testing. The split is stratified (seed 42), and the Gaussian kernel has σ = 0.6. As ν increases from 0.25 to 0.85, more training observations become support vectors.

![Decision boundaries at nu 0.25 and 0.85](Figures/Nu%20SVC%20Decision%20Boundaries.png)

The solid contour marks the decision boundary, the dashed contours mark the normalized margins, and circles identify support vectors.

All four fits satisfy the observed bounds on the training fractions. Their test labels agree with scikit-learn in every case, with a maximum absolute difference of 7.55 × 10⁻⁸ between normalized decision scores. The feasibility examples also examine an imbalanced sample and coincident inputs.

### Regression

The regression sample contains 84 observations of a sine function with Gaussian noise (standard deviation 0.12). With 63 training and 21 test observations, the experiments hold C = 1 and σ = 0.8 fixed while varying ν.

![Regression functions and insensitive tubes](Figures/Nu%20SVR%20Regression%20Tubes.png)

Increasing ν narrows the insensitive tube. At ν = 0.95, the learned ε is close to zero, and every training observation has a nonzero regression coefficient.

The test MAE ranges from 0.0862 to 0.0977 across the five settings. The largest absolute prediction difference from scikit-learn is 2.88 × 10⁻⁷.

### Numerical convergence

The working-set gap falls to the specified tolerance in both experiments. The notebook also examines the equivalent C-SVC and epsilon-SVR problems and includes analytic examples with zero margin or zero tube width.

![Working-set convergence for nu-SVC and nu-SVR](Figures/Nu%20SVM%20Working%20Set%20Convergence.png)

| Diagnostic (maximum over the fitted models) | Nu-SVC | Nu-SVR |
| --- | ---: | ---: |
| KKT residual | 6.52e-10 | 6.23e-08 |
| Absolute primal-dual gap | 1.42e-11 | 1.68e-07 |
| Constraint residual | 1.11e-16 | 7.11e-15 |

The [classification results](Results/nu_svc_synthetic.csv) and [regression results](Results/nu_svr_synthetic.csv) contain the per-setting metrics and solver diagnostics. The [32 numerical tests](Tests/test_nu_svm.py) cover reference agreement, kernel choices, constraints and degenerate solutions. The experiments are synthetic; medical evaluation is reserved for Notebook 12.

## One-class SVM and anomaly detection

[Notebook 07](Notebooks/07-%20One%20Class%20SVM%20and%20Anomaly%20Detection.ipynb) estimates the support of a reference distribution by separating its feature vectors from the origin. The [NumPy solver](Code/one_class_svm.py) minimizes the quadratic dual objective by pairwise updates with Σᵢ αᵢ = 1 and 0 ≤ αᵢ ≤ 1/(νn). The decision threshold is recovered from the KKT conditions.

### Novelty detection

The reference sample consists of 180 points drawn from a ring with uniform angle and Gaussian radius (mean 2, standard deviation 0.15; seed 42). The independent test sample contains 160 normal points, 40 inner anomalies and 40 outer anomalies. The first experiment fixes the Gaussian width at σ = 0.45 and varies ν from 0.06 to 0.36.

![One-class SVM decision regions](Figures/One%20Class%20SVM%20Decision%20Regions.png)

The first two values of ν produce the same boundary because the coefficient cap is inactive. Larger values reject more normal test points while retaining full recall for both anomaly groups.

### Kernel geometry

At ν = 0.12, three Gaussian widths are compared with a linear kernel and a centroid-distance baseline. The narrow Gaussian kernel leaves gaps along the ring. The linear solution has nearly zero scores because the origin lies inside the convex hull of the training sample.

![Decision regions for Gaussian and linear kernels](Figures/One%20Class%20SVM%20Kernel%20Geometry.png)

The centroid-distance baseline misses all inner anomalies. A nonlinear boundary can reject observations on either side of the ring.

### Training contamination

With ν = 0.12 and σ = 0.45, replacing normal training points with anomalies changes the fitted boundary. Each fit uses 180 observations and the same test sample. Inner-anomaly recall deteriorates more rapidly than outer-anomaly recall.

![Effect of training contamination on the decision boundary](Figures/One%20Class%20SVM%20Training%20Contamination.png)

| Training contamination | AUROC | Average precision | Balanced accuracy | Inner recall | Outer recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0% | 1.0000 | 1.0000 | 0.8844 | 1.00 | 1.00 |
| 10% | 0.8707 | 0.8497 | 0.7781 | 0.60 | 0.95 |
| 20% | 0.7213 | 0.7408 | 0.6969 | 0.45 | 0.90 |

The Gaussian fits agree with scikit-learn on test labels and support sets. The maximum absolute difference between normalized decision scores is below 4 × 10⁻⁹. The [22 numerical tests](Tests/test_one_class_svm.py) also examine feasible coefficients, threshold recovery and degenerate solutions.

The [experiment results](Results/one_class_svm_synthetic.csv), [centroid comparison](Results/one_class_svm_centroid.csv) and [threshold-based intervals](Results/one_class_svm_bootstrap.csv) accompany the notebook. The intervals condition on a single fitted boundary and the observed test groups. These experiments use simulated anomalies; a medical novelty study requires a defined reference population and an independent anomaly definition.

## Primal optimization and least squares SVM

[Notebook 08](Notebooks/08-%20Primal%20Optimization%20and%20Least%20Squares%20SVM.ipynb) studies linear hinge and epsilon-insensitive losses and their squared variants. The [ADMM solver](Code/primal_svm.py) splits the residual from the linear predictor, factors a feature-space matrix once, and uses scalar proximal updates. A feasible dual solution supplies a lower bound on the primal objective. Least-squares SVM uses Cholesky solves for both linear and kernel models.

### Classification

Two overlapping Gaussian classes contain 80 observations each. A stratified 75/25 split uses seed 42, with C = 1 for all three losses. The hinge solution has the smallest fraction of active training coefficients, while the least-squares fit has dense coefficients.

![Linear decision boundaries for hinge, squared hinge and LS-SVM](Figures/Primal%20SVM%20Decision%20Boundaries.png)

| Loss | Test accuracy | Active fraction |
| --- | ---: | ---: |
| Hinge | 0.900 | 0.1250 |
| Squared hinge | 0.925 | 0.2167 |
| LS-SVM | 0.900 | 1.0000 |

### Regression

The simulated response follows y = 1.5x + 0.7 + e, with 100 observations and Gaussian noise of standard deviation 0.25. The models use 75 training points, C = 1 and ε = 0.2 for the two tube losses. Five training responses are then increased by 3, keeping the test sample fixed.

![Regression fits before and after shifting training responses](Figures/Primal%20SVR%20Response%20Contamination.png)

| Loss | Clean test RMSE | Contaminated test RMSE |
| --- | ---: | ---: |
| Epsilon-insensitive | 0.2783 | 0.2809 |
| Squared epsilon-insensitive | 0.2768 | 0.4647 |
| LS-SVM | 0.2759 | 0.3721 |

The linear tail of the ordinary epsilon-insensitive loss limits sensitivity to large response residuals. Both quadratic losses produce larger intercept shifts in this experiment.

### Conditioning and numerical agreement

The normal matrix for linear LS-SVM is X<sub>c</sub><sup>T</sup>X<sub>c</sub> + λI, where λ = 1/C. With nearly redundant predictors, a very small penalty gives large weights despite little change in test error.

![Condition number and weight norm as the ridge penalty varies](Figures/LS%20SVM%20Conditioning.png)

The free-intercept fits agree with their matched reference objectives to numerical precision. The maximum absolute test-score or prediction difference is below 10⁻⁶. The centered Gaussian kernel-ridge solution agrees with kernel LS-SVM to within 1.33 × 10⁻¹⁵ on the regression test sample. Penalizing the intercept separately permits direct comparison with LIBLINEAR. The squared losses converge in fewer ADMM iterations at the chosen penalty.

[Convergence curves](Figures/Primal%20SVM%20Convergence.png), [classification results](Results/primal_svm_classification.csv), [regression results](Results/primal_svm_regression.csv) and [32 numerical tests](Tests/test_primal_svm.py) accompany the notebook. The simulated samples isolate the loss functions and numerical behavior; larger feature dimensions increase the cost of the linear factorization, and kernel LS-SVM still requires a dense Gram matrix.

## Direct multiclass and cost-sensitive SVM

[Notebook 09](Notebooks/09-%20Direct%20Multiclass%20and%20Cost%20Sensitive%20SVM.ipynb) compares the Crammer-Singer objective with one-vs-one and one-vs-rest classification. The [joint solver](Code/direct_multiclass_svm.py) updates one row of dual coefficients at a time through projection onto a translated simplex. The same module contains a binary SMO solver with individual box constraints.

### Multiclass classification

Three overlapping Gaussian classes contain 120, 60 and 20 training observations. An independent test sample contains 300 observations with the same class proportions. The linear classifiers use C = 0.5 and a penalized intercept. Their overall accuracy is similar, but the decision regions for the smallest class differ.

![Direct and decomposed multiclass decision regions](Figures/Direct%20Multiclass%20Decision%20Regions.png)

### Class weights and asymmetric costs

The joint fits either increase the training weight of class 2 or increase its required margin against class 0. The latter fit targets a particular error without penalizing every margin violation for class 2 equally. Evaluation uses one cost matrix, with a cost of 6 for predicting class 0 when the true class is 2 and unit cost for the other mistakes.

![Cost-sensitive decision regions](Figures/Cost%20Sensitive%20Decision%20Regions.png)

| Fit | Balanced accuracy | Class 2 recall | Mean test cost |
| --- | ---: | ---: | ---: |
| Uniform | 0.8093 | 0.6000 | 0.2467 |
| Weight 3 | 0.8611 | 0.8333 | 0.1867 |
| Weight 6 | 0.8574 | 0.9000 | 0.2000 |
| Asymmetric margin | 0.8574 | 0.7667 | 0.1667 |

![Confusion matrices under uniform and asymmetric margins](Figures/Asymmetric%20Cost%20Confusion.png)

The asymmetric margin gives the lowest mean cost on this sample. Increasing the class weight to 6 recovers more class 2 observations, but also assigns more observations from the other classes to class 2.

### Numerical comparison

An independent SciPy SLSQP solution of the primal epigraph problem gives the same test labels as the joint solver in all four settings. The weighted binary linear and Gaussian SVMs agree with the corresponding scikit-learn fits on all test labels. Both weighted binary fits recover more observations from the rare class. The costs are hypothetical, and the experiments use one synthetic train/test realization.

[Multiclass comparison](Results/direct_multiclass_comparison.csv), [cost experiments](Results/direct_multiclass_costs.csv), [weighted binary comparison](Results/weighted_svm_comparison.csv), [convergence curves](Figures/Direct%20Multiclass%20Convergence.png) and [29 numerical tests](Tests/test_direct_multiclass_svm.py) accompany the notebook.

## Probabilistic SVM

[Notebook 10](Notebooks/10-%20Probabilistic%20SVM.ipynb) fits probability maps to SVM decision scores using Platt scaling and isotonic regression. The [calibration module](Code/probabilistic_svm.py) implements damped Newton updates, pool-adjacent-violators and pairwise coupling. Calibration samples are independent of the SVM training and test samples.

### Binary calibration

Two Gaussian classes have a common standard deviation of 0.8 and a class ratio of 2:1. The linear SVM uses C = 0.5, with 180 training, 360 calibration and 900 test observations (seed 42). The known Gaussian posterior provides a population reference.

![Calibration functions and binary test reliability](Figures/Probabilistic%20SVM%20Binary%20Calibration.png)

| Method | Test log loss | Test Brier score |
| --- | ---: | ---: |
| Prevalence | 0.636514 | 0.222222 |
| Raw sigmoid | 0.213031 | 0.055382 |
| Platt | 0.145629 | 0.042537 |
| Isotonic | 0.246634 | 0.043344 |
| Gaussian posterior | 0.144393 | 0.042217 |

Platt scaling corrects the slope and intercept of the score-to-probability map. Isotonic regression reduces Brier score relative to the raw sigmoid, but three positive test observations receive zero probability, increasing log loss.

### Multiclass probabilities

The three-class experiment uses 200 training, 400 calibration and 1,000 test observations with class proportions of 60%, 30% and 10%. Each one-vs-one classifier is calibrated separately. Pairwise coupling recovers a common probability vector by minimizing the squared discrepancies between complementary pairwise estimates.

![Classwise reliability for coupled multiclass probabilities](Figures/Probabilistic%20SVM%20Multiclass%20Reliability.png)

| Method | Test log loss | Test Brier score | Test accuracy |
| --- | ---: | ---: | ---: |
| Prevalence | 0.897946 | 0.540000 | 0.600 |
| Raw sigmoid + coupling | 0.401461 | 0.210982 | 0.865 |
| Platt + coupling | 0.343000 | 0.191029 | 0.864 |
| Gaussian posterior | 0.335048 | 0.185266 | 0.874 |

Calibration improves both probability scores with little change in classification accuracy. The multiclass Brier score sums squared errors across classes; the binary table uses the class 1 convention. Reliability curves use ten equal-width bins, with marker sizes proportional to bin counts. Sparse bins for the least prevalent class yield less stable frequency estimates.

The [23 numerical tests](Tests/test_probabilistic_svm.py) compare the calibration routines with SciPy and scikit-learn and cover constant scores, repeated scores and inconsistent pairwise probabilities. These experiments use fixed class proportions; a shift in prevalence or score distribution may require recalibration.

## Scalable SVM and kernel approximation

[Notebook 11](Notebooks/11-%20Scalable%20SVM%20and%20Kernel%20Approximation.ipynb) compares Gaussian kernel approximation by Nyström and random Fourier features. The [feature maps](Code/kernel_approximation.py) are implemented in NumPy. The approximate models use the linear ADMM solver from Notebook 08, with scikit-learn SVC and SVR providing the exact RBF reference.

### Kernel approximation error

The landmark sample contains 1,024 six-dimensional uniform observations on [-2, 2]. Relative Frobenius error is measured on a separate sample of 256 observations using a Gaussian width of 1.4. Each feature dimension is evaluated over five random draws. Nyström gives lower kernel error over the tested dimensions, while the Fourier error decreases approximately with the inverse square root of the feature count.

![Relative kernel approximation error](Figures/Kernel%20Approximation%20Error.png)

### Classification and regression

The nonlinear response combines a sine, a cosine and an interaction between two input coordinates, with Gaussian noise of standard deviation 0.3. Classification uses the sign of the noisy response. Training samples of 256, 1,024 and 4,096 observations share independent validation and test samples of 1,024 observations each. The penalty is scaled as C = a/n; the multiplier a is selected on the validation sample using the exact kernel. Both approximations use the same selected penalties. The SVR tube half-width is 0.15.

![Classification and regression errors across training sizes](Figures/Scalable%20SVM%20and%20SVR%20Prediction.png)

The following tables use 4,096 training observations and 256 features for each approximate model.

| Classification method | Test accuracy | Disagreement with exact SVC |
| --- | ---: | ---: |
| Exact RBF | 0.8467 | 0.0000 |
| Nyström | 0.7988 | 0.0732 |
| Random Fourier features | 0.7783 | 0.1328 |

| Regression method | Test RMSE | Prediction RMSE relative to exact SVR |
| --- | ---: | ---: |
| Exact RBF | 0.4348 | 0.0000 |
| Nyström | 0.5569 | 0.2091 |
| Random Fourier features | 0.6415 | 0.3647 |

Using every training observation as a Nyström landmark at n = 256 recovers the exact class predictions; the difference in regression predictions rounds to zero at four decimal places. At the largest training size, the exact kernel retains lower prediction error than either approximation.

### Computational scaling

![Training time and storage at increasing sample sizes](Figures/Kernel%20Approximation%20Scaling.png)

A dense double-precision Gram matrix for 4,096 observations occupies 128 MiB, compared with 4 MiB for a training matrix of 128 explicit features. The timing comparison uses one BLAS thread and includes an optimized exact kernel solver and an independent ADMM implementation, so it measures the particular implementations rather than an isolated speedup from the feature maps. The [29 numerical tests](Tests/test_kernel_approximation.py) examine full-rank recovery, kernel agreement, reproducible feature maps and predictions from the linear solvers. Predictive errors describe one simulated sample sequence and a shared penalty selected for the exact kernel.

## Medical benchmark

[Notebook 12](Notebooks/12-%20Medical%20SVM%20And%20SVR%20Benchmark.ipynb) compares 19 classifiers and 12 regressors with simple baselines. The experiments use the independent solvers in `Code/` and the cross-fitted predictions in `Results/`.

### Dermatology nested classification

UCI Dermatology contains 366 observations, 34 clinical and histopathological predictors, and six diagnostic classes. Five stratified outer folds and three stratified inner folds use seed 42. Median imputation, standardization and kernel feature maps are fitted on training observations; macro-F1 selects the inner-fold parameters. All 75 pairwise hard-margin training problems are feasible. The following results use pooled outer-fold predictions.

| Method | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Hard-margin linear OVO | 0.9781 | 0.9768 | 0.9756 |
| C-SVC RBF OVO | 0.9781 | 0.9761 | 0.9756 |
| Nu-SVC RBF OVR | 0.9781 | 0.9755 | 0.9755 |
| LS-SVM linear OVR | 0.9754 | 0.9751 | 0.9738 |
| Nyström SVC OVR | 0.9645 | 0.9618 | 0.9611 |
| Random Fourier SVC OVR | 0.9536 | 0.9446 | 0.9477 |
| Majority class | 0.3060 | 0.1667 | 0.0781 |

![Outer-fold classification performance](Figures/Dermatology%20Classification%20Performance.png)

![Outer-fold confusion matrices for Gaussian C-SVC OVO and Nu-SVC OVR](Figures/Dermatology%20Nested%20Confusion%20Matrices.png)

#### Paired model comparison

The leading classifiers have similar macro-F1 relative to the paired uncertainty intervals.

![Paired macro-F1 differences](Figures/Dermatology%20Paired%20Macro%20F1.png)

#### Probability calibration

The calibration experiment reserves part of each outer training fold for probability estimation. Isotonic calibration reduces log loss from 1.0416 for the raw sigmoid to 0.2300.

![Top-label probability reliability](Figures/Dermatology%20Calibration%20Reliability.png)

![Classwise ROC and precision-recall curves using Platt-calibrated probabilities](Figures/Dermatology%20Calibrated%20ROC%20and%20PR.png)

One-class SVM is evaluated separately by withholding a diagnosis from the reference population.

#### Feature sensitivity

The heatmap shows the mean decrease in macro-F1 across outer folds after permutation of each held-out predictor.

![Held-out permutation sensitivity across classifiers](Figures/Dermatology%20All%20Model%20Permutation.png)

### NHANES grouped regression

Six anthropometric measurements and sex predict measured body weight in kilograms. The 2021-2023 release contains 5,879 eligible adults and 30 masked pseudo-PSU groups. Five outer and three inner group folds share the same training subsets, capped at 256 observations for the matched solver comparison. The target and predictors are standardized using training statistics. Inner-fold MAE selects parameters; errors below use pooled predictions in kilograms.

| Method | MAE (kg) | RMSE (kg) | R² |
| --- | ---: | ---: | ---: |
| Epsilon-SVR polynomial | 2.8325 | 3.7783 | 0.9695 |
| Epsilon-SVR RBF | 2.9707 | 4.5113 | 0.9565 |
| Nyström SVR | 2.9788 | 4.5443 | 0.9559 |
| Weighted RBF SVR | 2.9864 | 4.4913 | 0.9569 |
| Random Fourier SVR | 3.0184 | 4.6039 | 0.9547 |
| Training mean | 16.8585 | 21.6941 | -0.0048 |

![Grouped regression performance](Figures/NHANES%20Regression%20Performance.png)

The polynomial SVR has the smallest pooled MAE among the fitted models.

#### Prediction agreement and residuals

![Regression agreement and residuals](Figures/NHANES%20Regression%20Agreement.png)

#### Paired model comparison

The notebook also reports examination-weighted errors, pseudo-PSU jackknife intervals for paired differences, residual intervals, feature sensitivity and solver diagnostics.

![Paired examination-weighted MAE differences with pseudo-PSU jackknife intervals](Figures/NHANES%20Paired%20MAE.png)

#### Feature sensitivity

Permutation and deletion measure changes in held-out MAE. The marginal response plot shows predicted weight as waist circumference varies across training quantiles. The heatmap extends the permutation comparison across regressors.

![Permutation, deletion and marginal waist-circumference response](Figures/NHANES%20Feature%20Sensitivity.png)

![Held-out permutation sensitivity across regressors](Figures/NHANES%20All%20Model%20Permutation.png)

#### Computational scaling

A separate training-size experiment extends four feature-space models to 4,721 training observations.

![Training-size comparison](Figures/NHANES%20Training%20Size%20and%20Storage.png)

## Running the code

Clone the repository and enter the project directory.

```bash
git clone https://github.com/SamGhanbarzadeh0/Machine-Learning.git
cd "Machine-Learning/01- Support Vector Machines and Regression"
python -m pip install -r ../requirements.txt
python -m pytest Tests -q
jupyter notebook
```

The project contains 345 numerical tests. Run the numbered method notebooks for the worked examples. Notebook 12 uses [classification](Code/medical_classification.py), [regression](Code/medical_regression.py) and [solver diagnostics](Code/medical_diagnostics.py) modules, with five JSON files in `Results/` supplying the default numerical results. Set `RECOMPUTE = True` in its first code cell to repeat model fitting and selection. The notebook writes its twelve main figures to `Figures/`. Timings and numerical residuals depend on the execution environment.

Place the two historical NHANES CSVs listed in the data manifest under `Data/NHANES/` before running Notebook 12. The loader retrieves the Dermatology archive and the official 2021-2023 NHANES examination and demographic files if they are absent. The historical CSVs are not distributed here.

Dataset sources and file names are listed in [Medical Dataset Sources.json](Data/Medical%20Dataset%20Sources.json). The [UCI Dermatology dataset](https://doi.org/10.24432/C5FK5P) is available under CC BY 4.0. The NHANES development CSVs are obtained from [Multidimensional-Data](https://github.com/sudeepkumarhs/Multidimensional-Data); permission to redistribute the derivative CSVs is unclear. The later [body measures](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm) and [demographics](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm) files come from CDC/NCHS.

## Limitations

Dermatology has no independent external cohort, and its paired intervals condition on the fitted models. The open-set experiment uses withheld diagnoses as novelty labels. The revised NHANES analysis is an internal grouped comparison on previously examined 2021-2023 records, with a common training cap; official reconstruction of the 2017-March 2020 development cohort and a new temporal comparison remain pending. Correlated predictors limit the interpretation of feature perturbations, and the residual intervals have no exact coverage guarantee under group dependence.

