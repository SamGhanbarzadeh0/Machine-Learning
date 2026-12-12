# Support Vector Machines and Regression

Python implementations of linear and kernel support vector machines, one-vs-one and one-vs-rest classification, epsilon-insensitive regression, and one-class novelty detection. The solvers use sequential minimal optimization, fixed-mass pairwise updates, primal splitting, least-squares linear systems, and joint multiclass margin optimization. The medical experiments use UCI Dermatology and NHANES anthropometric data. The medical benchmark compares predictions with scikit-learn under matching model parameters and data partitions.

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
| 10 - Probabilistic SVM | Planned: calibration of decision scores |
| 11 - Scalable SVM and kernel approximation | Planned: Nyström and random Fourier features |
| [12 - Medical benchmark](Notebooks/12-%20Medical%20SVM%20And%20SVR%20Benchmark.ipynb) | Existing classification and regression benchmark; extension follows notebooks 10 and 11 |

The benchmark retains its numerical tables and links to the original PNG and SVG figures in [Figures](Figures/06-%20Dermatology%20And%20NHANES%20Runs/20261211T124115Z-ac0c646d/).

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

## Dermatology classification

The UCI dataset contains 366 observations, 34 clinical and histopathological predictors, and six diagnostic classes. A class-stratified split (seed 20261123) assigns 219, 72 and 75 observations to training, validation and testing. Eight missing values are handled with training-set medians; standardization also uses training statistics. Validation macro-F1 selects between a linear kernel (C = 0.5) and a Gaussian kernel (C = 1, σ = 5). The linear kernel is selected. Development experiments include repeated stratified five-fold CV, nested CV with five outer and three inner folds, and feature ablation.

| Model | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| SVM (OVO) | 94.67% | 93.61% | 0.9373 |
| SVM (OVR) | 94.67% | 93.89% | 0.9371 |
| Majority class | 30.67% | 16.67% | 0.0782 |

Both SVMs correctly classify 71 of 75 test observations (Wilson 95% interval: 87.07% to 97.91%). OVR macro-ROC AUC is 0.9896, and macro-average precision is 0.9731. Pityriasis rosea has the lowest recall (0.70).

![Dermatology confusion matrix](Figures/06-%20Dermatology%20And%20NHANES%20Runs/20261211T124115Z-ac0c646d/06-%20Dermatology%20Confusion%20Counts.png)

## NHANES body-weight regression

The development dataset consists of 8,302 rows from two secondary NHANES anthropometry CSVs whose original survey cycle has not been established. Six body measurements and sex predict measured body weight in kilograms; BMI is excluded because it incorporates weight. The fixed row-level split (seed 20261127) contains 6,641 training and 1,661 test rows. The Gaussian SVR uses C = 10, σ = 4 and ε = 0.05 on the standardized target. Scaling is fitted within the training partition or training fold. Five-fold sex-stratified development CV uses seed 20261129. The fitted models are also evaluated without refitting on 5,879 eligible adults from the August 2021 to August 2023 survey cycle.

| Evaluation | Model | R² | MAE (kg) | RMSE (kg) |
| --- | --- | ---: | ---: | ---: |
| Held-out test | Epsilon-SVR | 0.9719 | 2.67 | 3.56 |
| Held-out test | Ridge | 0.9610 | 3.19 | 4.19 |
| Held-out test | Training mean | -0.0012 | 16.71 | 21.24 |
| Five-fold CV (pooled) | Epsilon-SVR | 0.9739 | 2.66 | 3.62 |
| Five-fold CV (pooled) | Ridge | 0.9625 | 3.22 | 4.34 |
| Temporal evaluation | Epsilon-SVR | 0.9709 | 2.68 | 3.69 |
| Temporal evaluation | Ridge | 0.9601 | 3.25 | 4.32 |

Across the five folds, SVR MAE is 2.6570 ± 0.0331 kg (mean ± SD). The temporal paired difference in MAE (SVR minus ridge) is -0.5707 kg, with a row-bootstrap 95% interval of [-0.6246, -0.5175] kg. The largest absolute error is 16.83 kg on the held-out test and 81.97 kg on the temporal cohort.

![Temporal observed and predicted weight](Figures/06-%20Dermatology%20And%20NHANES%20Runs/20261211T124115Z-ac0c646d/06-%20NHANES%20External%20Observed%20Predicted.png)

## Numerical evaluation

All 34 analytical checks, 123 supplementary fits and five full-development CV folds completed successfully. The primary SVR fit reached a KKT residual of 1.39 × 10⁻⁴ and a relative primal-dual gap of 6.20 × 10⁻⁶. Against scikit-learn 1.6.1, the classifiers agree on 74 of 75 OVO labels and all 75 OVR labels. The SVR predictions differ by an average absolute amount of 5.25 g across the 1,661 test observations.

See the [mathematical notes](Specifications/Mathematical_Notes.md) and [evaluation guide](Specifications/SVM-SVR%20Evaluation%20And%20Figure%20Guide.md) for the formulations and metric definitions.

## Running the code

Clone the repository and enter the project directory.

```bash
git clone https://github.com/SamGhanbarzadeh0/Machine-Learning.git
cd "Machine-Learning/01- Support Vector Machines and Regression"
python -m pip install -r ../requirements.txt
python -m pytest Tests -q
jupyter notebook
```

The 264 numerical tests and notebooks 06 to 09 run with the package versions in the root requirements file (Python 3.13). The saved medical reference comparison used scikit-learn 1.6.1; the medical benchmark has not been rerun with this environment.

Run the available numbered notebooks in order for the worked examples. Notebook 12 loads the algorithm cells from notebooks 01 to 05 directly, so the earlier examples need not be executed before the benchmark. Run the benchmark from the project directory, or set `SVM_SVR_ROOT` to its absolute path. The loader retrieves the datasets on demand. Each execution writes its results and figures to a separate directory; the full CV can resume from completed folds. The saved medical reports describe the December 11, 2026 execution. The benchmark extension is scheduled after notebooks 10 and 11. The saved synthetic outputs in notebooks 06 to 08 represent their original runs; solver diagnostics and timings can vary across environments.

Dataset sources and file names are listed in [Medical Dataset Sources.json](Data/Medical%20Dataset%20Sources.json). The [UCI Dermatology dataset](https://doi.org/10.24432/C5FK5P) is available under CC BY 4.0. The NHANES development CSVs are obtained from [Multidimensional-Data](https://github.com/sudeepkumarhs/Multidimensional-Data); permission to redistribute the derivative CSVs is unclear. The later [body measures](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/BMX_L.htm) and [demographics](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm) files come from CDC/NCHS.

### Limitations

The Dermatology test set is small, and there is no compatible external cohort. The NHANES development data lack participant identifiers, and both datasets were examined during model development, so the held-out estimates are exploratory. Anthropometric measurements are correlated with body weight and with one another, which limits interpretation of individual feature effects. The temporal estimates describe complete cases; the examination-weighted statistics are descriptive, and row-bootstrap intervals do not account for the complex survey design.

