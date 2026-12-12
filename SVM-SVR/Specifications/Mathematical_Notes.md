# Mathematical Notes

## Geometry of a linear decision boundary

Let $f(x)=w^\top x+b$. The normal vector is $w$. For $w\ne0$, a point $x$ has signed Euclidean distance $f(x)/\lVert w\rVert$ from the decision hyperplane. The canonical SVM scaling fixes the supporting planes at $f(x)=+1$ and $f(x)=-1$; their separation is $2/\lVert w\rVert$.

## Hard and soft margins

For linearly separable observations, hard-margin classification minimizes $\frac12\lVert w\rVert^2$ subject to $y_i(w^\top x_i+b)\ge1$. Allowing slack variables gives

$$
\min_{w,b,\xi}\ \frac12\lVert w\rVert^2+C\sum_i\xi_i,
\qquad y_i(w^\top x_i+b)\ge1-\xi_i,
\quad\xi_i\ge0.
$$

Here $C>0$ controls the penalty for margin violations. At the optimum, $\xi_i=\max(0,1-y_i f(x_i))$.

Introducing multipliers $\alpha_i$ for the margin constraints and eliminating primal variables gives

$$
\max_{\alpha}\ \mathbf{1}^\top\alpha-\frac12\sum_{ij}\alpha_i\alpha_j y_i y_j K(x_i,x_j),
\quad\sum_i\alpha_i y_i=0,\quad0\le\alpha_i\le C.
$$

The equality follows from stationarity with respect to $b$. The box constraint follows from stationarity with respect to $\xi_i$ and nonnegativity of the slack multipliers. For interior dual coefficients, $0<\alpha_i<C$, complementary slackness gives $y_i f(x_i)=1$.

## Two-variable updates

Sequential minimal optimization changes two multipliers while maintaining $\sum_i\alpha_i y_i=0$. With $i\ne j$, the update satisfies

$$
\alpha_i^{\mathrm{new}}=\alpha_i^{\mathrm{old}}
+y_i y_j(\alpha_j^{\mathrm{old}}-\alpha_j^{\mathrm{new}}).
$$

The feasible interval for $\alpha_j^{\mathrm{new}}$ depends on the two labels and the box bounds. The code clips the one-dimensional optimum to this interval and updates cached decision scores. The kernel matrix is constructed once per fit.

## Kernels and explicit feature maps

The linear kernel is $K(x,z)=x^\top z$. The polynomial kernel is $K(x,z)=(1+x^\top z)^d$. The Gaussian kernel is

$$
K(x,z)=\exp\!\left[-\frac{\lVert x-z\rVert^2}{2\sigma^2}\right].
$$

For $d=2$, the homogeneous polynomial $(x^\top z)^2$ corresponds to the explicit map $\phi(x)=(x_1^2,\sqrt2 x_1x_2,x_2^2)$. That map differs from the inhomogeneous kernel $(1+x^\top z)^2$, which also contains constant and linear terms.

## Multiclass decisions

One-vs-one (OVO) fits $k(k-1)/2$ binary classifiers for $k$ classes. Every classifier votes for one class. The implementation uses signed decision scores to resolve tied vote totals. One-vs-rest (OVR) trains $k$ binary classifiers, each against the other classes, and selects the highest score. Signed scores from independently trained OVR models are not probabilities.

## Epsilon-insensitive regression

The primal regression problem minimizes

$$
\frac12\lVert w\rVert^2+C\sum_i(\xi_i+\xi_i^*)
$$

subject to $y_i-f(x_i)\le\epsilon+\xi_i$, $f(x_i)-y_i\le\epsilon+\xi_i^*$, and $\xi_i,\xi_i^*\ge0$. The dual is

$$
\min_{\alpha,\alpha^*}\ \frac12(\alpha-\alpha^*)^\top K(\alpha-\alpha^*)
+\epsilon\mathbf{1}^\top(\alpha+\alpha^*)-y^\top(\alpha-\alpha^*)
$$

with $\sum_i(\alpha_i-\alpha_i^*)=0$ and $0\le\alpha_i,\alpha_i^*\le C$. For positive observation weights $q_i$, the weighted formulation replaces each upper bound by $C_i=Cq_i$. Predictions are

$$
\hat y(x)=\sum_i(\alpha_i-\alpha_i^*)K(x_i,x)+b.
$$

The regression solver uses pairwise updates on the $2n$ dual coefficients, preserving the equality constraint throughout. KKT conditions on free multipliers determine $b$ when available.
