# Mathematical formulation and parameter reference

Notation used throughout: $X_i$ features, $T_i\in\{0,\dots,K\}$ the arm ($0$ = control, $K=3$),
$Y_i$ the 12-month contribution margin **before** the intervention cost, $R_i\in\{0,1\}$ redemption,
$c_k$ the cost of arm $k$, $e_k(x)=P(T=k\mid X=x)$.

## A. Conditional average treatment effect (multi-arm uplift)

$$
\tau_k(x)=\mathbb{E}\left[Y_i(k)-Y_i(0)\mid X_i=x\right],\qquad k\in\{1,\dots,K\}
$$

| Symbol | Meaning |
|---|---|
| $\tau_k(x)$ | Incremental 12-month margin of arm $k$ versus control for profile $x$ |
| $Y_i(k)$ | Potential margin under arm $k$: booking fees minus support costs and refunds, **excluding** the incentive itself |
| $Y_i(0)$ | Potential margin with no intervention |
| $X_i\in\mathbb{R}^d$ | Pre-intervention behavioral, transactional and friction features |
| $k$ | Discrete arm index |

The incentive cost is kept out of $Y$ on purpose: the policy (D) and the off-policy estimator (E) subtract it,
so putting it into $Y$ as well would charge it twice.

Identification needs **unconfoundedness** $Y(k)\perp T\mid X$, **overlap** $e_k(x)>0$, and no interference
between users. The synthetic logs satisfy the first two by construction. Real campaign logs may not, and no
estimator here can repair an unrecorded confounder.

## B. Double Machine Learning (Robinson residualization)

$$
Y_i-\hat m(X_i)=\sum_{k=1}^{K}\tau_k(X_i)\left(\mathbb{1}[T_i=k]-\hat e_k(X_i)\right)+\varepsilon_i,
\qquad \mathbb{E}[\varepsilon_i\mid X_i,T_i]=0
$$

**Derivation.** Write $Y=\mu_0(X)+\sum_k\tau_k(X)\mathbb{1}[T=k]+\varepsilon$. Taking $\mathbb{E}[\cdot\mid X]$ gives
$m(X)=\mathbb{E}[Y\mid X]=\mu_0(X)+\sum_k\tau_k(X)e_k(X)$. Subtracting the second line from the first removes
$\mu_0$ and leaves the equation above.

| Symbol | Meaning |
|---|---|
| $\hat m(X)$ | Cross-fitted model of $\mathbb{E}[Y\mid X]$ (XGBoost, trained on CUDA). Note this is the marginal outcome, not the control-only mean |
| $\hat e_k(X)$ | Cross-fitted propensity model (XGBoost classifier, CUDA) |
| $\mathbb{1}[T_i=k]$ | Observed arm indicator |
| $\varepsilon_i$ | Mean-zero error |

The residual moment is *Neyman-orthogonal*: its derivative with respect to errors in $\hat m$ and $\hat e$ is
zero at the truth, so nuisance errors enter only at second order. A generalized random forest
(`CausalForestDML`) solves the residual equation locally around each $x$ and gives asymptotic confidence intervals.

**Interval calibration, measured.** On the synthetic test split the nominal 95% intervals contain the true
$\tau_k(x)$ only about 78 to 87% of the time (`ci_coverage` in `outputs/metrics/cate_accuracy.csv`). The
lower-bound gate in (D) is therefore less strict than its label suggests.

**Challengers.** The X-Learner fits outcome models per arm, imputes individual effects
($D^1=Y-\hat\mu_0(X)$ for treated, $D^0=\hat\mu_k(X)-Y$ for control), regresses each on $X$ and blends the two
with the propensity: $\hat\tau(x)=g(x)\hat\tau_0(x)+(1-g(x))\hat\tau_1(x)$.

## C. DragonNet with targeted regularization (PyTorch, CUDA)

$$
\mathcal{L}(\theta,\epsilon)=\frac1N\sum_{i=1}^{N}\Big[\mathcal{L}_{\text{MSE}}\big(y_i,\hat Q(t_i,x_i;\theta)\big)
+\alpha\,\mathcal{L}_{\text{CE}}\big(t_i,\hat g(x_i;\theta)\big)+\beta\,\mathcal{L}_{\text{TR}}\Big]
$$

$$
\mathcal{L}_{\text{TR}}=\Big(y_i-\tilde Q(t_i,x_i)\Big)^2,\qquad
\tilde Q(k,x)=\hat Q(k,x;\theta)+\frac{\epsilon_k}{\hat g_k(x;\theta)}
$$

| Symbol | Meaning |
|---|---|
| $\hat Q(k,x;\theta)$ | Outcome head for arm $k$ on the shared representation $\Phi(x)$ |
| $\hat g_k(x;\theta)$ | Softmax propensity head on $\Phi(x)$, floored at 0.02 |
| $\epsilon_k$ | Learned perturbation for arm $k$ |
| $\alpha,\beta$ | Weights of the propensity cross-entropy and targeted regularization (`config.yaml`) |

**Why it helps.** At a stationary point in $\epsilon_k$,
$\frac1N\sum_i \frac{\mathbb{1}[t_i=k]}{\hat g_k(x_i)}\big(y_i-\tilde Q(k,x_i)\big)=0$. That is the residual term of
the efficient influence function for arm $k$'s mean outcome, which is what gives the plug-in estimate its doubly
robust, asymptotically efficient behavior. With early stopping and finite training it holds only approximately.
The effect estimate is $\hat\tau_k(x)=\tilde Q(k,x)-\tilde Q(0,x)$. DragonNet gives no confidence interval,
so it is evaluated as a challenger and not used to gate offers.

## D. Margin-capped, budget-constrained policy (Lagrangian)

$$
k^*(x_i)=\arg\max_{k\in\{0,\dots,K\}}\Big[\hat\tau_k(x_i)-(1+\lambda)\,c_k\,\hat r_k(x_i)\Big]
\quad\text{s.t.}\quad\hat\tau_k^{LB}(x_i)>0,\;\;\hat\tau_k(x_i)-c_k\hat r_k(x_i)>\delta
$$

Control ($k=0$) has value $0$ and needs no constraint.

| Symbol | Meaning |
|---|---|
| $k^*(x_i)$ | Assigned arm; $0$ means no intervention |
| $c_k$ | Face or unit cost of arm $k$ |
| $\hat r_k(x_i)\in[0,1]$ | Predicted redemption probability (XGBoost, fitted on rows that received arm $k$) |
| $\hat\tau_k^{LB}(x_i)$ | Lower bound of the forest's 95% interval |
| $\delta$ | Minimum net incremental margin per treated user |
| $\lambda\ge0$ | Shadow price of the budget $\sum_i c_{k^*}\hat r_{k^*}(x_i)\le B$ |

**Why bisection works.** Let $x_\lambda$ maximize $V(x)-\lambda C(x)$, with $V$ total net margin and $C$ total spend.
For $\lambda_1<\lambda_2$, adding the two optimality inequalities gives
$(\lambda_2-\lambda_1)\big(C(x_{\lambda_1})-C(x_{\lambda_2})\big)\ge0$, so spend never rises with $\lambda$.

**How good the answer is.** For any feasible assignment $x$, optimality of $x_\lambda$ gives
$V(x)\le V(x_\lambda)+\lambda\big(B-C(x_\lambda)\big)$. The gap is the unspent budget priced at $\lambda$; a greedy
fill then spends most of that remainder. A test compares the result with an exact integer program.

**Guardrails.** Where destination occupancy exceeds the cap (90%), guest travel credits are blocked.
An arm with a negative effect can never pass $\hat\tau^{LB}>0$.

**Archetypes.** Persuadable: some arm passes both constraints. Sleeping Dog: none does and the smallest
$\hat\tau_k$ is below $-$threshold. Otherwise Always-Taker if predicted $Y(0)$ is at least the training median,
else Lost Cause.

## E. Off-policy evaluation and Qini

$$
\hat V_{IPW}(\pi)=\frac1N\sum_{i=1}^{N}\frac{\mathbb{1}\big(T_i=\pi(X_i)\big)}{\hat e_{T_i}(X_i)}\big(Y_i-c_{T_i}R_i\big),
\qquad \text{Qini}(q)=\left(\frac{Y_T(q)}{N_T(q)}-\frac{Y_C(q)}{N_C(q)}\right)N_T(q)
$$

**Unbiasedness, and its limit.** With the *true* propensity and reward $G=Y-cR$,
$\mathbb{E}\big[\tfrac{\mathbb{1}(T=\pi(X))}{e_T(X)}G\big]=\mathbb{E}\big[\sum_t e_t(X)\tfrac{\mathbb{1}(t=\pi(X))}{e_t(X)}
\mathbb{E}[G(t)\mid X]\big]=\mathbb{E}[G(\pi(X))]$.
With estimated propensities, as here, the estimate is consistent if they are, but not unbiased. The evaluation
therefore also reports:

$$
\hat V_{SNIPS}=\frac{\sum_i w_iG_i}{\sum_i w_i},\qquad
\hat V_{DR}=\frac1N\sum_i\Big[\hat q(X_i,\pi(X_i))+w_i\big(G_i-\hat q(X_i,T_i)\big)\Big],
\qquad w_i=\frac{\mathbb{1}(T_i=\pi(X_i))}{\hat e_{T_i}(X_i)}
$$

$\hat V_{DR}$ is consistent if either $\hat q$ or $\hat e$ is. Because the data are synthetic, the **true** value is
also computed and shown beside the estimates.

| Symbol | Meaning |
|---|---|
| $\hat V(\pi)$ | Estimated net margin per user under policy $\pi$ |
| $\mathbb{1}(T_i=\pi(X_i))$ | 1 when the logged arm matches the policy |
| $\hat e_{T_i}(X_i)$ | Estimated probability of the logged arm, floored at 0.02 |
| $\hat q(x,k)$ | $\hat\mu_0(x)+\hat\tau_k(x)-c_k\hat r_k(x)$ |
| $Y_T(q),Y_C(q),N_T(q),N_C(q)$ | Propensity-weighted outcome sums and group sizes in the top fraction $q$ |

**Reported summaries.** Qini coefficient: area between the Qini curve and the random-targeting line, divided by
the number of treated rows (USD). AUUC: area under $q\mapsto$ uplift$(q)\cdot q$. Top-decile lift: true mean
effect in the highest-scored 10% divided by the overall mean.
