# Mathematical formulation (v0.1)

Sequential review disclosure: the "mathematical research agent" role was carried out by the
same model session. Proofs below are short, standard arguments. Each is labelled with its
status: **[Established]** (textbook result), **[Derived here]** (short proof given) or
**[Conjecture / to test]**.

## 1. Decision requests and answer spaces

A request is $x=(s,q,\mathcal A,\mathcal C)$: observed state or event history $s$, question
$q$, answer space $\mathcal A=\{a_1,\dots,a_K\}$ and constraints $\mathcal C$. Only $x$ is
model-visible (`DecisionRequest`). Targets and metadata are not.

| Task type | Output space | Normalization |
|---|---|---|
| binary | $\Delta^{1}$ | $p_1+p_2=1$ |
| categorical | $\Delta^{K-1}$ | $\sum_k p_k=1$ |
| ordinal | $\Delta^{K-1}$ with ordered support. The cumulative $F_k=\sum_{j\le k}p_j$ is non-decreasing by construction | as categorical |
| multilabel | $[0,1]^L$ (independent marginals $Q_\ell=P(Y_\ell=1\mid x)$) | **none**. $\sum_\ell Q_\ell$ is unconstrained |
| unanswerable / undeterminable | categorical with a distinguished option $u$ ("cannot be determined") | as categorical |

Normalizing multilabel marginals onto a simplex is a category error. The schema validator
rejects normalization checks for `multilabel` and enforces them for the others.

**The "cannot be determined" outcome is a label, not epistemic uncertainty.** In APEX-T, $u$
is correct exactly when the formal semantics (§3) yields UNKNOWN, CONFLICT or INDETERMINATE.
The target is then one-hot on $u$. A model that is *uncertain* between two values should
spread mass over those values, not move it to $u$. These are different quantities, and
conflating them would make selective prediction (abstention) indistinguishable from
predicting $u$. We therefore report both (a) accuracy including $u$ as an ordinary class and
(b) risk-coverage curves, where abstention is a separate act.

## 2. Decision-theoretic objective

For a loss $L(a,y)$, the Bayes act is $a^\star(x)=\arg\min_a \mathbb E_{Y\mid x}L(a,Y)$
**[Established]**. Under 0-1 loss this is the posterior mode, so accuracy is optimal only for
symmetric costs.

**Counterexample (accuracy is not utility) [Derived here].** Take two classes with
$P(Y=1\mid x)=0.3$, cost 10 for a false negative and 1 for a false positive. The mode predicts
0, with expected cost $0.3\cdot10=3$. Predicting 1 costs $0.7\cdot1=0.7$. The accuracy-optimal
act is cost-suboptimal by a factor of more than 4. Our evaluation therefore reports
probabilities, so that downstream cost-sensitive decisions can be computed. Accuracy is the
H1 endpoint only because APEX-T questions have symmetric costs by design.

**Abstention (Chow-type rule) [Established].** With abstention cost $c\in(0,1)$ under 0-1
loss, it is optimal to abstain iff $\max_k p_k < 1-c$. This holds only if $p$ is calibrated.
That is the formal link between calibration and selective prediction, and why AURC is
reported next to NLL and Brier.

## 3. Temporal-state semantics (APEX-T v0.1)

Time is $\mathbb Z$ (minutes). A program is a finite event set $E$ and a query $(u,k,t_q)$.

* $\textsf{Set}(e)=(u_e,k_e,v_e,\tau_e,\alpha_e,\bar\tau_e,c_e)$: value $v_e$ for key
  $(u_e,k_e)$ from effective time $\tau_e$, with authority $\alpha_e\in\mathbb N$, optional
  expiry $\bar\tau_e>\tau_e$ (half-open validity $[\tau_e,\bar\tau_e)$), and optional
  condition $c_e=(u',k',v')$.
* $\textsf{Cancel}(c)=(\text{target},\tau_c)$: the target assertion is void on $[\tau_c,\infty)$.
  This is **not retroactive**.
* Ingestion (listing) order has **no semantic effect**. Event time, effective time and
  ingestion time are kept distinct. v0.1 uses effective time only, plus ingestion order as a
  presentation variable. A separate event time (when something happened) vs effective time
  (when it takes effect) is not modelled in v0.1.

**Active set.** $A(u,k,t)=\{e:\ (u_e,k_e)=(u,k),\ \tau_e\le t,\ t<\bar\tau_e,\ \nexists c:
c\to e,\ \tau_c\le t\}$. The strict variant $A^-(u,k,t)$ describes the instant just before
$t$: it uses $\tau_e<t$, $t\le\bar\tau_e$ and $\tau_c<t$.

**Applicability** is three-valued: $\mathrm{app}(e)=\top$ if $c_e=\varnothing$, otherwise it
compares $\mathrm{val}^-(u',k',\tau_e)$ with $v'$. The result is $\top$ if equal, $\bot$ if it
is a different concrete value, and $?$ if the value is a status.

**Resolution.** Order $A$ by the precedence key $(\tau_e,\alpha_e)$ lexicographically and
inspect groups $G_1\succ G_2\succ\dots$. Discard $\bot$ members. The first non-empty group $G$
decides:

$$\mathrm{val}(u,k,t)=\begin{cases}\textsf{INDETERMINATE}&\exists e\in G:\mathrm{app}(e)=?\\ v&\{v_e:e\in G\}=\{v\}\\ \textsf{CONFLICT}&|\{v_e:e\in G\}|>1\\ \textsf{UNKNOWN}&\text{no non-empty group}\end{cases}$$

**Well-foundedness [Derived here].** $\mathrm{val}$ at time $t$ depends only on
$\mathrm{val}^-$ at times $\tau_e\le t$, through conditions evaluated strictly before
$\tau_e$. Recursion follows a strictly decreasing sequence of times bounded below by
$\min_e\tau_e$, so it terminates and the definition is unique. There are no cyclic
dependencies, even with mutually conditioned keys.

**State classes** for a query:
*fully determined*: a concrete value;
*partially observed*: UNKNOWN (no applicable assertion);
*contradictory*: CONFLICT (equal precedence, different values);
*ambiguous / unresolvable*: INDETERMINATE (the winner depends on an undeterminable condition).
In v0.1 these three statuses share a single answer $u$. Distinguishing them is a v0.2 option
(a multi-outcome answer space) and would test whether models know *why* something is
undeterminable.

**Two independent implementations** exist: the recursive declarative engine and the
operational chronological replay. They agree on 3,000 Hypothesis-generated programs. That is
evidence, not proof, of label correctness. A mechanized proof (e.g. in Lean) of their
equivalence is possible and listed as optional.

**Belief-state extension (not in v0.1).** With noisy observations $o_{1:t}$, replace the
deterministic update $S_t=\mathcal U(S_{t-1},e_t)$ with
$b_t(S)\propto P(o_t\mid S)\sum_{S'}P(S\mid S',e_t)\,b_{t-1}(S')$. The deterministic engine is
the degenerate case of a point-mass likelihood and transition. Where source reliability is
probabilistic (authority as likelihood rather than lexicographic tie-break), CONFLICT becomes
a posterior distribution, and soft targets become justified *only* under an explicitly
specified generative model. v0.1 deliberately keeps hard, deterministic labels.

## 4. Probabilistic objectives

Let $p=\mathrm{softmax}(z)$, $y$ one-hot, $J=\partial p/\partial z=\mathrm{diag}(p)-pp^\top$.

* $\mathcal L_{\rm NLL}=-\log p_y$, with $\nabla_z=p-y$.
* $\mathcal L_{\rm Brier}=\|p-y\|_2^2$, with $\nabla_z=2J(p-y)$.

**Propriety [Established].** Both are strictly proper: the expected score under $Y\sim q$ is
uniquely minimized at $p=q$.

**Combination [Derived here].** For $\lambda_1,\lambda_2>0$,
$\lambda_1\mathcal L_{\rm NLL}+\lambda_2\mathcal L_{\rm Brier}$ is strictly proper. Each term's
expected score is uniquely minimized at $q$, so their positive combination is too. Hence
**adding Brier does not change the population optimum**. It changes only finite-sample
behaviour and optimization dynamics. Any benefit claim must be empirical (ablation E101), and
"Brier improves calibration" cannot be argued from the objective alone.

**Gradient behaviour [Derived here].** If the model is confidently wrong ($p_y\to0$, $p_j\to1$
for some $j\ne y$), then $J\to0$, so $\|\nabla_z\mathcal L_{\rm Brier}\|\to0$, while
$\nabla_z\mathcal L_{\rm NLL}\to e_j-e_y$, which has norm $\sqrt2$. Brier therefore barely
corrects saturated errors. It is bounded (at most 2), so it is robust to label noise but slow
on hard examples. NLL is unbounded and sensitive to label noise. **Prediction to test:** on
APEX-T, where labels are deterministic and exact, Brier-heavy objectives should underperform
NLL on the hard families, and the combination should behave like NLL with damped outliers.

**Gradient interference.** $(p-y)^\top J(p-y)=\mathrm{Var}_{k\sim p}[(p-y)_k]\ge0$, because
$J$ is the covariance matrix of a one-hot draw from $p$. For interior $p\ne y$ the variance is
strictly positive: $p-y$ sums to zero, so it cannot be constant unless it is zero. The NLL and
Brier logit gradients therefore always have positive inner product. The two
terms therefore never point in conflicting directions at the logit level. Interference can
arise only through shared parameters across examples, which must be measured.

## 5. Coherence penalties: when they are vacuous, harmful or useful

* **Complement.** $\mathcal L_{\rm comp}=(P(A)+P(\neg A)-1)^2$ is **identically zero by
  construction** when $P(A)$ and $P(\neg A)$ are read from one softmax over $\{A,\neg A\}$.
  It is informative only when $A$ and $\neg A$ are posed as *separate requests* (e.g. two
  binary questions), where the model's two outputs are not tied together.
* **Entailment.** $\mathcal L_{\rm entail}=\max(0,P(A)-P(B))^2$ for $A\Rightarrow B$.
  *If the entailment is valid in every world, the true conditional distribution satisfies it,
  so the penalty is zero at the population optimum and does not move it* **[Derived here]**.
  Its only effect is in finite samples or misspecified models. It acts as a regularizer, so it
  needs empirical justification.
  *If the assumed entailment is invalid* (it holds only "usually"), then with true
  $q_A>q_B$, minimizing $\mathbb E[\mathcal L_{\rm NLL}]+\lambda\mathcal L_{\rm entail}$ gives
  $p_A<q_A$ and $p_B>q_B$. That biases both predictions and worsens NLL. **Counterexample:**
  $q_A=0.6$, $q_B=0.4$, and a large $\lambda$ forces $p_A=p_B$. The expected log-loss increase
  is strictly positive.
* **Coherence without informativeness.** The uniform predictor satisfies complement (for
  2-way splits), permutation equivariance and equivalence consistency perfectly. Feng 2026
  reports a uniform reference outranking every evaluated model on JevBench coherence.
  **Coherence must never be reported without accuracy and proper scores.**
* **Permutation equivariance** can be *enforced by construction* (score options
  independently with shared parameters and a symmetric normalizer). It is then an identity,
  not a learned property, and should not be claimed as an empirical result. Letter-logit
  readouts (B4) are *not* equivariant, so their equivariance is an empirical question (E004).

## 6. Adaptive computation

Weighted: $\min_{\theta,\pi}\mathbb E[\ell(p_{\theta,\pi}(x),y)+\lambda C_\pi(x)]$.
Constrained: $\min\mathbb E[\ell]$ subject to $\mathbb E[C_\pi]\le B$.

**Relationship [Established, Lagrangian duality].** With deterministic routers, the
achievable (risk, cost) set may be non-convex. Weighted objectives then recover only points
on its lower convex hull, and some budget levels $B$ are unreachable by any $\lambda$. If
randomized routing is allowed, the achievable set is convex, and for every $B$ there is a
$\lambda$ whose weighted solution, mixed randomly between two policies, solves the
constrained problem. We therefore evaluate routers on a **budget grid**, using randomization
where necessary, and report the Pareto frontier. A single $\lambda$ is not enough.

**Optimal two-level router [Derived here].** With a fast model $f$ and a slow model $g$, the
benefit is $\Delta(x)=\mathbb E[\ell_f-\ell_g\mid x]$ and the extra cost is
$c=C_g-C_f>0$. The weighted optimum escalates iff $\Delta(x)>\lambda c$. A confidence router
(escalate iff $\max_k p^f_k<\theta$) is optimal **only if** $\Delta(x)$ is a decreasing
function of fast-model confidence. *Counterexample:* inputs on which $f$ is uncertain but $g$
is no better ($\Delta=0$) make a confidence router waste budget. CLAUDE.md therefore requires
benefit estimation. The oracle router (escalate iff $\ell_f>\ell_g$ on the instance) gives the
upper bound used in H3.

## 7. Identities by construction vs learned properties

| Property | By construction (do not claim empirically) | Must be measured |
|---|---|---|
| Simplex membership of categorical outputs | softmax heads; validator | n/a |
| Complement coherence within one softmax | yes | across separate requests: yes |
| Permutation equivariance | symmetric option scorers | letter-logit readouts, Jev |
| Ordinal CDF monotonicity | yes, for categorical-over-levels | n/a |
| Label correctness (APEX-T) | two engines agree (tested, not proven) | — |
| Calibration | never | always (NLL, Brier, ECE, reliability) |
| Entailment coherence | never, unless outputs are derived from one joint | yes |
| Benefit of Brier / coherence terms | never (population optimum unchanged) | ablations E101 |

## 8. Proposed falsification tests

1. **Propriety check:** a numeric test that the expected Brier under random $q$ is minimized
   at $q$ (implemented: `tests/evaluation/test_metrics.py`).
2. **Temperature recovery:** a temperature scaler recovers a planted $T$ within 5%
   (implemented).
3. **Entailment-penalty harm:** synthetic experiment with an invalid entailment, $\lambda$
   sweep, measuring NLL degradation (planned E101b).
4. **Router counterexample:** construct a dev subset where fast-model confidence and
   $\Delta(x)$ are anti-correlated. Prediction: entropy routing loses to learned-benefit
   routing at matched budget (planned E102).
