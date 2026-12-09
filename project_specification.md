# Project 2: Off-Policy Log-Variance RL for Post-Training of Schrödinger Bridge Models (D2E-TSBM)

- **Supervisor:** Sergei Kholkin (`@kholkinsd`)
- **Scope:** Replace Adjoint Matching and Corrector Matching in Tilted Schrödinger Bridge Matching (TSBM) with a Data-to-Energy (D2E) alternating forward–backward IPF scheme—using source-conditional Log-Variance (`cLV`) / Trajectory Balance (`cTB`) for the forward controller and maximum-likelihood reversal for the backward process—and benchmark against TSBM and standard RL baselines on low-dimensional toy problems, MNIST, and (optionally) CelebA.

---

## 0. Unified Schrödinger Bridge Dynamics & Tilted SB Post-Training

Let $p_0$ (source) and $p_1$ (target) be two data distributions on $\mathbb{R}^d$, $\mathbb{W}$ a reference diffusion process $dX_t = f_t(X_t)\,dt + \sigma_t\,dW_t$ (typically Brownian motion $f_t \equiv 0$, $\bar{\sigma}^2 = \int_0^1 \sigma_t^2\,dt$, so $\mathbb{W}_{1|0}(x_1 \mid x_0) = \mathcal{N}(x_1;\, x_0, \bar{\sigma}^2 I)$), and $\mathbb{P}^{\text{ref}}$ a **pretrained Schrödinger Bridge (SB)** between $p_0$ and $p_1$:
$$\mathbb{P}^{\text{ref}} = \arg\min_{\mathbb{Q}:\, \mathbb{Q}_0 = p_0,\, \mathbb{Q}_1 = p_1} \mathrm{KL}(\mathbb{Q} \parallel \mathbb{W})$$

Represent $\mathbb{P}^{\text{ref}}$ by its coupled forward and reverse-time factorizations:
$$p_0(x_0)\,\vec{p}_{\text{ref}}(\tau \mid x_0) \;=\; \mathbb{P}^{\text{ref}}(\tau) \;=\; p_1(x_1)\,\overleftarrow{p}_{\text{ref}}(\tau \mid x_1)$$
with forward SDE initialized at $X_0 \sim p_0$ (inducing $X_1 \sim p_1$ and coupling $\mathbb{P}^{\text{ref}}_{0,1}(x_0, x_1) = \psi_0(x_0)\,\mathbb{W}_{1|0}(x_1 \mid x_0)\,\varphi_1(x_1)$):
$$dX_t = b_{\text{ref}}(X_t, t)\,dt + \sigma_t\,dW_t, \qquad X_0 \sim p_0, \qquad X_1 \sim p_1$$

**Controlled Forward SDE & Path-Space KL (Girsanov):**
For a learnable controller $u_\theta(x, t)$ initialized at the **same** source distribution $p_0$:
$$dX_t^\theta = \big(b_{\text{ref}}(X_t^\theta, t) + \sigma_t u_\theta(X_t^\theta, t)\big)\,dt + \sigma_t\,dW_t, \qquad X_0^\theta \sim p_0, \qquad \mathrm{KL}(\mathbb{P}^\theta \parallel \mathbb{P}^{\text{ref}}) = \frac{1}{2}\mathbb{E}_{\mathbb{P}^\theta}\!\left[\int_0^1 \|u_\theta(X_t, t)\|_2^2\,dt\right]$$

**Reward-Tilted Target & Tilted Schrödinger Bridge Problem:**
Given a reward function $r: \mathbb{R}^d \to \mathbb{R}$ and temperature / KL weight $\beta > 0$ (recovering $p_1^r \propto p_1 e^r$ at $\beta = 1$), define the reward-tilted target marginal:
$$p_1^r(x_1) \triangleq \frac{1}{Z_r}\,p_1(x_1)\exp\!\left(\frac{1}{\beta} r(x_1)\right), \qquad Z_r = \int p_1(x_1)\exp\!\left(\frac{1}{\beta} r(x_1)\right) dx_1$$

The **Tilted Schrödinger Bridge (TSB)** post-training objective seeks the minimum-KL bridge from the *preserved* source $p_0$ to the *tilted* target $p_1^r$:
$$\mathbb{P}^* = \arg\min_{\substack{\mathbb{Q} \\ \mathbb{Q}_0 = p_0,\; \mathbb{Q}_1 = p_1^r}} \mathrm{KL}(\mathbb{Q} \parallel \mathbb{P}^{\text{ref}}) \;=\; \arg\min_{\substack{\mathbb{Q} \\ \mathbb{Q}_0 = p_0,\; \mathbb{Q}_1 = p_1^r}} \mathrm{KL}(\mathbb{Q} \parallel \mathbb{W})$$
*(The second equality holds because $\frac{d\mathbb{P}^{\text{ref}}}{d\mathbb{W}}(X) = \psi_0(X_0)\varphi_1(X_1)$, whose log-expectations depend only on the fixed marginals $p_0$ and $p_1^r$. Crucially, working relative to $\mathbb{P}^{\text{ref}}$ avoids requiring explicit knowledge of $\log p_1(x_1)$.)*

### Why Naive Diffusion RL Fine-Tuning Fails on Schrödinger Bridges

Applying standard source-fixed SOC / diffusion RL directly to $\mathbb{P}^{\text{ref}}$:
$$\mathbb{Q}^{\text{naive}} = \arg\min_{\mathbb{Q}:\, \mathbb{Q}_0 = p_0}\left\{\mathrm{KL}(\mathbb{Q} \parallel \mathbb{P}^{\text{ref}}) - \frac{1}{\beta}\,\mathbb{E}_{\mathbb{Q}_1}[r(X_1)]\right\}$$
yields the conditional tilting $\frac{d\mathbb{Q}^{\text{naive}}_{\cdot|0}}{d\mathbb{P}^{\text{ref}}_{\cdot|0}}(\tau \mid x_0) = \frac{1}{Z_0(x_0)}\exp\!\big(\frac{1}{\beta} r(X_1)\big)$, where $Z_0(x_0) \triangleq \mathbb{E}_{\mathbb{P}^{\text{ref}}_{1|0}(\cdot \mid x_0)}[\exp(\frac{1}{\beta} r(X_1))]$. Marginalizing over $x_0 \sim p_0$ via Bayes' rule gives:
$$\mathbb{Q}^{\text{naive}}_1(x_1) \;=\; p_1(x_1)\exp\!\left(\frac{1}{\beta} r(x_1)\right)\,\underbrace{\mathbb{E}_{X_0 \sim \mathbb{P}^{\text{ref}}_{0|1}(\cdot \mid x_1)}\!\left[\frac{1}{Z_0(X_0)}\right]}_{\neq\,\text{const unless } X_0 \perp\!\!\!\perp X_1 \text{ under } \mathbb{P}^{\text{ref}}} \;\neq\; p_1^r(x_1)$$

- **Memoryless diffusion ($X_0 \perp\!\!\!\perp X_1$):** $Z_0(x_0) \equiv Z_r$ is constant in $x_0$, so $\mathbb{Q}^{\text{naive}}_1 = p_1^r$ exactly.
- **Schrödinger Bridge ($X_0 \not\!\perp\!\!\!\perp X_1$):**
  - *Unconditional tilting* $\frac{d\mathbb{Q}}{d\mathbb{P}^{\text{ref}}} \propto e^{r(X_1)/\beta}$ hits $\mathbb{Q}_1 = p_1^r$, but **corrupts the source**: $\mathbb{Q}_0(x_0) \propto p_0(x_0)\,Z_0(x_0) \neq p_0(x_0)$.
  - *Naive source-fixed RL* preserves $\mathbb{Q}_0 = p_0$, but **biases the target** away from $p_1^r$ by the coupling factor $\mathbb{E}_{\mathbb{P}^{\text{ref}}_{0|1}(\cdot \mid x_1)}[Z_0(X_0)^{-1}]$.

---

## 1. TSBM Baseline: Alternating IPF via Adjoint Matching & Corrector Matching

Define the unconditional reward-tilted reference $\frac{d\mathbb{P}^r}{d\mathbb{P}^{\text{ref}}}(\tau) = \frac{1}{Z_r}\exp\!\big(\frac{1}{\beta} r(X_1)\big)$ (which satisfies $\mathbb{P}^r_1 = p_1^r$ and $\mathbb{P}^r_{\cdot|1} = \mathbb{P}^{\text{ref}}_{\cdot|1}$). Minimizing $\mathrm{KL}(\mathbb{Q} \parallel \mathbb{P}^r)$ over $\{\mathbb{Q}_0 = p_0,\, \mathbb{Q}_1 = p_1^r\}$ via **Iterative Proportional Fitting (IPF)** initialized at $\mathbb{Q}^{(0)} = \mathbb{P}^r$ yields alternating half-bridge projections for $k = 1, 2, \dots$:

1. **Forward / Source-Fixed Projection:**
   $$\mathbb{P}^{(k)} = \arg\min_{\mathbb{P}':\, \mathbb{P}'_0 = p_0} \mathrm{KL}\big(\mathbb{P}' \parallel \mathbb{Q}^{(k-1)}\big) \;\implies\; \mathbb{P}^{(k)}_{\cdot|0}(\tau \mid x_0) = \mathbb{Q}^{(k-1)}_{\cdot|0}(\tau \mid x_0)$$
2. **Backward / Target-Fixed Projection:**
   $$\mathbb{Q}^{(k)} = \arg\min_{\mathbb{Q}':\, \mathbb{Q}'_1 = p_1^r} \mathrm{KL}\big(\mathbb{Q}' \parallel \mathbb{P}^{(k)}\big) \;\implies\; \mathbb{Q}^{(k)}(\tau) = p_1^r(X_1)\,\mathbb{P}^{(k)}_{\cdot|1}(\tau \mid X_1)$$

Under mild regularity, $\mathbb{P}^{(k)}, \mathbb{Q}^{(k)} \to \mathbb{P}^*$ geometrically in KL. Both **TSBM** (Section 1.1) and **D2E-TSBM** (Sections 2–3) are practical neural solvers for this exact same alternating IPF loop.

### 1.1 TSBM Practical Algorithm (Adjoint Matching + Vector Corrector Matching)

Writing the cumulative terminal adjustment as $c^{(k)}(x_1) \triangleq c^{(k-1)}(x_1) + \log \frac{p_1^r(x_1)}{\mathbb{P}^{(k)}_1(x_1)}$ ($c^{(0)} \equiv 0$), Step 1 becomes the source-fixed SOC problem $\min_{\mathbb{P}'_0 = p_0}\{\mathrm{KL}(\mathbb{P}' \parallel \mathbb{P}^{\text{ref}}) - \mathbb{E}_{\mathbb{P}'_1}[\frac{1}{\beta}r(X_1) + c^{(k-1)}(X_1)]\}$. Applying Tweedie's identity to $\mathbb{P}^{\text{ref}}$ and $\mathbb{P}^{(k)}$ cancels the unknown $\nabla_{x_1}\log \varphi_1(x_1)$ and yields the exact **corrector gradient identity** (generalizing ASBS to pretrained bridges):
$$\nabla_{x_1} c^{(k)}(x_1) \;=\; \underbrace{\mathbb{E}_{X_0 \sim \mathbb{P}^{\text{ref}}_{0|1}(\cdot \mid x_1)}\!\Big[\nabla_{x_1}\log \mathbb{W}_{1|0}(x_1 \mid X_0)\Big]}_{h_{\text{ref}}(x_1)\;\text{(pre-fitted once)}} \;-\; \underbrace{\mathbb{E}_{X_0 \sim \mathbb{P}^{(k)}_{0|1}(\cdot \mid x_1)}\!\Big[\nabla_{x_1}\log \mathbb{W}_{1|0}(x_1 \mid X_0)\Big]}_{h^{(k)}(x_1)\;\text{(updated each outer step)}}$$
*(For Brownian motion $\mathbb{W}_{1|0} = \mathcal{N}(x_0, \bar{\sigma}^2 I)$, $\nabla_{x_1} c^{(k)}(x_1) = \frac{1}{\bar{\sigma}^2}\big(\mathbb{E}_{\mathbb{P}^{\text{ref}}}[X_0 \mid x_1] - \mathbb{E}_{\mathbb{P}^{(k)}}[X_0 \mid x_1]\big)$.)*

TSBM alternates two MSE regression steps:
1. **Controller Step — Lean Adjoint Matching (AM)** *(1st-order, on-policy)*:
   Roll out $\{X_t\} \sim \mathbb{P}^{\bar{\theta}}$ ($\bar{\theta} = \mathrm{sg}[\theta]$), integrate the backward **lean adjoint ODE**:
   $$\frac{d\tilde{a}_t}{dt} = -\big(\nabla_x b_{\text{ref}}(X_t, t)\big)^\top \tilde{a}_t, \qquad \tilde{a}_1 = -\left(\frac{1}{\beta}\nabla_{x_1} r(X_1) + h_{\text{ref}}(X_1) - h_{\phi^{(k-1)}}(X_1)\right)$$
   and minimize:
   $$\mathcal{L}_{\mathrm{AM}}(\theta) = \mathbb{E}_{\{X_t\} \sim \mathbb{P}^{\bar{\theta}}}\!\left[\int_0^1 \left\|u_\theta(X_t, t) + \sigma_t \tilde{a}_t\right\|_2^2 dt\right]$$
2. **Corrector Step — Vector Corrector Matching (CM)** *(MSE regression on $(X_0, X_1) \sim \mathbb{P}^{\theta^{(k)}}_{0,1}$)*:
   $$\mathcal{L}_{\mathrm{CM}}(\phi) = \mathbb{E}_{(X_0, X_1) \sim \mathbb{P}^{\theta^{(k)}}_{0,1}}\!\left[\left\|h_\phi(X_1) - \nabla_{x_1}\log \mathbb{W}_{1|0}(X_1 \mid X_0)\right\|_2^2\right]$$
   *(with $h_{\text{ref}}$ fitted once via the same MSE loss on $(X_0, X_1) \sim \mathbb{P}^{\text{ref}}_{0,1}$).*

*(Additional baseline — **DRaFT-$K$**: directly backpropagates $-\mathbb{E}[\frac{1}{\beta}r(X_1^\theta)] + \frac{1}{2}\mathbb{E}\int_0^1 \|u_\theta\|^2 dt$ through the last $K$ sampling steps; suffers from truncation bias for small $K$, high memory for large $K$, and requires differentiable $r$.)*

### 1.2 Bottlenecks of Adjoint Matching in TSBM
- **Expensive backward adjoint integration:** Requires vector–Jacobian products $\big(\nabla_x b_{\text{ref}}(X_t, t)\big)^\top \tilde{a}_t$ through the pretrained drift network at every discretization step $t_N \to t_0$.
- **Strictly on-policy & prone to mode collapse:** Trajectories must come from $\mathbb{P}^{\bar{\theta}}$; low-probability modes receive no gradient signal, mirroring mode-seeking reverse-KL collapse on multimodal rewards.
- **Requires differentiable rewards:** Breaks when $r(x_1)$ is black-box or non-differentiable.

---

## 2. D2E-TSBM Forward Step: Conditional Log-Variance (`cLV`) & Trajectory Balance (`cTB`)

Instead of collapsing the backward projection into a terminal corrector potential, **D2E-TSBM** directly parameterizes the reverse-time process $\overleftarrow{p}_\varphi(\tau \mid x_1)$ (initialized at $\overleftarrow{p}_{\varphi^{(0)}} = \overleftarrow{p}_{\text{ref}}$) so that $\mathbb{Q}^{(k-1)}(\tau) = p_1^r(x_1)\,\overleftarrow{p}_\varphi(\tau \mid x_1)$.

Using the pretrained SB time-reversal identity $p_1(x_1) = p_0(x_0)\,\frac{\vec{p}_{\text{ref}}(\tau \mid x_0)}{\overleftarrow{p}_{\text{ref}}(\tau \mid x_1)}$ eliminates the unknown target density $p_1(x_1)$ exactly:
$$\log \frac{p_0(x_0)\,\vec{p}_\theta(\tau \mid x_0)}{\mathbb{Q}^{(k-1)}(\tau)} \;=\; \underbrace{\log \frac{\vec{p}_\theta(\tau \mid x_0)}{\vec{p}_{\text{ref}}(\tau \mid x_0)} \;+\; \log \frac{\overleftarrow{p}_{\text{ref}}(\tau \mid x_1)}{\overleftarrow{p}_\varphi(\tau \mid x_1)} \;-\; \frac{1}{\beta} r(x_1)}_{\triangleq\;\Delta_\theta(\tau;\,\varphi)} \;+\; \log Z_r$$

**Exact Optimality Characterization:**
At outer iteration $k$, the forward model solves Step 1 ($\vec{p}_\theta(\cdot \mid x_0) = \mathbb{Q}^{(k-1)}_{\cdot|0}(\cdot \mid x_0)$) **if and only if** for $p_0$-a.e. $x_0$, the pathwise discrepancy $\Delta_\theta(\tau;\, \varphi)$ is **independent of the path realization $\tau$ given $x_0$**:
$$\Delta_\theta(\tau;\, \varphi) \;=\; -\log \widetilde{Z}_\varphi(x_0) \quad \text{a.s.}, \qquad \widetilde{Z}_\varphi(x_0) \triangleq \mathbb{E}_{\tau \sim \vec{p}_{\text{ref}}(\cdot \mid x_0)}\!\left[\frac{\overleftarrow{p}_\varphi(\tau \mid x_1)}{\overleftarrow{p}_{\text{ref}}(\tau \mid x_1)}\exp\!\left(\frac{1}{\beta} r(x_1)\right)\right]$$
*(At $k = 1$, $\overleftarrow{p}_{\varphi^{(0)}} = \overleftarrow{p}_{\text{ref}}$, so the backward ratio vanishes and $\Delta_\theta(\tau; \varphi^{(0)}) = \log \frac{\vec{p}_\theta(\tau \mid x_0)}{\vec{p}_{\text{ref}}(\tau \mid x_0)} - \frac{1}{\beta} r(x_1)$.)*

### 2.1 Pathwise Log-Probability Ratios (Discrete & Continuous Time)

Let trajectories $\tau = (x_0, x_1, \dots, x_N)$ on grid $0 = t_0 < t_1 < \dots < t_N = 1$ ($\Delta t_n = t_{n+1} - t_n$) be sampled from an **arbitrary full-support off-policy behavior process** $\mathbb{P}^w_{\cdot|0}(\cdot \mid x_0)$:

- **Discrete-time Euler–Maruyama transitions:**
  With forward transitions $\vec{p}_\theta(x_{n+1} \mid x_n) = \mathcal{N}\big(x_{n+1};\, x_n + (b_{\text{ref}}(x_n, t_n) + \sigma_{t_n} u_\theta(x_n, t_n))\Delta t_n,\, \sigma_{t_n}^2 \Delta t_n I\big)$ and backward transitions $\overleftarrow{p}_\varphi(x_n \mid x_{n+1}) = \mathcal{N}\big(x_n;\, x_{n+1} + (\overleftarrow{b}_{\text{ref}}(x_{n+1}, t_{n+1}) + \sigma_{t_n} v_\varphi(x_{n+1}, t_{n+1}))\Delta t_n,\, \sigma_{t_n}^2 \Delta t_n I\big)$:
  $$\log \frac{\vec{p}_\theta(\tau \mid x_0)}{\vec{p}_{\text{ref}}(\tau \mid x_0)} = \sum_{n=0}^{N-1}\!\left[u_\theta(x_n, t_n)^\top \frac{x_{n+1} - x_n - b_{\text{ref}}(x_n, t_n)\Delta t_n}{\sigma_{t_n}} - \frac{1}{2}\|u_\theta(x_n, t_n)\|_2^2\,\Delta t_n\right]$$
  $$\log \frac{\overleftarrow{p}_{\text{ref}}(\tau \mid x_1)}{\overleftarrow{p}_\varphi(\tau \mid x_1)} = -\sum_{n=0}^{N-1}\!\left[v_\varphi(x_{n+1}, t_{n+1})^\top \frac{x_n - x_{n+1} - \overleftarrow{b}_{\text{ref}}(x_{n+1}, t_{n+1})\Delta t_n}{\sigma_{t_n}} - \frac{1}{2}\|v_\varphi(x_{n+1}, t_{n+1})\|_2^2\,\Delta t_n\right]$$
  *Crucially, both sums depend **only on stored states $\tau = (x_0, \dots, x_N)$** — no need to store behavior controls $w$ or Brownian increments, and no backward adjoint VJP through $b_{\text{ref}}$!*

- *(Continuous-time limit via Girsanov along $dX_t = (b_{\text{ref}} + \sigma_t w)\,dt + \sigma_t\,dW_t^w$):*
  $$\log \frac{d\mathbb{P}^\theta_{\cdot|0}}{d\mathbb{P}^{\text{ref}}_{\cdot|0}}(\tau \mid x_0) = \int_0^1 u_\theta(X_t, t)^\top dW_t^w + \int_0^1\!\left(u_\theta(X_t, t)^\top w(X_t, t) - \frac{1}{2}\|u_\theta(X_t, t)\|_2^2\right) dt$$

- *(Optional D2E Enhancement — **Learnable Diffusion Coefficients**):* Under fixed discretization $N$, $\vec{p}_\theta(x_{n+1} \mid x_n)$ and $\overleftarrow{p}_\varphi(x_n \mid x_{n+1})$ can also learn per-step variances $\vec{\sigma}_\theta^2(x_n, t_n), \overleftarrow{\sigma}_\varphi^2(x_{n+1}, t_{n+1})$ using the exact Gaussian log-density ratios $\sum_{n=0}^{N-1}\log \frac{\vec{p}_\theta}{\vec{p}_{\text{ref}}}$ and $\sum_{n=0}^{N-1}\log \frac{\overleftarrow{p}_{\text{ref}}}{\overleftarrow{p}_\varphi}$, reducing discretization error at small $N$.

### 2.2 Source-Conditional Off-Policy Controller Objectives

#### (a) Conditional Log-Variance Loss (`cLV`) — *No partition network, requires $K \ge 2$ paths per $x_0$*
$$\mathcal{L}_{\mathrm{cLV}}(\theta;\, \varphi, w) \;=\; \mathbb{E}_{x_0 \sim p_0}\!\left[\mathrm{Var}_{\tau \sim \mathbb{P}^w_{\cdot|0}(\cdot \mid x_0)}\!\Big(\Delta_\theta(\tau;\, \varphi)\Big)\right]$$

Unbiased mini-batch estimator for $B$ source samples $\{x_0^{(i)}\}_{i=1}^B$, each paired with $K \ge 2$ trajectories $\{\tau^{(i,j)}\}_{j=1}^K$ sharing $x_0^{(i)}$:
$$\widehat{\mathcal{L}}_{\mathrm{cLV}}(\theta) = \frac{1}{B(K-1)}\sum_{i=1}^B \sum_{j=1}^K \Big(\Delta_{i,j}(\theta) - \bar{\Delta}_i(\theta)\Big)^2, \qquad \bar{\Delta}_i(\theta) = \frac{1}{K}\sum_{j=1}^K \Delta_{i,j}(\theta)$$

- **Why conditioning on $x_0$ is essential:** Unconditional variance $\mathrm{Var}_{\tau}[\Delta_\theta(\tau; \varphi)]$ vanishes only if $\log \widetilde{Z}_\varphi(x_0) \equiv \text{const}$ — which is *false* for Schrödinger bridges because $\widetilde{Z}_\varphi(x_0)$ depends strongly on $x_0$. Conditioning on $x_0$ cancels $-\log \widetilde{Z}_\varphi(x_0)$ and $\log Z_r$ automatically while rigorously preserving $\mathbb{P}^\theta_0 = p_0$.
- **Exact On-Policy Reverse-KL Gradient Identity (VarGrad):** When evaluated at $w = \mathrm{sg}[u_\theta]$ (stop-gradient through trajectories $\tau$):
  $$\nabla_\theta \mathcal{L}_{\mathrm{cLV}}(\theta;\, \varphi, w)\Big|_{w = \mathrm{sg}[u_\theta]} \;=\; 2\,\nabla_\theta\,\mathrm{KL}\big(\mathbb{P}^\theta \parallel \mathbb{Q}^{(k-1)}\big)$$
- **Off-Policy Invariance:** For *any* full-support behavior policy $w$ (including replay buffers and high-temperature exploration), $\mathcal{L}_{\mathrm{cLV}}(\theta;\, \varphi, w) \ge 0$ with unique global minimizer $\mathcal{L}_{\mathrm{cLV}} = 0 \iff \vec{p}_\theta(\cdot \mid x_0) = \mathbb{Q}^{(k-1)}_{\cdot|0}(\cdot \mid x_0)$.

#### (b) Conditional Trajectory Balance Loss (`cTB`) — *Works with $K = 1$ path per $x_0$, learns $\log \widetilde{Z}_\eta(x_0)$*
Introduce a scalar **source-conditional log-partition network** $\log \widetilde{Z}_\eta: \mathbb{R}^d \to \mathbb{R}$ predicting $\log \widetilde{Z}_\varphi(x_0)$:
$$\mathcal{L}_{\mathrm{cTB}}(\theta, \eta;\, \varphi, w) \;=\; \mathbb{E}_{x_0 \sim p_0,\,\tau \sim \mathbb{P}^w_{\cdot|0}(\cdot \mid x_0)}\!\left[\Big(\Delta_\theta(\tau;\, \varphi) + \log \widetilde{Z}_\eta(x_0)\Big)^2\right]$$
- Global minimum $\mathcal{L}_{\mathrm{cTB}} = 0 \iff \vec{p}_\theta(\cdot \mid x_0) = \mathbb{Q}^{(k-1)}_{\cdot|0}(\cdot \mid x_0)$ **and** $\log \widetilde{Z}_\eta(x_0) = \log \widetilde{Z}_\varphi(x_0)$ for $p_0$-a.e. $x_0$.
- Supports arbitrary single-path replay buffers ($K = 1$ per $x_0$) without grouping paths by $x_0$.

---

## 3. D2E-TSBM Backward Step: Maximum-Likelihood Reversal (Replacing the Corrector)

In the D2E formulation, **no separate terminal scalar corrector $c_\phi(x_1)$ is needed**: Step 2 of IPF ($\mathbb{Q}^{(k)}_{\cdot|1} = \mathbb{P}^{(k)}_{\cdot|1}$) is solved directly by fitting the reverse-time process $\overleftarrow{p}_\varphi(\tau \mid x_1)$ via **maximum likelihood (MLE)** on trajectories rolled out from the updated forward process $\vec{p}_{\theta^{(k)}}$:
$$\mathcal{L}_{\mathrm{bwd}}(\varphi) = -\mathbb{E}_{x_0 \sim p_0,\; \tau \sim \vec{p}_{\theta^{(k)}}(\cdot \mid x_0)}\!\left[\sum_{n=0}^{N-1} \log \overleftarrow{p}_\varphi(x_n \mid x_{n+1})\right]$$

For fixed diffusion $\sigma_{t_n}$ with residual parameterization $\overleftarrow{b}_\varphi = \overleftarrow{b}_{\text{ref}} + \sigma_t v_\varphi$, this reduces directly to **weighted MSE drift regression** (gradient-free w.r.t. $r$, no density-ratio classifier, no score-matching target):
$$\mathcal{L}_{\mathrm{bwd}}(\varphi) = \mathbb{E}_{x_0 \sim p_0,\; \tau \sim \vec{p}_{\theta^{(k)}}(\cdot \mid x_0)}\!\left[\sum_{n=0}^{N-1} \frac{\Delta t_n}{2}\left\|\frac{x_n - x_{n+1} - \overleftarrow{b}_{\text{ref}}(x_{n+1}, t_{n+1})\Delta t_n}{\sigma_{t_n}\Delta t_n} - v_\varphi(x_{n+1}, t_{n+1})\right\|_2^2\right] + \text{const}$$
*(With learnable $\overleftarrow{\sigma}_\varphi$, optimize the full Gaussian NLL $-\sum_{n=0}^{N-1}\log \overleftarrow{p}_\varphi(x_n \mid x_{n+1})$ directly. Note: if the pretrained SB $\mathbb{P}^{\text{ref}}$ only provides $\vec{p}_{\text{ref}}$, pre-fit $\overleftarrow{p}_{\text{ref}}$ once via the same MLE loss on $\tau \sim \mathbb{P}^{\text{ref}}$ before fine-tuning, and initialize $v_\varphi \equiv 0$.)*

**Exact Equivalence to TSBM's Corrector Potential:**
Because $\mathbb{P}^{\text{ref}}$ and $\mathbb{P}^{(k)}$ share the same reference bridge conditionals $\mathbb{W}_{\cdot|0,1}$, at exact reversal $\overleftarrow{p}_{\varphi^*} = \mathbb{P}^{(k)}_{\cdot|1}$:
$$\log \frac{\overleftarrow{p}_{\text{ref}}(\tau \mid x_1)}{\overleftarrow{p}_{\varphi^*}(\tau \mid x_1)} \;=\; \log \frac{\mathbb{P}^{\text{ref}}_{0|1}(x_0 \mid x_1)}{\mathbb{P}^{(k)}_{0|1}(x_0 \mid x_1)} \;=\; \underbrace{\log Z^{(k-1)}(x_0) - \log Z_r}_{\text{vanishes inside } \mathrm{Var}_{\tau \mid x_0}} \;-\; c^{(k)}(x_1)$$
Thus the backward-reversal ratio inside `cLV`/`cTB` recovers the exact TSBM corrector potential $c^{(k)}(x_1)$ automatically, while keeping both alternating updates pure regression / variance-minimization problems.

### 3.1 Summary: Alternating D2E-TSBM Algorithm
1. **Init:** Pretrained SB $\mathbb{P}^{\text{ref}}$ ($\vec{p}_{\text{ref}}, \overleftarrow{p}_{\text{ref}}$); controller $u_\theta \gets 0$; backward residual $v_\varphi \gets 0$ ($\overleftarrow{p}_{\varphi^{(0)}} = \overleftarrow{p}_{\text{ref}}$); replay buffer $\mathcal{B} \gets \emptyset$.
2. **For outer iteration $k = 1, \dots, M$:**
   - **Forward IPF Step (Off-Policy `cLV` or `cTB` on $\theta$):**
     - Generate exploratory / buffered trajectory groups sharing $x_0$ ($K \ge 2$ for `cLV`; $K \ge 1$ for `cTB`), combining forward rollouts from $x_0 \sim p_0$ and backward-anchored rollouts from $\mathcal{B}$ (Section 4).
     - Minimize $\widehat{\mathcal{L}}_{\mathrm{cLV}}(\theta;\, \varphi^{(k-1)}, w)$ or $\widehat{\mathcal{L}}_{\mathrm{cTB}}(\theta, \eta;\, \varphi^{(k-1)}, w)$ by gradient descent.
   - **Backward IPF Step (MLE on $\varphi$):**
     - Sample $x_0 \sim p_0$, roll out forward trajectories $\tau \sim \vec{p}_{\theta^{(k)}}(\cdot \mid x_0)$, and push terminal states $x_1$ (and/or trajectories) into replay buffer $\mathcal{B}$.
     - Update $\varphi$ by minimizing $\mathcal{L}_{\mathrm{bwd}}(\varphi)$ (warm-started from $\varphi^{(k-1)}$).

---

## 4. Off-Policy Optimization, Replay Buffers & Anti-Collapse

Because `cLV` and `cTB` decouple the **sampling distribution** $\mathbb{P}^w$ from the **optimized control** $u_\theta$ without importance weights, training can combine several exploratory trajectory sources:

- **D2E Backward-Anchored Replay Buffer (for `cLV`):**
  - Store generated terminal states $x_1$ (with cached rewards $r(x_1)$, optionally prioritized by reward or refined via short Langevin/MCMC steps) in $\mathcal{B}$ during each backward IPF step.
  - To construct an off-policy `cLV` group anchored on a buffered target state: sample $x_1^{(1)} \sim \mathcal{B}$, roll **one backward trajectory** $\tau^{(1)} \sim \overleftarrow{p}_\varphi(\cdot \mid x_1^{(1)})$ to obtain $x_0^{(1)}$, and then roll **$K - 1$ forward trajectories** $\tau^{(2)}, \dots, \tau^{(K)} \sim \mathbb{P}^w_{\cdot|0}(\cdot \mid x_0^{(1)})$ from that same $x_0^{(1)}$. All $K$ trajectories share $x_0^{(1)}$ while injecting high-reward / past-mode target states directly into the variance loss.
- **Forward Exploratory Mixtures & Trajectory Reuse:**
  - Mix (i) current on-policy rollouts $\vec{p}_{\bar{\theta}}$, (ii) **drift-perturbed controls** $w_t = \lambda u_{\bar{\theta}} + \xi_t$ or **noise-inflated discrete-time rollouts** $x_{n+1} = x_n + (b_{\text{ref}} + \sigma_{t_n} u_{\bar{\theta}})\Delta t_n + \kappa \sigma_{t_n}\sqrt{\Delta t_n}\,\varepsilon_n$ ($\kappa > 1$, valid under fixed discretization $N$), and (iii) **pretrained bridge rollouts** $\vec{p}_{\text{ref}}$ ($w = 0$, preserving full support).
  - For `cTB`, arbitrary single trajectories $(x_0, \tau, r(x_1))$ can also be stored and replayed directly without $x_0$-grouping.
- **Efficiency & Mode-Collapse Mitigation:** Reusing trajectories with cached $r(x_1)$ avoids repeated reward evaluations and completely eliminates backward adjoint VJPs through $b_{\text{ref}}$; anchoring `cLV`/`cTB` on buffered, pretrained, and noise-inflated trajectories forces $\Delta_\theta(\tau; \varphi)$ to stay balanced across *all* high-reward modes rather than collapsing onto a single mode as in on-policy AM.

---

## 5. Experimental Matrix (TSBM Benchmarks with `cLV` & `cTB`)

| Axis | Low-Dim Toy (Gaussian / 2D Synthetic) | Image-Dim Unpaired I2I (MNIST) | *(Optional, Full TSBM Scale)* Unpaired I2I (CelebA) |
| :--- | :--- | :--- | :--- |
| **Base $\mathbb{P}^{\text{ref}}$** | Closed-form Gaussian SB & pretrained 2D SB (e.g., GMM-to-GMM / Moons) with forward $\vec{p}_{\text{ref}}$ and backward $\overleftarrow{p}_{\text{ref}}$ | Pretrained SB on unpaired MNIST (TSBM setup, modifying digit properties) | Pretrained SB on unpaired CelebA (TSBM setup, facial attribute translation) |
| **Rewards $r(x_1)$** | Analytic linear/quadratic rewards (exact $\mathbb{P}^*$); multimodal rewards (testing mode collapse); non-differentiable indicator reward | TSBM digit-property rewards (e.g., classifier / color / thickness / style attributes) + non-differentiable threshold variant | TSBM facial-attribute classifier rewards (e.g., smile, hair color, glasses, age) |
| **Methods Compared** | Pretrained $\mathbb{P}^{\text{ref}}$, Naive AM / `cLV` / `cTB` *(no corrector / backward IPF)*, **TSBM** (`AM + CM`), `DRaFT-K`, **D2E-TSBM (`cLV` + Bwd MLE)**, **D2E-TSBM (`cTB` + Bwd MLE)** | Pretrained $\mathbb{P}^{\text{ref}}$, Naive RL *(no corrector / backward IPF)*, **TSBM** (`AM + CM`), `DRaFT-K`, **D2E-TSBM (`cLV` + Bwd MLE)**, **D2E-TSBM (`cTB` + Bwd MLE)** | Pretrained $\mathbb{P}^{\text{ref}}$, **TSBM** (`AM + CM`), **D2E-TSBM (`cLV` + Bwd MLE)**, **D2E-TSBM (`cTB` + Bwd MLE)** |
| **Key Ablations** | `cLV` (group size $K \in \{2, 4, 8\}$) vs. `cTB` ($K = 1$); on-policy vs. backward-anchored replay buffer $\mathcal{B}$; noise inflation $\kappa > 1$; fixed vs. learnable $\sigma_\theta$; $\beta$ sweep | `cLV` vs. `cTB`; on-policy vs. replay buffer $\mathcal{B}$; learnable $\sigma_\theta$ at low NFE $N$; mode diversity vs. TSBM under small $\beta$; wall-clock & VRAM cost | `cLV` vs. `cTB`; replay-buffer ratio & reward caching efficiency; runtime / memory savings over AM |
| **Evaluation Metrics** | Exact $\mathrm{KL}(\mathbb{P}^\theta \parallel \mathbb{P}^*)$ (Gaussian), $W_2$ / $\mathrm{MMD}^2$ to $p_1^r$, mode coverage / entropy, transport cost $\mathbb{E}\|X_1 - X_0\|^2$ | Expected reward $\mathbb{E}[r(X_1)]$, target $p_1^r$ FID / attribute distribution error, transport fidelity ($\|X_1 - X_0\|^2$, LPIPS), sample diversity, runtime & peak VRAM | Expected reward $\mathbb{E}[r(X_1)]$, attribute accuracy, FID to $p_1^r$, identity/source preservation (LPIPS / cosine similarity), runtime & peak VRAM |

---

## 6. Relevant Literature

- **Tilted Schrödinger Bridge Matching (TSBM):** Kholkin, Burnaev & Korotin, *Tilted Schrödinger Bridge Matching*.
- **Data-to-Energy Stochastic Dynamics (D2E):** Tamogashev et al., *Data-to-Energy Stochastic Dynamics* (ICLR 2026).
- **Adjoint Schrödinger Bridge Sampler (ASBS):** Liu, Choi, Chen, Miller & Chen, *Adjoint Schrödinger Bridge Sampler* (NeurIPS 2025).
- **Adjoint Matching (AM):** Domingo-Enrich et al., *Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control*.
- **DRaFT:** Clark, Vicol, Swersky & Fleet, *Directly Fine-Tuning Diffusion Models on Differentiable Rewards*.
- **Log-Variance / VarGrad for Diffusion & SOC:** Richter, Boustati, Nüsken, Ruiz & Akyildiz, *VarGrad: A Low-Variance Gradient Estimator for Variational Inference*; Nüsken & Richter, *Solving High-Dimensional Hamilton–Jacobi–Bellman PDEs Using Neural Networks: Perspectives from the Theory of Controlled Diffusions and Measures on Path Space*; Richter & Berner, *Improved Sampling via Learned Diffusions*.
- **Trajectory Balance (TB):** Malkin et al., *Trajectory Balance: Improved Credit Assignment in GFlowNets*.
