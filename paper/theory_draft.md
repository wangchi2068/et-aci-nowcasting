# Formal Theory Draft: Early-Trigger Reconciled Adaptive Conformal Inference (ET-ACI)

## 1. Setup and Monotone Partial-Count Structure

Consider daily surveillance reference dates $t = 1, 2, \dots, T$ with maximum modeled reporting lag $D \ge 1$ (e.g., $D = 21$ days for German RKI hospitalizations). Let $Y_{t,d} \ge 0$ denote the incremental count reported for reference date $t$ at reporting delay $d \in \{0, 1, \dots, D\}$, and $Y_{\mathrm{ov},t} \ge 0$ any residual overflow past lag $D$. As of calendar date $c = t + d$, the cumulative count observed for reference date $t$ is
$$y_{t,d} = \sum_{k=0}^{d} Y_{t,k}, \qquad N_t = \sum_{k=0}^{D} Y_{t,k} + Y_{\mathrm{ov},t}.$$
By non-negativity of reporting increments, the observation sequence is deterministically monotone in lag:
$$0 \le y_{t,0} \le y_{t,1} \le \dots \le y_{t,D} \le N_t.$$
Similarly, for a $W$-day rolling sum $S_c = \sum_{u=0}^{W-1} N_{c-u}$ (e.g. RKI's 7-day hospitalization sum, $W = 7$), its cumulative observed lower bound at offset $k \in \{0,\dots,D\}$ on calendar day $c+k$ is
$$s_{c,k} = \sum_{u=0}^{W-1} y_{c-u,\, \min(u+k,\, D)} \;\uparrow\; S_c,$$
which preserves exact monotonicity $s_{c,0} \le s_{c,1} \le \dots \le s_{c,D} \le S_c$. For notation, write $(y_{t,d}, N_t)$ throughout Sections 2–4; all results hold verbatim for $(s_{c,k}, S_c)$.

On calendar day $t$, a causal base point nowcaster outputs $\hat{N}_t \ge y_{t,0}$ from historical data strictly available on day $t$, and the conformal layer issues an upper $(1 - \alpha)$-quantile prediction bound (nominal $\alpha \in (0, 1)$, typically $\alpha = 0.10$):
$$U_t = \exp\!\big(\log(1 + \hat{N}_t) + q_t\big) - 1,$$
where $q_t \in [q_{\min}, q_{\max}]$ is the online upper log-margin. Denote the realized upper miscoverage indicator by $\mathrm{err}_t = \mathbf{1}\{N_t > U_t\}$.

**Delayed-ACI baseline (Halabi & Brandt, 2026).** Standard delayed ACI waits until full maturity $c = t + D$ to settle reference date $t$:
$$q_{c+1}^{\mathrm{Delay}} = \Pi_{[q_{\min}, q_{\max}]}\!\left(q_c^{\mathrm{Delay}} + \eta\big(\mathrm{err}_{c-D}^{\mathrm{Delay}} - \alpha\big)\right).$$

**ET-ACI (Early-Trigger Reconciled ACI).** Exploiting $y_{t,d} \le N_t$, define the upper-tail certification stopping time
$$\tau_t^U = \min\!\big(\{d \in \{0, \dots, D\} : y_{t,d} > U_t\} \cup \{D\}\big).$$
On calendar day $c$, every open reference date $t \in [c - D, c]$ whose stopping time triggers on day $c$ ($\tau_t^U = c - t$) settles **exactly once**, using $\tilde{e}_t = 1$ if triggered early ($d < D$) and $\tilde{e}_t = \mathrm{err}_t = \mathbf{1}\{N_t > U_t\}$ at $d = D$:
$$q_{c+1}^{\mathrm{ET}} = \Pi_{[q_{\min}, q_{\max}]}\!\left(q_c^{\mathrm{ET}} + \eta \sum_{t :\, t + \tau_t^U = c}\big(\tilde{e}_t - \alpha\big)\right).$$
Because $y_{t,d} > U_t \implies N_t \ge y_{t,d} > U_t$, early certification is **deterministically exact**: $\tilde{e}_t = \mathrm{err}_t^{\mathrm{ET}}$ identically for every $t$.

---

## 2. Adversarial Long-Run Coverage (Baseline Calibration Guarantee)

**Proposition 0 (Distribution-free long-run coverage).** Suppose $q_c^{\mathrm{ET}}$ is updated without upper saturation (or with $q_{\max}$ larger than the maximal residual over $[1, T]$, so no miscoverage occurs at $q_{\max}$). Because every $t \in \{1, \dots, T-D\}$ enters the ET-ACI recursion exactly once and at most $D$ open reference dates remain unsettled at time $T$, telescoping the updates yields
$$\left|\frac{1}{T}\sum_{t=1}^{T}\mathrm{err}_t^{\mathrm{ET}} - \alpha\right| \le \frac{q_{\max} - q_{\min}}{\eta T} + \frac{D}{T}.$$

*Proof.* Without projection clipping, $q_{T+1}^{\mathrm{ET}} - q_1^{\mathrm{ET}} = \eta \sum_{t :\, t + \tau_t^U \le T} (\mathrm{err}_t^{\mathrm{ET}} - \alpha)$. Since every $t \le T - D$ satisfies $t + \tau_t^U \le T$, the sum covers all of $\{1, \dots, T - D\}$ and a subset of the remaining $D$ indices, whose individual terms lie in $[-\alpha, 1-\alpha]$ of magnitude at most $1$. Dividing by $\eta T$ gives the bound; when upper/lower clipping does not fire without forcing $\mathrm{err}_t=0$ at $q_{\max}$, standard ACI bounded-margin analysis gives the same $O(1/(\eta T) + D/T)$ rate. $\square$

*Remark.* Proposition 0 matches the $O(1/(\eta T) + D/T)$ adversarial long-run rate of Wait-$D$ Delayed-ACI (Halabi & Brandt, 2026); asymptotic rate is therefore **not** the theoretical differentiator of ET-ACI. The structural gains lie in finite-horizon certification latency, blind-window dominance under shift shocks, and finite-amplitude feedback stability.

---

## 3. Lemma 1: The Certification Identity and Selection Effect

**Lemma 1 (Certification latency as a deterministic transform of overshoot).** Fix a calendar reference day $t$ with finalized count $N_t$, issued upper bound $U_t$, and overshoot ratio $s_t = (N_t + 1)/(U_t + 1) \approx N_t / U_t$. Let $F_{t,d} = y_{t,d} / N_t \in [0, 1]$ denote the realized completeness profile of row $t$ across $d \in \{0, \dots, D\}$. For any upper miscoverage event ($N_t > U_t$, i.e. $s_t > 1$, neglecting the $+1$ offset at moderate counts),
$$\tau_t^U = \min\!\left\{d \in \{0, \dots, D\} : F_{t,d} > \frac{1}{s_t}\right\} \quad (\text{or } D \text{ if } y_{t,D} \le U_t < N_t).$$

*Proof.* By definition, $y_{t,d} = N_t F_{t,d}$, so $y_{t,d} > U_t \iff F_{t,d} > U_t / N_t = 1 / s_t$. Taking the minimum over $d \in \{0,\dots,D\}$ yields $\tau_t^U$. $\square$

**Remark (Overshoot-size selection effect).** Because $d \mapsto F_{t,d}$ is non-decreasing, $\tau_t^U$ is **non-increasing in the overshoot severity $s_t$**:
1. Severe miscoverages ($s_t \ge 1.5$–$3.0$, e.g. $+3$ to $+5$\,d reporting shifts or state-level surges) satisfy $1/s_t \le 0.67$ and are certified in $2$–$4$ days on RKI profiles ($F_3 \approx 0.71$);
2. Marginal boundary misses ($s_t \approx 1.02$, e.g. tight national calm-period noise) require $F_d > 0.98$ and still take $14$–$18$ days. Thus ET-ACI concentrates early acceleration precisely on the operationally severe misses.

---

## 4. Shift vs. Withholding Dichotomy: Theorems 2 and 3

We partition real-time surveillance anomalies into two canonical classes:
- **Shift-type anomalies**: structural delay lengthening, smooth drift, or sudden incidence surges where $N_t / \hat{N}_t$ rises while early reporting increments continue arriving according to shifted completeness $F_d^{\mathrm{new}} > 0$, pushing $s_t > 1$ with $\tau_t^U < D$.
- **Withholding-type anomalies**: administrative freezes or reporting outages over a calendar interval $[h, h+L)$ during which counts are suppressed to zero (or retention fraction $r \ll 1$) and batch-released on day $h+L$.

### Theorem 2 (Local Blind-Window Pathwise Dominance under Frozen Base Predictor)

Suppose a shift anomaly begins at $t^*$ while the base point nowcaster $\hat{N}_t$ is held fixed across $[t^*, t^* + D - 1]$ and both Delayed-ACI and ET-ACI initialize identically at $q_{t^*}^{\mathrm{ET}} = q_{t^*}^{\mathrm{Delay}} = q_0$, with pre-shock history stationary/calibrated or aligned on $c < t^* + D$ and no pre-existing unsettled discrepancies (e.g., isolated shock starting at $t^*$ after stationary pre-shock where $\mathrm{err}_s = 0$ on $s \in [t^*-D, t^*-1]$, or paired under identical pre-shock realizations with $\mathrm{err}_t^{\mathrm{ET}} = 1$ for $t \ge t^*$ whenever Delay fails). Formally, consider the clean pathwise coupling starting from $t^*$ where both controllers start from $q_0$ and every day $t \ge t^*$ that violates ET-ACI would also violate Delayed-ACI if issued at the same margin (which holds monotonically since $U$ is increasing in $q$):

1. Across the entire $D$-day blind window $c \in [t^*, t^* + D - 1]$, Delayed-ACI receives **zero** post-shock error feedback ($c - D < t^*$), so if pre-shock updates are non-positive or absent, $q_c^{\mathrm{Delay}} \le q_0$.
2. By contrast, ET-ACI settles every $t \in [t^*, c]$ whose stopping time satisfies $t + \tau_t^U \le c$ prior to $t^* + D$:
   $$q_c^{\mathrm{ET}} \ge q_c^{\mathrm{Delay}}, \qquad \mathrm{err}_c^{\mathrm{ET}} \le \mathrm{err}_c^{\mathrm{Delay}} \qquad \forall\, c \in [t^*, t^* + D - 1],$$
   and equality is broken strictly positively as soon as $\min_{t \in [t^*, c]} (t + \tau_t^U) < t^* + D$.

*Proof sketch (induction on $c \in [t^*, t^* + D - 1]$).* Base case $c = t^*$: $q_{t^*}^{\mathrm{ET}} = q_{t^*}^{\mathrm{Delay}}$. Inductive step: assume $q_k^{\mathrm{ET}} \ge q_k^{\mathrm{Delay}}$ for all $k \le c$. Under no post-shock updates in Delayed-ACI ($c - D < t^*$), Delayed-ACI only processes pre-shock errors $t < t^*$. Any post-shock reference date $t \ge t^*$ settled in ET-ACI before $c+1$ satisfies $\tau_t^U < D$ only if $y_{t, \tau_t^U} > U_t^{\mathrm{ET}} \implies \tilde{e}_t = 1$, contributing a strictly positive increment $+\eta(1 - \alpha) > 0$. (Any date $t \ge t^*$ with $\tilde{e}_t = 0$ cannot settle before $t + D \ge t^* + D$!) Therefore $q_{c+1}^{\mathrm{ET}}$ receives only positive post-shock updates on $[t^*, t^* + D - 1]$, preserving $q_{c+1}^{\mathrm{ET}} \ge q_{c+1}^{\mathrm{Delay}}$ and $U_{c+1}^{\mathrm{ET}} \ge U_{c+1}^{\mathrm{Delay}}$ pathwise throughout $[t^*, t^* + D - 1]$. $\square$

*Corollary (Blind-window deficit reduction under constant frozen shift).* If $\hat{N}$ is frozen during a shock of duration $W \ge D$ with constant severity $s > 1$ and deterministic certification lag $\tau(s) < D$, Delayed-ACI suffers miscoverage across the entire $[t^*, t^*+D-1]$ blind zone, whereas ET-ACI begins adapting at $t^* + \tau(s)$ and restores nominal coverage once $q$ rises by $\log s$ (requiring $\approx \lceil \log s / (\eta(1-\alpha))\rceil$ updates). Thus the blind period shrinks from $D$ to $\tau(s) + O(\frac{\log s}{\eta})$.

### Proposition 3 (The Withholding Boundary and Impossibility Regime)

Suppose reporting is withheld on report dates $[h, h+L)$ (retention $r \approx 0$) and batch-released on calendar day $c_{\mathrm{dump}} = h + L$. Then:
1. **Simultaneous silencing and batched settlement:** Every upper-tail miscoverage row $t \in [h, h+L)$ satisfies $\tau_t^U \ge (h + L) - t$ (if $r = 0$, $y_{t, d} = 0$ for all $t+d \in [h, h+L)$). All early triggers from $[h, h+L)$ fire simultaneously on $c = h + L$. Because all intervals $\{U_t\}_{t \in [h, h+L)}$ were already issued prior to $c = h + L$, **no online causal method can repair coverage within $[h, h+L)$**.
2. **Exact 0% gain for isolated withholding; $(W - L)/W$ ceiling for mixed shocks:**
   - **Pure isolated withholding** (normal stationary reporting resumes for all $t \ge h + L$): All excess miscoverage within a evaluation window $[h, h+W)$ occurs inside $[h, h+L)$. Since ET-ACI and Delayed-ACI experience identical pre-release intervals on $[h, h+L)$ and post-release rows $t \ge h+L$ already satisfy nominal $(1-\alpha)$ coverage under $q_0$, ET-ACI yields **$0\%$ excess-deficit reduction** over Delayed-ACI on $[h, h+W)$ (matching `P4..P6` and RKI `freeze5` empirical results).
   - **Persistent shift preceded by $L$-day withholding** (window length $W > L$): At least $L$ of the $W$ days are irremediable prior to $c_{\mathrm{dump}}$, capping any causal deficit reduction on $[h, h+W)$ above by $(W - L)/W$ (e.g., $\le 9/14 = 64\%$ for $L=5$ on $W=14$, $\le 50\%$ for $L=7$).

*Proof.* Immediate from causality: $q_{t}^{\mathrm{ET}}$ for $t < h+L$ depends only on $\{y_{s,d} : s + d < h + L\}$. Since $y_{s,d} = 0$ for report dates in $[h, h+L)$ under full withholding, no row $s \in [h, t]$ can satisfy $y_{s, t-s} > U_s \ge 0$. Hence $q_t^{\mathrm{ET}} = q_0$ identically on $[h, h+L)$, matching Static and Delayed-ACI pathwise on the first $L$ days. $\square$

---

## 5. Proposition 4: Amplitude-Dependent Nonlinear Stability Region

Why does Wait-$D$ Delayed-ACI violently oscillate and collapse at $\eta \ge 0.25$ on continuous RKI triangles while ET-ACI remains stable?

**Proposition 4 (Local linear limit vs. finite-amplitude delay damping).**
1. **Small-amplitude local limit (Schur boundary):** Consider small perturbations $\delta q_c = q_c - q^*$ around an equilibrium margin $q^*$ where the residual density at the $(1-\alpha)$ quantile has local slope $m = f_{\mathrm{res}}(q^*) > 0$. By Lemma 1, infinitesimal misses just above $U^*$ ($s = e^{\delta q} \to 1^+$) certify near $\tau(1^+) \approx D$. Thus both Delayed-ACI and ET-ACI share the local linearized error-feedback loop
   $$\delta q_{c+1} \approx \delta q_c - (\eta m)\,\delta q_{c-D},$$
   whose exact linear Schur stability threshold is
   $$\eta m < 2 \sin\!\left(\frac{\pi}{2(2D+1)}\right) \approx \frac{\pi}{2D+1} \qquad (= 0.0730 \text{ at } D = 21).$$
2. **Finite-amplitude nonlinear delay damping in ET-ACI:** Whenever $\eta$ exceeds the linear Schur threshold and an oscillation drives $q_c$ downward by a finite excursion $\Delta q = q^* - q_c > 0$, errors occur at overshoot $s \approx e^{\Delta q} > 1$, collapsing the effective feedback delay to $\tau(e^{\Delta q}) \ll D$. In the effective delayed loop $\delta q_{c+1} = \delta q_c - (\eta m)\,\delta q_{c - \tau(e^{\Delta q})}$, the nonlinear stabilizing threshold widens proportionally to $(2D+1)/(2\tau(e^{\Delta q})+1)$:
   $$\eta m \lesssim 2\sin\!\left(\frac{\pi}{2(2\tau(e^{\Delta q}) + 1)}\right),$$
   which halts limit-cycle blowup before deep miscoverage develops (on RKI 16 states with $F_3 \approx 0.71$, an excursion corresponding to $s = 1.4$ collapses delay to $\tau \le 3$, relaxing the effective loop limit by roughly $(43)/(7) \approx 6\times$).

---

## 6. Proposition 5: Renewal-Ratio $\Lambda_t$ Propagation and Numerator/Denominator Asymmetry

Define the empirical 7-day renewal ratio $\Lambda_c = S_c / \Omega_c$, where $\Omega_c = \sum_{u=0}^{6}\sum_{g=1}^{G} w_g N_{c-u-g}$ is the weighted infectiousness denominator ($G=14$). Let $\hat{\Omega}_c$ be the causal point nowcast of $\Omega_c$ using realized counts at mature lags $\ge D$ and weekday-stratified completeness $\hat{F}_{h,\mathrm{dow}}$ at immature lags $h \in \{1,\dots,20\}$, and set $U_c^\Lambda = U_c^S / \hat{\Omega}_c$. On log scale,
$$\log \Lambda_c - \log \hat{\Lambda}_c = \underbrace{\big(\log S_c - \log \hat{S}_c\big)}_{e_{\mathrm{num},c}} - \underbrace{\big(\log \Omega_c - \log \hat{\Omega}_c\big)}_{e_{\mathrm{den},c}}.$$

**Proposition 5 (Asymmetric error concentration and denominator floor).**
1. Because $\Omega_c$ averages over lags $h \in [1, 20]$ weighted by the generation interval $W_{\mathrm{GI}}$ ($\bar{g} = 4.8$\,d, mean effective lag $\approx 9$\,d where $F_9^{\mathrm{RKI}} > 0.90$), whereas $S_c$ covers lags $0$–$6$ ($F_0^{\mathrm{RKI}} \approx 0.30$), $\mathrm{Var}(e_{\mathrm{num},c}) \gg \mathrm{Var}(e_{\mathrm{den},c})$ during routine and moderate-drift periods. Consequently, early-trigger conformal adaptation on $S_c$ alone eliminates most of the $\Lambda_c$ coverage deficit at matched width.
2. Unlike $S_c$, $U_c^\Lambda$ inherits a residual uncalibrated floor $\mathrm{Var}(e_{\mathrm{den},c})$ whenever a severe reporting shift strikes all immature lags $1$–$14$ simultaneously, and constructing lower bounds on $\Lambda_c$ remains asymmetric because lower-tail certification cannot fire early before $y_{t,d} \ge L_t$.
