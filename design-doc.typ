#let _ = ```typ
exec typst c "$0" --root "$(readlink -f "$0" | xargs dirname)/./"
⁠```
#set document(title: "Mosaic Assignment Design Doc", author: "Adithya Nair")
#set text(lang: "en")
#set page(paper: "a4", margin: (top: 2.5cm, bottom: 2.5cm, left: 1cm, right: 1cm))
#set text(font: "IBM Plex Serif", size: 11pt, fill: rgb("#1a1a1a"))
#set par(justify: true, leading: 0.75em, spacing: 1.2em)
#show heading.where(level: 1): it => block(above: 2em, below: 1em)[#set text(size: 1.6em, weight: 700, fill: rgb("#111111"), font: "IBM Plex Serif"); #it.body]
#show heading.where(level: 2): it => block(above: 1.5em, below: 0.75em)[#set text(size: 1.2em, weight: 600, fill: rgb("#222222"), font: "IBM Plex Serif"); #it.body]
#show heading.where(level: 3): it => block(above: 1.2em, below: 0.5em)[#set text(size: 1em, weight: 600, fill: rgb("#444444"), font: "IBM Plex Serif"); #it.body]
#show link: it => text(fill: rgb("#2563a8"), font: "IBM Plex Sans")[#underline(it)]
#show raw: it => text(font: "IBM Plex Mono", size: 0.9em, fill: rgb("#1a1a1a"))[#it]
#show raw.where(block: true): it => block(fill: rgb("#f4f4f4"), inset: 1em, radius: 4pt, width: 100%)[#it]
#show quote.where(block: true): it => pad(left: 1.5em)[#block(stroke: (left: 3pt + rgb("#cccccc")), inset: (left: 1em))[#text(style: "italic", fill: rgb("#555555"))[#it.body]]]
#show figure.where(kind: raw): it => align(left, it.body)
#set heading(numbering: "1.")
#heading(level: 1, outlined: false, numbering: none)[Reacher\u{27}s Assessment Of The World Solution Design Document] #label("org2d5111b")
#text(weight: "bold", [written and submitted by Adithya Nair])
#heading(level: 2, outlined: false, numbering: none)[How To Run This Repository] #label("org835f04f")
You need to have  #raw("uv") installed.
To install all dependencies:

#figure([#raw(block: true, lang: "shell", "uv sync")]) #label("org1ba21de")

To run the entire ablation harness over all tested models

#figure([#raw(block: true, lang: "shell", "uv run harness")]) #label("orgc6c8479")

The models tested are:

#enum(enum.item(1)[CV\u{2d}KF],
enum.item(2)[IMM],
enum.item(3)[KalmanNet],
enum.item(4)[HorizonNet],
enum.item(5)[SensorNet],
enum.item(6)[HorizonNet (Ensemble)],
enum.item(7)[SensorNet (Ensemble)

To test the harness on any individual model, pass its registered name as the first argument. For example, to run only HorizonNet:

#figure([#raw(block: true, lang: "shell", "uv run harness horizonnet")]) #label("orge7686b9")

The registered tracker names are the labels listed above: #raw("cv-kf"), #raw("imm"), #raw("kalmannet"), #raw("horizonnet"), #raw("sensornet"), #raw("ens-hnet"), #raw("ens-snet"). To restrict which sensors feed the tracker, add #raw("--modality both"), #raw("--modality eo"), or #raw("--modality radar"):

#figure([#raw(block: true, lang: "shell", "uv run harness horizonnet --modality eo")]) #label("org7c7de77")

For the bearing\u{2d}only channel, the #raw("-rf") variants (#raw("cv-kf-rf"), #raw("horizonnet-rf"), #raw("ens-hnet-rf")) are evaluated through the RF report rather than the main loop, See Appendix C:

#figure([#raw(block: true, lang: "shell", "uv run python -m harness.rf_report")]) #label("org12537c3")],
)
#heading(level: 2, outlined: false, numbering: none)[State] #label("org513100d")
The proposed solution models state as $[p_x , p_y, v_x, v_y]$ at time $t$. 

This is chosen over a learned latent representation so that the internal state is checkable against actual sensor readings.

The state comes with a covariance ellipse attached, which is our uncertainty measure.
#heading(level: 2, outlined: false, numbering: none)[Asynchrony] #label("org5172747")
No fixed rate is assumed. Readings are processed as they arrive.

#enum(enum.item(1)[Filter prediction $( Delta t)$ \u{2d} Roll forward $t_("current") - t_("last")$ seconds upon receiving a new measurement, where $t_"current"$ is the timestamp of the current event and $t_"last"$ is the timestamp of the previous event.
Prediction at $Delta t$ is done for fusion with measurement step.],
enum.item(2)[Horizon Prediction $T$ \u{2d} Predict state at $T$ seconds. Horizon prediction is done for open\u{2d}loop predicion.],
)
#heading(level: 2, outlined: false, numbering: none)[Dealing With Missing Channels] #label("org1df1e58")
The model doesn\u{27}t deal with sensor readings directly, since it\u{27}s not dependent on the individual rates of the sensor and readings are processed as they arrive irregardless of which sensor. For non\u{2d}linear mappings such as bearings and azimuth obtained from radar signals, a conversion to the state $x$ is done.

Thus, the design is extensible to any data modality as long as it can be mapped to the variables in the state outlined.

The extreme case is bearing\u{2d}only passive RF, where range is unobservable by geometry (one receiver gives angle, no range) \u{2d}\u{2d} see Appendix C.
#heading(level: 2, outlined: false, numbering: none)[Data] #label("orgb9d75bd")
The data is synthetic.

A family of trajectories each with (randomized turning rate, direction, timing and duration). 

Trained models are evaluated on this scenario:

#emph[Object travels 20m\u{2f}s for 20s , then turns for 20s with $omega = 0.15 "rad/s"$ which is approximately a U\u{2d}turn (172 $degree$) over the next 20 seconds. For the subsequent 20 seconds, the object travels straight.]

#enum(enum.item(1)[The sensor readings derived from this trajectory are asynchronous, noisy and has the potential of randomly blacking out],
enum.item(2)[EO readings are Cartesian co\u{2d}ordinates with a slight jitter $cal(N)(0, 10m)$ along each axis, ~5Hz],
enum.item(3)[Radar readings are polar co\u{2d}ordinates [range (in m), $op("atan2")(y, x)$] with $cal(N)(0, 12 "m")$ for the range and $cal(N)(0, 7 "mrad")$ for the azimuth, ~1Hz],
enum.item(4)[The radar blacks out from 25\u{2d}30s in this test scenario],
enum.item(5)[20% of the radar readings are dropped at random],
enum.item(6)[Completely reproducible from a single seed (seed 7)],
)
#heading(level: 2, outlined: false, numbering: none)[Baselines] #label("org0080601")
Chose CVKF and IMM as the baseline. All experiments were made to ensure that it doesn\u{27}t deteriorate further than the baseline.

The chosen metrics to evaluate the final model is NEES, RMSE and out%. NEES tells us how confident the model is and RMSE is a great measure of how wrong it is. The out% tells us how many predicted values fall out of the model\u{27}s predicted variance.

#text(weight: "bold", [RMSE]) \u{2d} Solid metric to tell us how far off our prediction is from the ground truth.

#text(weight: "bold", [NEES]) \u{2d} $e^T P e$ (A good NEES $approx.eq n$, where $n$ is the number of dimensions). A high NEES shows that the model is overconfident.

#text(weight: "bold", [Out\u{2d}Of\u{2d}Band %]) \u{2d} The percentage of ground truth states that are outside the model\u{27}s confidence region. A good measure is 5, which means that 95% is within the confidence region.

Comparisons in the Results section are made against CV\u{2d}KF rather than IMM since the question we\u{27}re investigating is whether a learned function on a singular KF can do better rather than a model bank. 
#figure(
image("info/figures/imm_vs_cvkf.png", width: 67%),
)
#figure(
image("info/figures/imm_vs_cvkf.png", width: 67%)
)
#heading(level: 3, outlined: false, numbering: none)[Constant Velocity \u{2d} Kalman Filter] #label("org7ebc958")
#figure(
image("info/figures/baselines_cvkf_rmse.png", width: 67%)
)
The obvious baseline, a simple KF for the EO sensor and an EKF for the radar. The motion model assumes constant velocity.
#heading(level: 3, outlined: false, numbering: none)[Interacting Multiple Models] #label("orgcb1bbc1")
#figure(
image("info/figures/baselines_imm_rmse.png", width: 67%)
)
A bank of motion models blended by Bayesian mode probability. A handwritten motion model with turning rate assumed to be 0.15 rad\u{2f}s
#heading(level: 2, outlined: false, numbering: none)[Primary Architecture] #label("org5dac182")
#heading(level: 3, outlined: false, numbering: none)[Design] #label("org112bcbd")
The primary learned architecture consists of two parts:
#enum(enum.item(1)[Horizon\u{2d}Net \u{2d} A learned network that predicts a rate $omega$  for a function $f(s, T ) = "CT" (s, T, hat(omega)(s, T) )$ where $hat(omega) = W_"max" "tanh"(g_theta (s, T))$. $g_theta$ is the network here.
#list(list.item[#text(weight: "bold", [Network ($g_theta$, FlowNet).]) 2 hidden Tanh layers of width 64; final linear layer zero\u{2d}initialized so untrained $hat(omega) = 0$ (bit\u{2d}exact cv\u{2d}kf).])#list(list.item[#text(weight: "bold", [Input (15\u{2d}dim).]) state $s$ divided by $S_"scale" = [500, 500, 20, 20]$ concatenated with the horizon embedding $u, u^2, u^3, sin(w T), cos(w T)$ at $w in {0.25, 0.5, 1.0, 2.0}$.])#list(list.item[#text(weight: "bold", [Output.]) a single scalar $hat(omega) = W_"max" "tanh"(g_theta)$, $W_"max" = 0.25 "rad/s"$, fed into the exact coordinated\u{2d}turn transition $"CT"(s, T, hat(omega))$.])#list(list.item[#text(weight: "bold", [Training.]) float64; Adam $"LR" = 10^(-3)$ cosine\u{2d}annealed to $10^(-5)$; gradient clip 2.0; early\u{2d}stop patience 50; fresh family trajectories each epoch.])],
enum.item(2)[SigmaHead \u{2d} A frozen\u{2d}parent\u{2d}model head trained via Gaussian NLL to predict error variance for T=2s at runtime.],
)
#heading(level: 3, outlined: false, numbering: none)[Training Pipeline] #label("org563b826")
Trajectories are drawn from the random family described in the Data section. Each horizon T chosen such that T\u{2f}2 is also present starting from 0.125 and ending at 8.

The chosen loss function:
The loss compares predicted vs. true state at each training horizon, with
position and velocity errors put on a common scale, and horizons weighted
by how much harder they are than naive dead reckoning.

Per-example normalised error (position/velocity components scaled by $c = [20, 20, 2, 2]$ so a metre and a m/s count equally):

$ "err"_i = 1/4 sum_(k=1)^4 (([f(s_i, T_i)]_k - [y_i]_k) / c_k)^2 $

Per-horizon weight, set to the inverse RMS error of a dead-reckoning baseline $b(s, T) = s_"pos" + T s_"vel"$ at that horizon (floored at $10^(-3)$), so easy short horizons are pushed hardest and unavoidable long-horizon drift is not over-penalised:

$ w_T = ("mean"_(j in B_T) (1/4 sum_(k=1)^4 (([b(s_j,T) - y_j]_k)/c_k)^2))^(-1/2), quad B_T = {j : T_j = T} $

Total loss:

 $ cal(L) = 1/N sum_(i=1)^N w_(T_i) dot "err"_i $

#text(weight: "bold", [Noise floor.]) The dead\u{2d}reckoning baseline $b(s, T) = s_"pos" + T s_"vel"$ that weights the loss is also the best error the data alone permits: with EO position noise $cal(N)(0, 10m)$ and radar range noise $cal(N)(0, 12 "m")$, a straight\u{2d}segment filtered RMSE of ~3\u{2d}4 m sits at the sensor noise floor, so only the turn segment (CV\u{2d}KF 22 m, HorizonNet 11.6 m) is where the model can actually help. This is why the loss down\u{2d}weights short horizons: as $T -> 0$ the target is the noise floor and there is nothing to learn.

#text(weight: "bold", [Reproducibility.]) Data is frozen at seed 7 in $"data/events_seed7.npz"$; retrain with $"uv run python -m harness.implementations.horizonnet"$ (training seed 23) or $"uv run python -m harness.implementations.sensornet"$ (seed 31). 
#heading(level: 3, outlined: false, numbering: none)[Ablations] #label("orge5318a8")
#list(list.item[#text(weight: "bold", [Residual on CV\u{2d}KF]) \u{2d}  First opted for an $f(s,T)$ that predicts the residual on the CV\u{2d}KF for turning. The problem that arose was the bound needed to cover 8s of turning was large enough to destabilize the residual predicted at 0.125s. Compounds to a velocity random walk over multiple time horizons. Caused a 70m drift against the straight path. Predicting $hat(omega)$ structurally removes this possibility])#list(list.item[#text(weight: "bold", [Horizon ladder with range starting from 0.5s.]) Retraining with smallest T = 0.5 s (instead of 0.125 s) leaves the field untrained at the event loop\u{27}s 0.1\u{2d}1 s steps. The turn collapses towards baseline CV\u{2d}KF. Reached a turn RMSE of 22m (same as CV\u{2d}KF)])#list(list.item[#text(weight: "bold", [Full autograd Jacobian for $P$]) \u{2d} Using the backpropagated $(partial hat(omega))/ (partial s)$ for computing P. Didn\u{27}t work because nothing in the loss function stated that partial derivatives needed to be well\u{2d}behaved. Reached turn NEES $10^4$ See Appendix A.])#list(list.item[#text(weight: "bold", [Composition gap inside the loss.])  Adding the comparison of $f(s, T)$ and $f(f(s,T/2), T/ 2)$ to the loss function. Correlation degraded between error and the distance between this check. Pearson\u{27}s r coefficient moved from 0.57 to 0.36 between $|| f(s,T) - f(f(s,T/2), T/2) ||$ and RMSE.])#list(list.item[#text(weight: "bold", [Scaling $sigma$ with T])  \u{2d} At small time horizons, the amount of turning is tiny, reduce jitter for $T <= 1s$, to ensure that network learns turning rate for small horizon. Eliminated because the network performs no turning at $T <= 1s$.])#list(list.item[#text(weight: "bold", [Ensemble Model For Consensus]) \u{2d} Train 5 HorizonNets on subsets of the data and predict horizons simultaneously. The hypothesis was that these networks would disagree with each other for trajectories that were out of distribution as label\u{2d}free uncertainty. Rejected because this signal wasn\u{27}t correlated with the error. The member networks all would be incorrect together and correct together])#list(list.item[#text(weight: "bold", [Fused RF along with EO and Radar]) \u{2d} See Appendix C])#list(list.item[#text(weight: "bold", [Sensor Net]) \u{2d} Trained a sibling that replaces state latent with GRU with latent representation. Performs strictly better than HorizonNet. Implemented in src\u{2f}harness\u{2f}implementations\u{2f}sensornet.py. Rejected because HorizonNet is interpretable. See Appendix B])
#heading(level: 2, outlined: false, numbering: none)[Runtime Checks] #label("org0e131b0")
There are two runtime verification checks occuring inside the model.

#enum(enum.item(1)[Composition gap \u{2d} Check,],
)
$ f(s,T) = f(f(s, T/2), T/2) $
This is a great sanity check but potential pitfall is that an incorrect motion model can still be internally consistent.
#enum(enum.item(2)[SigmaHead \u{2d} Estimate error variance, caveat is that it flags state level noisiness rather than position.],
)
#heading(level: 2, outlined: false, numbering: none)[Reading List] #label("org805e6eb")
#enum(enum.item(1)[Revach et al., \u{22}KalmanNet: Neural Network Aided Kalman Filtering for
Partially Known Dynamics\u{22}, IEEE TSP 2022. arXiv:2107.10043.
#list(list.item[Keeps the full Kalman loop and learns only the gain, so uncertainty stays
interpretable. Implemented in src\u{2f}harness\u{2f}implementations\u{2f}kalmannet.py])],
enum.item(2)[Chua et al., \u{22}Deep Reinforcement Learning in a Handful of Trials using
Probabilistic Dynamics Models\u{22} (PETS), ICML 2018. arXiv:1805.12114.
#list(list.item[Ensemble disagreement as trust signal for rollouts. Borrowed the idea of training ensemble networks from this paper.])],
enum.item(3)[Ha & Schmidhuber, \u{22}World Models\u{22}, 2018. arXiv:1803.10122.
#list(list.item[Original approach of compressing inputs into a learned latent and rolling forward in time. Isn\u{27}t really relevant fully due to the fact that we need a physically interpretable representation rather than a learned latent.])],
enum.item(4)[Shukla & Marlin, \u{22}Multi\u{2d}Time Attention Networks for Irregularly Sampled
Time Series\u{22} (mTAN), ICML 2021. arXiv:2101.10318.
#list(list.item[source of the continuous horizon conditioning $f(s,T)$ approach in HorizonNet.])],
enum.item(5)[Marques & Berenson, \u{22}Local Conformal Calibration of Dynamics Uncertainty from Semantic Images\u{22} (OCULAR), 2026. arXiv:2605.13028 (underlying tree method: Cabezas et al., \u{22}Regression Trees for Fast and Adaptive Prediction Intervals\u{22} \u{2f} LOCART, arXiv:2402.07357).
#list(list.item[Adapt this idea of fitting a decision tree onto the state space to predict the error at runtime.])],
)
#heading(level: 2, outlined: false, numbering: none)[Results] #label("orgeca5bbc")
Evaluated on the seed\u{2d}7 scenario (both EO \u{2b} radar). 

  #table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: center,
    table.header(
      table.cell(rowspan: 2)[**],
      table.cell(colspan: 3)[*RMSE [m]*],
      table.cell(colspan: 3)[*NEES*],
      table.cell(colspan: 3)[*Out-of-band %*],
      table.cell(colspan: 3)[*Coast @ T=2s [m]*],
      [CV-KF], [IMM], [HNet],
      [CV-KF], [IMM], [HNet],
      [CV-KF], [IMM], [HNet],
      [CV-KF], [IMM], [HNet],
    ),
    [Straight],  [*3.4*],  [3.7],    [3.7],    [*2.2*],  [*2.2*],  [3.7],    [7.4],   [12],   [*4*],    [*4.5*],  [7.5],   [6.5],
    [Turn],      [22.0],   [*5.2*],  [11.6],   [139.9],  [*3.3*],  [36.6],   [95.7],  [*1*],  [69],    [48.4],   [*13.7*],[21.0],
     [Recovery],  [17.3],   [*5.4*],  [6.1],    [60.9],   [*3.8*],  [11.1],   [80.6],  [*0*],  [42],    [30.8],   [12.4],  [*8.9*],
  )
HorizonNet cuts turn RMSE by ~47% $(22.0 -> 11.6 "m")$ and recovery RMSE by ~65% $(17.3 -> 6.1 "m")$, and the turn NEES by ~4x $(139.9 -> 36.6)$ 
#heading(level: 2, outlined: false, numbering: none)[Future Work] #label("orgf9f859a")
#enum(enum.item(1)[Conformal Prediction  \u{2d} Fit a decision tree onto HorizonNet\u{27}s state space. Partition the state space as seen in Marques & Berenson\u{27}s OCULAR paper.],
enum.item(2)[Distributed multi\u{2d}node fusion \u{2d} Test on taking peer tracks from other nodes with appropriate basis transformations.],
enum.item(3)[Perform ensemble network training properly \u{2d} Diversify the data\u{2f}network family so that disagreement correlates with error.],
enum.item(4)[Multi\u{2d}target tracking \u{2d} The network does not have the ability to track multiple objects. Extend the network to perform this.],
enum.item(5)[Train on episodic schedules rather than continuous trajectories],
)
#heading(level: 2, outlined: false, numbering: none)[Appendix A \u{2d} Using autograd to find the Jacobian] #label("orge30b858")
For nonlinear Kalman filters, finding the Jacobian is necessary to find P at a given t (locally linearizing the equation).

We know, 
$ g(s) = F_("CT") (hat(omega)(s, T)) s $

where g(s) is the transition function.

To find $P_"new"$,

$ P_"new" = F P_"old" F^T + Q $

To find F we localize $g(s)$ at s (since at small intervals g(s) is linear),

$ F := (partial g) / (partial s) bar.v_s $

Technically, we do have $(partial g) / (partial s)$ due to the backward pass.

We get, 

$ F = F_"CT" (hat(omega)) + [(partial F_"CT") / (partial omega) s] (partial hat(omega)) / (partial s) $
If we fix $hat(omega)$ we get,

$ F = F_"CT"(hat(omega)) $

The real reason why this failed and made the model overconfident is because we are now using the model\u{27}s own partial derivative and treating it as truth rather than anything grounded in physical dynamics. Hence why we reached a NEES score of $10^4$
#heading(level: 2, outlined: false, numbering: none)[Appendix B \u{2d} Sensor Net] #label("org6132b27")
#heading(level: 3, outlined: false, numbering: none)[Design] #label("org95d9913")
A sensor\u{2d}space world model: given everything the sensors have said, predict what they say next. Latent $h = [hat(x)_(4); "ctx"_(44)]$ keeps the physical state as its first four coordinates while a GRU accumulates the rest.
#list(list.item[#text(weight: "bold", [Network.]) latent $h = [hat(x)_(4);\, "ctx"_(44)]$; GRUCell(4, 44) context; two zero\u{2d}init tanh heads (width 64) — rate head on $h$, residual head on $[h, y_w]$.])#list(list.item[#text(weight: "bold", [Input.]) state scaled by $S_"scale" = [500, 500, 20, 20]$; context fed whitened innovation $y_w = e / sqrt("diag" S)$, sensor flag, $"log"(1 + Delta t)$.])#list(list.item[#text(weight: "bold", [Predict.]) exact CT flow at $hat(omega) = W_"max" "tanh"("rate_head" (h))$, $W_"max" = 0.25 "rad/s"$;  $Q <- q_"mult" Q$ with $q_"mult" = "clip"(1 + Q_"GAIN" "tanh"(s_"ema" - 2), 1, 6)$, $s_"ema"$ \u{2d} EMA of Mahalanobis energy.])#list(list.item[#text(weight: "bold", [Update.]) classical Kalman gain; posterior nudged by bounded residual $Delta = "RES"_"BOUND" "tanh"("res_head")$, $"RES"_"BOUND" = [10, 10, 2, 2]$.])#list(list.item[#text(weight: "bold", [Training.]) op\u{2d}for\u{2d}op deployment recurrence; loss = whitened sensor NLL $+ 0.3$ state error; float64; Adam $10^-3$ to $10^-5$; clip 2.0; patience 50; fresh family each epoch.])
*A sensor-space world model:* given everything the sensors have said so far, predict what they will say next. SensorNet keeps the physical state explicit while using a learned context vector to remember recent sensor history. The physical state is the first four values of the latent; the remaining 44 values are maintained by a GRU.

- *Network.* The latent is $h = [hat(x); c]$, where $hat(x)$ is the four-dimensional physical state and $c$ is a 44-dimensional learned context. A GRU updates $c$ whenever a new measurement arrives. Two small neural-network heads read this latent: one predicts the object's turn rate, and the other produces a bounded correction to the Kalman posterior.

- *Input.* Before updating the context, each measurement is converted into a whitened innovation: how surprising the measurement is relative to the uncertainty predicted by the filter. The GRU also receives the sensor identity and the time since the previous measurement. This lets it distinguish, for example, a surprising radar measurement from a surprising EO measurement and account for irregular measurement timing.

- *Predict.* Between measurements, SensorNet uses the same coordinated-turn motion model as HorizonNet. The network predicts the turn rate, bounded to $plus.minus 0.25 "rad/s"$, and the classical filter propagates the state and covariance using that learned rate.

- *Update.* The measurement is incorporated with the classical Kalman gain. SensorNet then adds a small, bounded residual to the resulting state estimate. The residual is zero-initialised, so an untrained SensorNet starts as the classical Kalman filter rather than immediately changing its behaviour.

- *Uncertainty.* SensorNet also tracks the recent level of measurement surprise with an exponential moving average. When the measurements become consistently harder to explain, this can increase the process noise used by the filter, making the prediction less confident. In practice, this mechanism barely activated in the experiments; most of SensorNet's improvement came from its better state estimate rather than from this adaptive covariance.

- *Training.* Training follows exactly the same event-by-event recurrence used at deployment: measurements arrive at their actual timestamps, the context is updated, the filter predicts and updates, and SensorNet is trained on the resulting predictions. The main loss measures how well the model predicts the next sensor measurement, with a smaller term encouraging the physical state estimate to remain accurate. Training uses fresh simulated trajectories each epoch.
Both\u{2d}modality results on the seed\u{2d}7 scenario:

#table(
  columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto, auto),
  align: center,
  table.header(
    table.cell(rowspan: 2)[**],
    table.cell(colspan: 3)[*RMSE [m]*],
    table.cell(colspan: 3)[*NEES*],
    table.cell(colspan: 3)[*Out-of-band %*],
    table.cell(colspan: 3)[*Coast @ T=2s [m]*],
    [CV-KF], [IMM], [SensorNet],
    [CV-KF], [IMM], [SensorNet],
    [CV-KF], [IMM], [SensorNet],
    [CV-KF], [IMM], [SensorNet],
  ),
  [Straight],  [*3.4*],  [3.7],    [3.6],    [*2.2*],  [*2.2*],  [6.8],    [*7.4*],  [12],   [27],    [*4.5*],  [7.5],   [6.2],
  [Turn],      [22.0],   [*5.2*],  [7.3],    [139.9],  [*3.3*],  [16.9],   [95.7],   [*1*],  [64],    [48.4],   [*13.7*],[16.0],
  [Recovery],  [17.3],   [*5.4*],  [*4.5*],  [60.9],   [*3.8*],  [9.6],    [80.6],   [*0*],  [42],    [30.8],   [12.4],  [*8.7*],
)
SensorNet is the most accurate learned tracker on the mean: turn RMSE $7.3$ (vs IMM $5.2$, CV-KF $22.0$) and recovery RMSE $4.5$ (best of all five). Its turn NEES ($16.9$) stays well above IMM's $3.3$ -- the gain is the mean's improvement, not calibrated $P$ (the surprise thermostat barely opens, $q_"mult" <= 1.30$); it also pays a straight NEES bill ($2.2 -> 6.8$).
#heading(level: 2, outlined: false, numbering: none)[Appendix C \u{2d} Passive RF Fusion] #label("org0d579fe")
The fusion performs marginally better than standard EO\u{2b}Radar. The chosen sensors are too information\u{2d}rich for passive RF to meaningfully contribute.
#heading(level: 3, outlined: false, numbering: none)[Results] #label("orge808a41")
Concrete numbers (RMSE \u{2f} NEES \u{2f} coast\u{40}2s [m], seed\u{2d}7):
#table(
  columns: (auto, auto, auto, auto),
  align: center,
  table.header([Segment], [HNet (eo+radar)], [horizonnet-rf (eo+radar+rf)], [horizonnet-rf (rf-only)]),
  [Straight], [3.7 / 3.7 / 6.5], [3.8 / 3.9 / 6.4], [126.2 / 54.3 / 140.6],
  [Turn], [11.6 / 36.6 / 21.0], [12.0 / 41.1 / 22.4], [277.3 / 81.8 / 276.4],
  [Recovery], [6.1 / 11.1 / 8.9], [5.8 / 10.5 / 8.6], [158.9 / 254.3 / 106.7],
)
