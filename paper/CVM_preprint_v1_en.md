# CVM: Continuous Vector Models for Language and Physical Signals — A Prototype, Negative Results, and an Open Agenda

**Wanqing Xiong**  
Gandong University, Fuzhou, Jiangxi, China  
2571341282@qq.com

> **Preprint v1 (2026-12-18). Not peer reviewed.**
> This version reports the project status as of 2026-12-18. It is not a journal-accepted version.
> Code, public-safe data, figures, and version history: <https://github.com/shingflash/CVM>.
> The paper places completed, separately verifiable results in Part I and open, not-yet-achieved directions in Part II.

## Abstract

Large language models (LLMs) use discrete tokens as their basic units, whereas physical sensor signals are continuous, multi-rate, and conditioned on actions. CVM (Continuous Vector Model) explores a simple but expensive idea: make the token itself a continuous vector rather than a discrete vocabulary id, and try to share this interface between language and physical signals.

This work reports exploratory prototypes in two directions. On the language side, R1-CV turns a frozen DeepSeek-R1-Distill-Qwen-1.5B into a continuous-vector input/output model: a text block is encoded into a 1,536-dimensional unit vector by the frozen R1, and the model predicts the next vector directly without a softmax vocabulary. On the physical side, we built the Spark (STM32F407) testbed and collected LED-to-camera, IMU, ambient-light/proximity, temperature/humidity, audio, and dual-camera data, together with causal normalization, equal-bit controls, a minimal cross-domain transfer matrix, and a preregistered predictability test.

The results contain both positive interface evidence and informative negative results. On the induction-copy task, R1-CV reaches 65.8% top-1 accuracy (an MLP on the same data reaches 1.2%), showing that a pretrained attention stack can perform token-level computation over continuous-vector sequences. However, on real text, next-chunk prediction does not beat the MLP (cosine 0.173 vs 0.176), and neither learned decoding nor general language benchmarks improve. On the physical side, continuous tokens are learnable under an action-conditioned objective; but under the causal early_z100 protocol the best neural R² (0.6528) is below closed-form ridge_window (0.7149), equal-bit comparisons show a small advantage only at 8 bits, a 3×3 transfer matrix has only one robust cross-domain edge (M→V), and a 144-point preregistered predictability study finds no representation metric that stably exceeds trivial baselines such as data volume. An independent dual-camera calibration supports a geometric scale consistency at roughly the 1–2% level. The first closed-loop control attempt was blocked by an uncontrollable camera autofocus and did not pass the stable-tracking criterion.

We do **not** claim that CVM is a foundation model, that a five-domain benchmark is complete, that transfer gains are predictable, that an end-to-end control loop is working, or that these results are top-venue ready. The value of this work is that it turns the idea of continuous-vector tokens into reproducible interfaces, data, protocols, and failure records, and states falsifiable next experiments.

**Keywords:** continuous representations; continuous tokens; JEPA; world models; physical interaction; sensors; closed-loop control; negative results; reproducibility.

---

# Part I. What has been completed and can be checked

## 1 Introduction

Language models split words into discrete tokens and predict the next token id with a softmax vocabulary. This interface is enormously successful for text, but it becomes awkward with physical signals: signals are continuous, sampled at different rates, have phase and noise, and are conditioned on actions; discretization can discard temporal detail; actions, state, and language need not live in the same representation space.

The CVM question is: if the token is not a discrete vocabulary id but a continuous vector, can the model still do sequence computation, prediction, and cross-modal use? This is not merely a longer embedding. The key difference is that input, hidden representation, and output may all be continuous vectors; discrete symbols appear only at the necessary periphery (e.g., a text vocabulary, characters, or controller commands).

We follow two lines:

1. **Language: R1-CV.** A frozen R1 encodes a 12-token text block into a 1,536-dimensional unit vector; only LoRA and input/output adapters are trained; the model predicts the next block's vector; a nearest-neighbor bank or a learned decoder maps vectors back to text. This asks whether continuous vectors can enter the attention computation of a pretrained language model.
2. **Physical signals: the Spark testbed.** WS2812 LEDs provide programmable actions; a camera, IMU, ALS/PS, and temperature/humidity sensor provide continuous signals. We run action-conditioned prediction, causal normalization, equal-bit continuous/discrete controls, cross-domain transfer, and predictability tests. This asks whether continuous tokens can be learned on physical signals, how they compare with closed-form baselines, and whether transfer can be predicted before training.

In addition, we completed independent dual-camera calibration (1218g) and built a minimal online control loop; however, the **control validation did not pass**.

The structure puts completed work first: Sections 2–3 describe background and principles; Section 4 describes the data platform; Section 5 reports results that have been completed and checked; Section 6 lists directions that have not been achieved but may be possible; Sections 7–8 discuss limitations and conclusions.

### Contributions and non-claims

- **Interface-level proof of concept.** R1-CV shows that a frozen language model can accept and emit continuous vectors directly, and can execute token-level sequential computation on a carefully constructed induction-copy task. At the same time, next-chunk prediction, learned decoding, and general-capability experiments give clear negative results.
- **A reproducible physical dataset and protocol.** Ten LED-to-camera rounds, IMU/ambient-light/temperature-humidity/audio/dual-camera data, calibration, normalization, equal-bit and preregistered protocols, and a six-domain data manifest.
- **A set of honest negative results.** Continuous tokens do not give a free accuracy gain; closed-form ridge is stronger on several tasks; only one robust cross-domain edge was found; representation-geometry metrics are not shown to predict cross-domain gain.
- **Engineering feasibility records.** LED online-control firmware, UVC exposure locking, watchdog behavior, and the blocking failure are recorded so that later control experiments can reuse or correct them.
- **Non-claims.** CVM is not a foundation model; the five-domain experiment is not complete; continuous tokens are not everywhere superior to discrete tokens or ridge; transfer gains are not predictable; and no closed-loop robotic control has been achieved. None of these is supported by the data.

## 2 Background and related work

**JEPA and latent prediction.** The Joint Embedding Predictive Architecture (JEPA) proposed by LeCun advocates prediction in representation space rather than pixel reconstruction or discrete-token generation; a joint-embedding predictive architecture uses a target encoder and a predictor and must address representation collapse (LeCun, 2022). I-JEPA applies the idea to image representation learning, and V-JEPA / V-JEPA 2 extend it to video and try to use the predictive world model for planning (Assran et al., 2023; Bardes et al., 2024; Assran et al., 2025). CVM is aligned in spirit with JEPA in caring about prediction in continuous representation space. However, this work **is not JEPA**: R1-CV uses a fixed target encoder (frozen R1) and an MSE objective, with no EMA target encoder and no JEPA anti-collapse mechanism. Calling it JEPA would be misleading.

**World models and continuous signal models.** World Models and Dreamer-style methods compress an environment into latent variables, learn dynamics in latent space, and plan there (Ha & Schmidhuber, 2018). Closer to this work are attempts to unify multi-rate sensor signals as continuous tokens. Industrial and physiological signal foundation models (e.g., FISHER's modeling of sampling rates and B[FM]^2's continuous-time modeling) show that multi-rate and continuous nature are central issues for signal foundation models (FISHER, arXiv:2507.16696; B[FM]^2, arXiv:2606.20812). These references are recorded from our internal literature notes and still need final venue-format verification.

**Discrete tokens, continuous tokens, and information.** Discrete VQ/RVQ stabilizes autoregressive training, but it introduces a quantization bottleneck. Continuous/latent tokens avoid discretization, but they may collapse to the mean, require a learned decoder, and do not automatically deliver higher information density. The equal-bit comparison in this paper (continuous quantized tokens vs discrete VQ at the same bit budget) is a controlled test of this point. We also used representation-similarity measures such as CKA as candidates for predictability (Kornblith et al., 2019), but the result is negative.

**Related work and our relationship to it.** The language-side R1-CV experience, the physical side's causal normalization, equal-bit controls, and minimal transfer matrix form a small-scale "measure before claiming" project. We deliberately do not adopt external claims as our own results; unverified links are kept only in Section 6.

## 3 CVM principles

![CVM continuous-vector interface](figures/fig1_cvm_concept.png)

*Figure 1. The CVM interface: language-side R1-CV and physical-side continuous-vector/action-conditioned prediction. The two sides are still validated separately; language tokens have not yet been connected to the physical predictor.*

### 3.1 Continuous-vector token

Let a window from one modality be x_t (e.g., one second of image ROI, 30 frames of brightness, a 12-token text block, or a 100 Hz IMU window). An encoder E_θ maps it to a continuous vector:

> z_t = E_θ(x_t) ∈ R^d, usually L2-normalized to ||z_t|| = 1.

A sequence consists of z_1, ..., z_T; a predictor F_φ takes the history (and optionally actions a_t) and predicts future vectors:

> ẑ_{t+1} = F_φ(z_{≤t}, a_{≤t}).

A decoder D_ψ (a retrieval bank, a linear readout, or a learned network) maps ẑ back to text blocks, sensor values, or control commands. The central point is that the model does not need to pass through a discrete-vocabulary softmax. This does not mean continuous tokens are automatically better; the bottleneck has merely moved from the vocabulary to the encoder/predictor/decoder.

### 3.2 R1-CV on the language side

Text blocks are encoded by a frozen R1; the last hidden state at the last position is mean-subtracted using the training-set mean and made unit-norm, giving a 1,536-d z. R1-CV adds LoRA r=16 on R1's q/k/v/o and input/output adapters, and outputs ẑ. Training minimizes MSE(ẑ, z), equivalent to 2(1−cos) for unit vectors. Text appears only at two ends: text→vector at the input and vector→text at the output (we mainly use a nearest-neighbor bank and a small learned decoder).

This differs from adding a soft prompt to an LLM: in R1-CV the interface replaces the discrete identity of the token, and the prediction target is a continuous vector, whereas a soft prompt just adds extra context. R1-CV still uses the LLM skeleton because attention is the pretrained R1; that is why it may benefit from pretraining and may also be limited by language priors.

### 3.3 Physical side: action-conditioned prediction and normalization

The Spark physical loop predicts the brightness of the next 0.5 seconds (15 frames) given past brightness/action history and the known future action sequence:

> ẑ_{t+h} = F_φ(z_{≤t}, a_{≤t+h}).

Here the action is a known LED level sequence, so this is not a control policy; it is training an action-conditioned world model. To become a control output, a policy or planner must choose actions for a target — that is Part II.

**Normalization is a central confound for cross-round and cross-position evaluation.** We compared three statistics:

- `round_z`: mean and variance estimated from the whole round; transductive/oracle, not deployable online;
- `per_action_z`: statistics estimated per action level;
- `early_z100`: mean and variance estimated only from the first 100 P frames of each round; causal and deployable online.

Main results report `early_z100`; `round_z` is only an upper bound. Equal-bit comparisons explicitly distinguish continuous quantized tokens (B-bit budget) from discrete VQ tokens at the same B-bit budget, while recording non-capacity-matched baselines such as `discrete_super_b16` to avoid a budget sleight of hand.

### 3.4 Evaluation discipline

- Use leave-one-round-out (LOO) and multiple seeds to represent cross-round variation; never report a single-seed result alone.
- Pre-register C3/C4 protocols before looking at results; keep the protocols in the repository.
- Keep negative results: do not turn a failure into "infeasible", and do not present `round_z` as deployment.
- Baselines must include persistence, closed-form ridge, and no-action/shuffled-action controls; without them, a "gain" from continuous tokens does not stand.

## 4 Physical testbed and data

### 4.1 Hardware

- **Board:** Spark One / STM32F407-RT-Spark, RT-Thread; onboard ICM20608 IMU, AP3216C (ALS/PS/IR), AHT20 (temperature/humidity); WS2812 ring, 19 LEDs, plus 30 external LEDs.
- **Actuator:** LED levels (P, 0–4) and color states (S), controlled by the acquisition script or online commands; control experiments use the online PWM `P,<0..255>` added in v7 firmware.
- **External sensors:** USB camera (PC, 30 fps, manual exposure; a phone camera ~10 fps added for 1218g), PC microphone (48 kHz).
- **Synchronization:** serial and camera frame timestamps are recorded on the same PC; serial includes IMU/ALS/PS/T-H/LED state.

### 4.2 Data and privacy

`data/` contains the public version of derived data (10 rounds of camera ROI/features/serial records, dual-camera calibration JSON/NPZ, M1 and temperature-pilot records, etc.); full raw files and privacy fields are documented in `data/manifest/DATASET_MANIFEST.md`. **Raw camera video, room imagery, roommate audio, raw phone logs, and local private chat blocks** are not in the public repository: they contain environmental and personal information, and their size exceeds practical GitHub limits. We retain the field descriptions, statistics, and hashes so that reproduction can be done under appropriate permissions.

Table 1. Sensor domains and current task status.

| Domain | Hardware / signal | Rate | Actions / perturbations | Current status |
|---|---|---|---|---|
| Vision (V) | PC camera ROI brightness/centroid | 30 fps | LED P/S states, hand occlusion | 10 rounds; used by C2/C3 |
| Mechanics (M) | ICM20608 acceleration/gyro | 100 Hz | 12-slot protocol actions | label2/label5; used by C3 |
| Light/proximity (L) | AP3216C ALS/PS/IR | 10 Hz | LED, hand | collected; onboard ALS is almost unresponsive to the onboard LED strip |
| Temperature/humidity (T/H) | AHT20 | 1 Hz | wet hand, breath | pilot signals; formal task incomplete |
| Audio (A) | PC microphone + headphones/buzzer | 48 kHz | playback/synthetic tones | 60 s speech + synthetic QPSK; underpowered |
| Text (additional) | R1-CV text-block vectors | chunk level | none | 2,400 chunks; private corpus not public |

**An important observation:** the onboard ALS does not respond to its own LED level (lux correlation −0.018), and the IR raw maximum is 4 with range always 0. "Self-light sensing" therefore cannot replace an external camera; a physical multimodal loop needs external sensors rather than a weak onboard channel treated as a valid signal.

## 5 Completed results

### 5.1 R1-CV: a continuous-vector text interface

The total trainable parameter count of R1-CV is 8.94 M (LoRA 4.36 M + adapters 4.72 M, about 0.58% of the 1.54 B base). The two language tasks are summarized in Table 2.

Table 2. R1-CV language results.

| Task | Metric | R1-CV | Same-data MLP | Reading |
|---|---|---:|---:|---|
| Induction copy (W=8: find a repeating vector and copy its successor) | top-1 text hit | **65.8%** | 1.2% | Pretrained attention can execute token-level sequence computation over continuous vectors |
| Real-chat next-block prediction | val cosine | 0.173 | 0.176 | No win; semantic prediction remains weak |
| Real-chat next-block prediction | top-1 retrieval | 0 | 0 | Small-sample effect (480 validation windows), but not hidden |

The same batch of experiments also shows: original R1 held-out NLL 4.526 → R1-CV 4.761 (ppl 92.4 → 116.9); MMLU/C-Eval/ARC/HellaSwag all near the 25% chance line, with no general-capability improvement. In the learned-decoder experiment, Stage A (reconstructing real vectors) reaches token accuracy ~8.1% and exact block hit 0.8%; Stage B/C with R1-CV outputs are worse (token accuracy ~4%, top-1 0).

**Conclusion:** the continuous-vector interface is feasible, and R1's attention can operate on continuous-vector sequences; but "the interface is trainable" does not imply "semantic capability improves". R1-CV is currently an interface proof of concept, not a usable continuous-vector language model.

![R1-CV induction copy and next-block prediction](figures/fig2_r1cv_results.png)

*Figure 2. R1-CV language results. Left: induction-copy top-1 accuracy. Right: real-chat next-block validation cosine. R1-CV's induction-copy advantage is clear; its next-block prediction does not beat the same-data MLP.*

**Reusing R1-CV on the physical loop.** The same continuous-vector I/O was also applied to the camera-to-LED physical loop. The bank consists of 45 continuous tokens (40 frame tokens: 8 brightness buckets × 5 action levels, plus 5 action tokens), each a frozen R1 last-hidden representation of short text, mean-subtracted and L2-normalized. The input is the past W=30 frames, with action and frame tokens interleaved; the next-frame token is supervised at action-token positions, and inference rolls out 15 steps. Validation R² is 0.8308–0.8516 and orig2 R² is 0.6590–0.6925; closed-form ridge_window reaches 0.718 on orig2, so R1-CV still does not beat ridge. Dist is about 0.55 (ridge 0.602); far/close fail due to brightness/exposure distribution shift. In sample efficiency, n=250 reaches 0.648 orig2 (full 0.662), versus 0.394 for an earlier discrete 75-token model and 0.516 for latent d=8. This supports a sample-efficiency signal for the continuous interface, but does not support "it is already a controller" or "it beats the best closed-form baseline".

### 5.2 Causal action-conditioned physical prediction (C2)

The main table uses `early_z100` (causal, deployable online), with 240 neural runs and 10 ridge folds, all 10-fold LOO; the `round_z` oracle table is only an upper bound. Results (test R²) are in Table 3.

Table 3. C2 causal main results (early_z100, LOO).

| Group | Bits/token | Tokens | Mean R² | Cross-fold sd |
|---|---:|---:|---:|---:|
| cont_float | 256 | 1 | 0.6528 | 0.2212 |
| cont_quant_b8 | 8 | 1 | 0.5043 | 0.2600 |
| cont_quant_b16 | 16 | 1 | 0.6130 | 0.2082 |
| cont_quant_b32 | 32 | 1 | 0.6379 | 0.2156 |
| discrete_vq_b8 | 8 | 1 | 0.4633 | 0.2170 |
| discrete_vq_b16 | 16 | 2 | 0.5935 | 0.2586 |
| discrete_vq_b32 | 32 | 4 | 0.6439 | 0.2130 |
| discrete_super_b16 | 16 | 1 | 0.5040 | 0.1954 |
| ridge_window | 8640 | 0 | **0.7149** | 0.1506 |

Paired fold statistics (average 3 seeds per fold, then pair across the 10 folds): at B=8, continuous − VQ = **+0.0410** (9/10 positive, p_t = 0.0270); at B=16 = **+0.0194** (6/10, p_t = 0.3326); at B=32 = **−0.0060** (3/10, p_t = 0.1140). Continuous B=16 versus the non-capacity-matched `discrete_super_b16` is +0.1090 (10/10 folds), but this baseline has 601,879 parameters and is not capacity-matched. Action ablation has been completed only for oracle: ignoring or shuffling actions reduces R² to about 0.16–0.19; the causal neural no-action/shuffle versions are not complete, so the oracle ablation must not be presented as causal evidence.

**Conclusion:** continuous tokens are learnable (cont_float 0.6528), but on this task:
- at low bit budgets there is a small advantage over discrete VQ (B=8), it is not significant at B=16, and it is gone at B=32;
- all neural groups remain below closed-form `ridge_window` (0.7149);
- the task is closer to a smooth "action → brightness" mapping where a closed-form linear model is strong, not a case where more model capacity automatically wins.

![C2 causal main table](figures/fig3_c2_causal_results.png)

*Figure 3. C2 causal (early_z100) test R². Neural groups do not exceed the closed-form ridge_window baseline (dashed line).*

### 5.3 Minimal three-domain transfer matrix (C3)

A shared causal TCN was trained at a unified 10 Hz token rate, d=8, history length L=30. G(S→T) = 1 − MSE_{S→T}/MSE_scratch. The 3×3 matrix (seed mean) is in Table 4.

Table 4. C3 transfer matrix, G(S→T).

| Source \ Target | → V | → M | → A |
|---|---:|---:|---:|
| V | 0.2000 | 0.0040 | 0.0118 |
| M | **0.1308** | 0.1123 | 0.0532 |
| A | 0.0547 | 0.0786 | −0.0013 |

Only M→V is a robust positive cross-domain transfer (3/3 seeds, range 0.1175–0.1517, test windows n=1874); V→M is even below the shuffled-source control (0.0040 < 0.0188). The audio pretraining segment has only 330 windows and the test only 60 windows; A→A fails (−0.0013), and A→V/A→M each have 1/3 negative seeds, i.e., they are underpowered. V→V and M→M are within-domain baselines, not cross-domain transfer. This is **not** a "five-domain structural transfer matrix" and certainly not 5×5.

![C3 minimal transfer matrix](figures/fig4_c3_transfer_matrix.png)

*Figure 4. Minimal three-domain transfer matrix. Only M→V is robust across seeds.*

### 5.4 Preregistered cross-domain predictability test (C4)

There are 144 setting-seed points (6 settings × 3 seeds × 9 ordered domain pairs; d=16 is infeasible, and some A-domain settings lack probe windows), with 13 preregistered candidate metrics and 8 trivial baselines. Main results:

- Strongest candidate **MI_KSG: Spearman ρ=+0.452**; strongest trivial baseline **source_data_volume: ρ=+0.414**; bootstrap 95% CIs overlap substantially, with a point difference of about 0.038.
- CKA_lin / CKA_top8 / CKA_raw have ρ of about +0.036 / +0.067 / +0.015; the preregistered hypothesis that representation similarity predicts transfer is not supported.
- Data volume itself (source_data_volume) is significant (p=0.0018, q=0.0072), indicating that source data volume is a major confound between domain pairs.
- Under the preregistered decision rule, no candidate metric stably exceeds all trivial baselines on held-out domain-pair ranking.

**Conclusion:** this is a negative result. We do not select metrics after the fact and do not attribute CKA's failure to "not enough tuning"; it means that, on this dataset and setting, "using label-free representation geometry to predict transfer gain" did not hold.

![C4 predictability](figures/fig5_c4_predictability.png)

*Figure 5. C4 preregistered predictability test: |Spearman ρ| with transfer gain G for candidate metrics and trivial baselines. The strongest candidate does not separate from the data-volume baseline.*

### 5.5 Dual-camera calibration (1218g) and physical failure boundaries

This is a methods/data asset rather than a core language/transfer claim, but it is a prerequisite for a physical closed loop:

- independent checkerboard intrinsics for the two cameras (PC: 200 views, RMS 0.293 px; phone: 436 views, RMS 0.368 px; principal point fixed, k3=0);
- fixed intrinsics, undistorted observations, and no pose constraints on 1218g: median reprojection 1.50 px; R[2,2] = −0.0384; world-trajectory bbox 17.1×22.0×14.4 cm;
- a triangular-ruler short-edge scale anchor of 7.230 cm (known 7.15 cm, +1.1%); propagated through the PC intrinsic split-half drift, scale consistency is conservatively used at the **1–2% order**, and we do not claim better;
- the close/far rounds expose camera saturation and distance dynamic-range compression: 96–99% of pixels saturate in the close round, and brightness dynamic range is compressed in the far round; all models drop substantially. These are physical failure boundaries, not something "more tuning" can fix.

![1218g world track](figures/fig6_dual_1218g_world_track.png)

*Figure 6. Dual-camera 1218g world track (208 inlier pairs). The track is shown for state-estimation methodology; the raw images and room environment are not released.*

### 5.6 Summary of results

Table 5. Claim–evidence–status summary.

| Claim | Evidence | Status |
|---|---|---|
| Continuous-vector interface is trainable | R1-CV; induction copy 65.8% vs 1.2% | ✅ Interface/mechanism level |
| Continuous-vector sequences support token-level computation | Induction-copy task | ✅ Small task |
| Continuous tokens are better than discrete tokens | Equal-bit: only a small B=8 advantage | ⚠️ Conditional/limited |
| Continuous tokens beat closed-form ridge | C2: 0.6528 vs 0.7149 | ❌ Not established |
| R1-CV interface transfers to a physical loop | val 0.83–0.85, orig2 0.66–0.69; sample-efficiency signal | ⚠️ Signal, but below ridge |
| Five-domain unified benchmark | Only V/M/A have usable tasks | ❌ Not established |
| Structural transfer matrix | Only M→V is robust | ❌ Not established |
| Transfer gain is predictable from representation metrics | C4 preregistered negative | ❌ Not established |
| Dual-camera absolute scale | independent intrinsics + scale anchor ≈1–2% | ✅ Methods level; limited |
| Sensor→CV→control loop | M1 failed; no robotic arm | ❌ Not established |
| CVM is a foundation model | no LLM/scale controls | ❌ Do not claim |

---

# Part II. What has not been achieved but may be possible

## 6 Open problems and next steps

### 6.1 Closed-loop control and robotic arm

**What was not achieved:** M1a (LED target-brightness closed loop) did not pass the "stable tracking" acceptance criterion; M1b (continuous-vector controller comparison) has not started; no robotic-arm control experiment has been performed. M1's engineering results include: v7 firmware supports 30 Hz `P,<0..255>` online commands and a 1 s watchdog; after UVC exposure locking, static frame-to-frame std drops to about 0.05–0.11 gray; command echo latency is about 20–25 ms, PWM-step first-frame response about 33 ms, and watchdog about 1.05–1.07 s. However, the camera's internal autofocus cannot be disabled through UVC/DirectShow; brightness changes alter sharpness and ROI statistics, so target steps stall or lose stability in downward segments. Existing data therefore cannot be used to claim a working control loop.

**What may be possible:** after replacing the camera with a fixed-focus or manual-focus USB camera, the M1a stable-tracking and latency tests can be rerun directly; once the LED loop is stable, add a MeArm or a single servo for slow catching. The hypothesis to test is whether, with the same data, actuator, and task, a continuous-vector policy/world model produces a repeatable control advantage over PID, visual servoing, ridge, and discrete-token policies. The metrics should be success rate, tracking error, latency, and recovery from perturbations, not next-frame R².

### 6.2 Temperature/humidity: preliminary signal

In the current pilots: **breath** produced peaks of about +3.64 / +3.80 %RH in two repeats (peaks about 9–11 s after action); a **wet hand directly over the AHT20 (U8)** for 60 s produced +1.14 %RH and +0.18 g/m³ (about 7σ/4σ) in one repeat. An earlier "hand placed above the board" negative was confirmed to be misalignment and is not used as evidence. For a valid C1 temperature/humidity domain, we need at least 3/3 repeats of a unified action, same-round dry-hand/empty controls, round-wise splits, and comparisons to persistence/ridge/continuous tokens. This is a low-cost candidate for a fourth domain, but it is not yet an established result.

### 6.3 Five domains and a 5×5 transfer matrix

The only domains with usable tasks are currently vision, mechanics, and audio; audio at 60 s remains underpowered; light lacks a response to its own LEDs; and temperature/humidity has no formal task. A "five-domain unified benchmark" requires:

- temperature/humidity: a formal action protocol and ≥5 rounds of repeats;
- light: controlled stimuli (phone screen, lamp, occlusion) or an explicit redefinition of the domain as external light/camera flux;
- audio: at least 10–30 minutes of controlled data;
- unified token rate, d, action semantics, budget, and statistics;
- until then, do not write "five-domain", "5×5", or "structural transfer matrix".

### 6.4 JEPA-style continuous-vector world models

R1-CV is not JEPA, and the C2 predictor is still a small model/ridge level. A concrete next step is to train an action-conditioned latent predictor with an EMA target encoder and stop-gradient anti-collapse, and to compare it on the same physical testbed with C2 brightness MSE models and ridge. Evaluation should not be reconstruction alone; it should include linear-probe state/action information, long-horizon rollout stability, small-sample/cross-device generalization, and planning performance when used as a world model.

### 6.5 Connecting CVM with LLM semantic tokens

A hypothesis that is not formalized yet but can be tested: how can LLM semantic tokens and sensor continuous vectors work in one model? One standard path is to project sensor tokens into LLM soft tokens / cross-attention conditions. Another is a "semantic-conditioned convolution/frequency fusion" idea discussed in this project but not implemented: use semantic-token embeddings to learn a modulator, generate a temporal kernel, and convolve it with the sensor waveform to obtain fused tokens. Its plausibility, causality, information loss, and comparison with cross-attention/FiLM are all unproven. Before writing it into a paper, one must define the operator (who is convolved with whom, what is the kernel, how time order is preserved), avoid convolution symmetry hiding "my action caused the change", and compare with simple baselines. We do not treat it as a result here.

### 6.6 Scale, language ability, and compute

R1-CV is only a small-base LoRA; next-block prediction, learned decoding, and general capability have not passed. Moving forward requires larger bases, more corpora/instruction data, and better decoders (e.g., training continuous→vocabulary projection with a frozen lm_head/embedding), plus strict same-scale discrete-token controls. The current 8 GB single GPU cannot test the scale hypothesis "convert DeepSeek-V4.1-Flash into a continuous-vector model"; this is not a local parameter-tuning problem.

### 6.7 Falsifiable next-experiment list

Table 6. Next experiments and failure criteria.

| Hypothesis | Minimal experiment | Failure criterion |
|---|---|---|
| H1: A continuous-vector controller beats classical/discrete baselines | Replace the camera with a manual-focus one; closed-loop comparison on the LED strip or a single servo | Not better than PID/ridge/discrete token under any task/perturbation |
| H2: Wet hand/breath forms a stable T/H task | 3 unified-action repeats + controls + LOO | 3 repeats do not agree, or do not exceed persistence |
| H3: JEPA-style latent prediction is more robust than explicit state prediction | EMA-target JEPA vs C2/ridge on the same data | No sample-efficiency/generalization/planning advantage |
| H4: Semantic-token-conditioned waveform convolution helps | Same-budget comparison with cross-attention/FiLM | No stable increment, or not causally deployable |

## 7 Discussion, limitations, and ethics

- **Scale:** one Spark board, one/two cameras, one RTX 4060 Laptop 8 GB GPU; n=1 hardware; most results use 3 seeds (some legacy results are single-seed and marked). These results do not support a "foundation model/large model" claim.
- **Data:** private audio, video, room, and chat data cannot be released; the public repository contains only derived data, numbers, and figures. Data-access and privacy boundaries need long-term maintenance.
- **Method:** R1-CV is an interface prototype rather than a complete continuous-vector language model; C2/C3/C4 are small controlled experiments; C4 is a preregistered negative; 1218g verifies only a ~1–2% scale consistency, not an independent ground truth for every coordinate axis.
- **Value of negative results:** equal-bit controls, causal normalization, closed-form ridge, trivial baselines, and preregistered metrics make slogans like "continuous tokens are better" and "transfer is predictable" hard to sustain. A negative result that saves a year of follow-up work has value.
- **No unverified citations or exaggerations:** we do not present JEPA as implemented, do not turn R1-CV's interface feasibility into general intelligence, and do not turn 1218g's ~1% into sub-centimeter absolute accuracy.
- **Ethics:** raw video/audio contain dormitory and roommate information; they were not released without authorization. AI assistance and data collection should be disclosed according to venue/platform policies.

## 8 Conclusion

CVM is worth continuing, but this work has completed only its front end and part of the controlled validation. Continuous-vector interfaces are trainable in language and can perform token-level computation over continuous-vector sequences. On physical signals, continuous tokens can learn action-conditioned prediction, but on the current tasks they lose to closed-form ridge, the equal-bit advantage is limited, and cross-domain transfer and predictability lack strong evidence. A true sensor→CV→control closed loop has not passed acceptance. Publishing these results, code, data boundaries, and failures is more useful than packaging an incomplete story as a "foundation model".

---

# Declarations

- **Funding:** This research received no specific funding.
- **Competing interests:** The author declares no competing interests.
- **Use of AI tools:** Generative AI tools were used extensively for most of the code implementation, data analysis, and manuscript drafting. The author directed the project, performed the physical experiments, reviewed the results, and takes full responsibility for the accuracy and integrity of the content. AI tools are not authors and cannot take responsibility.
- **License:** This preprint is released under CC BY 4.0.

# Reproducibility and code organization

- **Paper figures:** `python paper/make_figures.py` (matplotlib; reads `data/multimodal_1218g/dual_1218g_world_track_final.npz` and `code/c3/results_c4_prediction.json`).
- **Language R1-CV:** `code/r1_cv/` (`r1_cv.py`, `r1_cv_induction.py`, `decoder_exp.py`, `REPORT.md`, result JSONs); the private chat-block corpus `chunks.json` is not public.
- **Physical C2:** `code/c2/` (`C2_CAMERA_REPORT.md`, `results_c2_camera_early_z100.json`, `c2_paired_stats.json`).
- **C3/C4:** `code/c3/` (`C3_TRANSFER_REPORT.md`, `C4_PREDICTABILITY_REPORT.md`, `results_c4_prediction.json`, `c4_metrics.py`).
- **Physical data:** `data/camera_selfex/`, `data/sensor_mechanical/`, `data/multimodal_1218g/`, `data/m1/`, `data/temp_pilot/`, `data/manifest/`.
- **Firmware/tools:** `code/firmware/`, `code/tools/`; firmware v5/v6/v7 and notes are retained.
- **Notes:** many scripts contain local absolute paths (`C:\Users\25713\...`); reuse requires replacing paths/ports/camera indices. The release boundary for full raw data is defined in `data/manifest/DATASET_MANIFEST.md`.

# References

1. Y. LeCun. *A Path Towards Autonomous Machine Intelligence*. 2022.
2. M. Assran et al. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*. CVPR 2023.
3. Q. Bardes et al. *V-JEPA: Latent Video Prediction for Visual Representation Learning*. 2024. arXiv:2404.13501.
4. M. Assran et al. *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*. 2025. arXiv:2506.09985.
5. D. Ha, J. Schmidhuber. *World Models*. 2018. arXiv:1803.10122.
6. DeepSeek-AI. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. 2025. arXiv:2501.12948.
7. DeepSeek-AI. *DeepSeek-R1-Distill-Qwen-1.5B* (model weights).
8. S. Kornblith et al. *Similarity of Neural Network Representations Revisited*. ICML 2019.
9. FISHER: *arXiv:2507.16696* (multi-sampling-rate industrial signal foundation model; checked in internal literature notes).
10. B[FM]^2: *arXiv:2606.20812* (EEG continuous-time flow-matching model; checked in internal literature notes).

> This is Preprint v1. Preprint entries in the reference list still need to be checked against final venue formats before formal submission. Unverified web claims are not included as references.
