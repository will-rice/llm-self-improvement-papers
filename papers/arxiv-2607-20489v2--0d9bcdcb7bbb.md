---
identifier: arxiv:2607.20489v2
title: "EvoSQL: Memory-Augmented Critic-Generator Co-Evolution for Text-to-SQL"
authors:
  - Jiawei Zhou
  - Jianwei Wang
  - Chenyu Zhou
  - Chaojian Shi
  - Ming Dong
  - Kai Wang
published: "2026-06-04T14:21:19+00:00"
url: https://arxiv.org/abs/2607.20489v2
source: arxiv
doi: null
arxiv_id: 2607.20489v2
categories:
  - cs.AI
  - cs.DB
---

# EvoSQL: Memory-Augmented Critic-Generator Co-Evolution for Text-to-SQL

Jiawei Zhou Affiliation:  Fudan University Affiliation:  Shanghai AI Lab
   Jianwei Wang Chenyu Zhou ^(†)^(†)thanks: Corresponding Authors.
Email: [jianwei.wang1@unsw.edu.au](mailto:jianwei.wang1@unsw.edu.au)
(Jianwei Wang) and [w.kai@sjtu.edu.cn](mailto:w.kai@sjtu.edu.cn) (Kai
Wang) Affiliation:  Shanghai Jiao Tong University Affiliation: 
University of New South Wales    Chaojian Shi Affiliation:  Fudan
University    Ming Dong Affiliation:  Wuhan University of Technology   
Kai Wang ¹¹footnotemark: 1 Affiliation:  Shanghai Jiao Tong University

###### Abstract

Text-to-SQL has advanced rapidly with large language models, but complex
database queries still require reasoning beyond one-shot generation,
including multi-step decomposition, execution-based diagnosis, and
targeted correction. We present EvoSQL, a co-evolution framework that
formulates SQL synthesis as an iterative interaction between a generator
and a critic. EvoSQL maintains a contextualized candidate memory,
verifies SQL candidates with both execution signals and LLM-based
critique, and updates its memory through utility-guided aggregation. To
strengthen the underlying generator–critic pair, we further introduce a
Self-Distillation Policy Optimization (SDPO) fine-tuning stage that
injects execution-aware supervision into modern coding LLM backbones.
Experiments on Spider and BIRD show that EvoSQL consistently improves
open-source models over Maj@16 baselines, with particularly large gains
on BIRD-Dev, ranging from +1.37% for Qwen3-4B to +9.19% for
Qwen2.5-Coder-3B. SDPO initialization further improves selected
backbones on Spider-Test and BIRD-Dev. These results suggest that
memory-grounded co-evolution is an effective path toward more reliable
and generalizable Text-to-SQL systems. Code is available at
[https://github.com/valleysprings/EvoSQL](https://github.com/valleysprings/EvoSQL).

## 1 Introduction

Text-to-SQL (Text2SQL), also known as Natural Language to SQL, enables
users to query relational databases using natural language,
substantially lowering the barrier to data access and analysis (Hong et
al., 2024). With the rise of large language models (LLMs), modern
Text2SQL systems have rapidly advanced along multiple directions,
including schema-aware modeling and schema linking (Li et al., 2023a;
Cao et al., 2024), content-aware retrieval and schema selection (Talaei
et al., 2024), and test-time correction or multi-step prompting
pipelines (Pourreza and Rafiei, 2023).

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/figure-1.svg)

Figure 1: Paradigms for Text2SQL. (A) Self-Consistency: sample many
candidates and select by majority/critic. (B) Self-Refine: Iteratively
critique and revise a single candidate. (C) Self-Evolve: Aggregates SQL
candidates across generations, then performs majority voting. (D)
Co-Evolve (Ours): Multi-round population evolution with contextualized
episodic memory (store/load), where a critic provides reusable diagnoses
and an aggregator performs targeted updates, followed by greedy
selection.

Despite these successes, existing Text2SQL systems still face
significant bottlenecks when reasoning over complex database scenarios
(e.g., multi-hop reasoning, nested queries). Current SOTA methods can be
roughly divided into two families: prompt-based inference-time methods
and learning-based optimization methods.

##### Prompt-based methods

Prompt-based methods improve off-the-shelf LLMs mainly at inference time
without explicitly updating the underlying model. Single-agent pipelines
typically rely on in-context generation, self-consistency, or
self-refinement, where one model samples, critiques, and revises SQL
candidates through prompting (Gao et al., 2023; Dong et al., 2023;
Pourreza and Rafiei, 2023). Multi-agent pipelines further decompose
Text2SQL into specialized roles such as planning, schema exploration,
generation, and verification, or allocate test-time compute across
multiple reasoning paths before selecting by agreement or preference
(e.g., MAC-SQL, ReFoRCE, CHASE-SQL) (Wang et al., 2024; Deng et al.,
2025; Pourreza et al., 2024). These methods increase structural
diversity and enable iterative correction, but their search process is
usually governed by fixed prompt templates, fixed candidate budgets, or
heuristic role interactions. This creates two challenges on complex
schemas: first, they lack difficulty-aware control, wasting compute on
easy cases while providing insufficient exploration for hard ones;
second, without effective contextualized memory, they often forget
previous failure modes, revisit the same erroneous conditions, or
oscillate between superficially plausible SQL variants. As a result,
prompt-based multi-agent methods may still drift or spend substantial
budget on unfocused corrections in complex scenarios.

##### Learning-based methods

Learning-based methods instead improve Text2SQL models by updating their
parameters or policies. Most existing Text2SQL optimization is still
_single-turn_: supervised fine-tuning learns from curated or synthesized
SQL data, such as OmniSQL (Li et al., 2025a); iterative self-training
distills pseudo-labeled rationales or high-confidence solutions back
into the model, such as STaR-SQL (He et al., 2025); and RL with
verifiable rewards (RLVR) directly optimizes execution-grounded
correctness, with SQL-R1 as a representative (Ma et al., 2025). While
effective, these methods are optimized to produce a complete SQL query
in one generation step, with only limited post-hoc aggregation such as
self-consistency. For hard queries, however, correctness often requires
localized semantic guidance, trial-and-error execution feedback, and
critique-driven revision to determine whether a candidate condition is
valid. Moreover, RLVR may further induce *diversity collapse* (Yue et
al., 2025), where the policy converges to a narrow family of SQL
structures that are locally optimal under the reward, reducing
exploration of alternative but valid reasoning routes. Beyond
single-turn learning, emerging multi-turn optimization paradigms such as
recursive self-aggregation aim to evolve a population by aggregating
candidates across generations (Venkatraman et al., 2025). However,
multi-turn optimization remains largely unexplored for Text2SQL and is
inherently challenging, owing to the unique complexity of the task, such
as tight schema grounding, execution feedback, and structured candidate
refinement. How to leverage multi-turn experience for informed and
continuously improving SQL generation remains an open challenge.

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/figure-2.webp)

Figure 2: Online inference-time workflow of EvoSQL. (A) The generator
elicits parallel SQL candidates from the question, schema, hints and
M-shot candidates from memory (Round 1+). (B) A two-stage verifier
combines deterministic execution feedback with LLM-based critique to
score and diagnose candidates. (C) The resulting memory stores verified
candidates and summaries, which are used for utility-guided payload
sampling, aggregation, and final SQL selection.

To address this gap, we propose EvoSQL, a novel Co-Evolving SQL
Generation Framework, as illustrated in Figure 2. Unlike prompt-only
orchestration methods (Wang et al., 2024; Deng et al., 2025; Pourreza et
al., 2024) or learning-based single-turn optimization methods (Li et
al., 2025a; He et al., 2025; Ma et al., 2025), our approach couples a
generator and a critic in a multi-round evolutionary process, where SQL
candidates first undergo dual-stage verification, are then
utility-ranked for selection, and are finally improved through
aggregation over selected candidates with contextualized memory.

Specifically, we design a Co-Evolution mechanism in which SQL candidates
are first verified through execution signals and critic feedback, then
selected according to their utility, and finally aggregated into
improved candidates with support from an episodic memory of scored
experiences. To ensure both diversity and search stability, we integrate
execution information into the selection process, guiding evolution
toward logically consistent and executable solutions. For hard samples
where the LLM critic may not provide sufficient feedback to effectively
guide exploration, we also study an induction-oriented Self-Distillation
Policy Optimization (SDPO) for strengthening SQL synthesis before
inference-time Co-Evolution.

Main contributions are summarized as follows:

- •
  We propose EvoSQL, a Co-Evolving Text-to-SQL framework that introduces
  memory-augmented multi-round candidate evolution for SQL generation.
- •
  EvoSQL combines execution feedback, critic-guided refinement,
  utility-based selection, episodic memory, and early stopping to
  efficiently explore and aggregate diverse SQL candidates.
- •
  We study an induction-oriented SDPO stage that distills
  execution-aware preference signals into post-trained backbones,
  improving SQL synthesis and revision on challenging queries.
- •
  Experiments on Spider and BIRD demonstrate consistent gains over
  Maj@16 baselines, while ablations and sensitivity analyses confirm the
  effectiveness and robustness of the proposed Co-Evolution mechanism.

## 2 Related Work

##### Current Text-to-SQL paradigms

Recent advances in large language models (LLMs) have substantially
propelled Text-to-SQL (or NL2SQL) systems (Katsogiannis-Meimarakis and
Koutrika, 2023; Hong et al., 2024). Existing methods typically improve
different stages of the Text-to-SQL pipeline. Schema-aware methods focus
on schema linking, schema pruning, and structural encoding to better
align user questions with tables and columns (Li et al., 2023a);
decomposition-based methods break complex questions into simpler
sub-problems or intermediate representations (Gu et al., 2023a; Gu et
al., 2023b; Gan et al., 2021; Wolfson et al., 2020; Eyal et al., 2023;
Gao et al., 2022; Li et al., 2024); and post-processing methods use
execution feedback, self-correction, or consistency-based selection to
repair or select SQL candidates (Liu et al., 2025; Pourreza and Rafiei,
2023; Wang et al., 2024; Gao et al., 2023; Dong et al., 2023; Li et al.,
2025a).

Learning-based Text-to-SQL systems further adapt LLMs through supervised
fine-tuning, synthetic data construction, or reinforcement learning.
SFT-based approaches can improve in-domain accuracy, but they often
depend on static training distributions and may generalize poorly to
unseen schemas or database-specific reasoning patterns (Pourreza and
Rafiei, 2024; Fu et al., 2023; Wang et al., 2019; Lei et al., 2024).
More recently, RLVR-style methods such as SQL-R1 (Ma et al., 2025) use
execution correctness as a verifiable reward, enabling SQL models to
acquire stronger reasoning and error-recovery behaviors than standard
SFT. However, most existing learning-based methods still optimize a
single-turn generator: the model is trained to produce a complete SQL
query in one pass, and inference-time improvement is usually limited to
resampling, voting, or shallow correction. As a result, they do not
explicitly maintain reusable candidate-level diagnoses, nor do they
couple a generator and a critic in a multi-round Co-Evolution process.

##### Multi-turn Self-Evolution and Self-Distillation for code agents.

Beyond Text-to-SQL, recent work on code-centric reasoning has shown that
executable environments can serve as effective feedback sources for
improving LLM agents. In Self-Evolution and some Self-Play paradigms,
models iteratively propose solutions, interact with an environment,
receive outcome-level feedback, and improve their future behavior
through reinforcement learning or trajectory-level selection (Guo et
al., 2025; Huang et al., 2025; Zhao et al., 2025). This line of work is
especially effective for code tasks because compilers, interpreters,
unit tests, and execution traces provide objective signals for both
correctness checking and error diagnosis.

A related trend studies multi-turn interaction as a mechanism for
building more robust agentic systems. Self-Evolution and recursive
aggregation methods maintain populations of candidate solutions and
improve them across rounds via selection, recombination, or
self-aggregation (Novikov et al., 2025; Lange et al., 2025; Venkatraman
et al., 2025). Tool-integrated RL further trains agents to discover
stable interaction protocols with external tools or environments,
improving long-horizon reasoning and tool use (Jiang et al., 2025; Jin
et al., 2025; Li et al., 2025b; Wang et al., 2025). Meanwhile,
self-distillation policy optimization methods (Hübotter et al., 2026;
Zhao et al., 2026) and GRPO-based variants (Li et al., 2026) aim to
transfer stronger trajectories, verifier feedback, or teacher
preferences back into the policy, thereby improving the model’s ability
to plan, revise, and recover from errors across interaction rounds.

Together, these works suggest that executable feedback and multi-turn
interaction can substantially improve code-oriented reasoning. Building
on this insight, EvoSQL instantiates Co-Evolution for Text-to-SQL by
combining generator–critic interaction, execution feedback, candidate
memory, and an optional SDPO alignment.

## 3 Problem Formulation

Given a natural-language question $`x`$, its associated gold SQL query
$`q`$, a database schema
$`\mathcal{S}=(\mathcal{T},\mathcal{C},\mathcal{R})`$ containing tables,
columns, and foreign-key relations, and a database instance
$`\mathcal{D}`$, the goal of NL2SQL is to generate an executable SQL
query $`\hat{q}`$ whose execution outcome matches that of the ground
truth $`q`$. Formally, a prediction is correct if

```math
\displaystyle\operatorname{Exec}(\hat{q}\mid\mathcal{D},\mathcal{S})\equiv\operatorname{Exec}(q\mid\mathcal{D},\mathcal{S}) \tag{1}
```

and the overall objective is to maximize execution correctness over the
evaluation set.

To improve inference-time performance, we consider a multi-round
test-time scaling procedure. At round $`t`$, a generator
$`\mathcal{M}_{\theta}`$ produces a candidate SQL query

```math
\displaystyle q_{(i,t)}\sim\mathcal{M}_{\theta}(\cdot\mid x,\mathcal{D},\mathcal{S},k_{(i,t)}), \tag{2}
```

where $`k_{(i,t)}`$ denotes the available mutation context (or few-shot
payloads) at round $`t`$. For the initial round, $`k_{(i,1)}`$ is empty;
for later rounds, $`k_{(i,t)}`$ may additionally include information
derived from previously generated candidates.

Each candidate is then processed by an execution module, which produces
a deterministic execution record

```math
\displaystyle e^{d}_{(i,t)}:=\operatorname{Exec}(q_{(i,t)}|\mathcal{D},\mathcal{S}), \tag{3}
```

where $`e^{d}_{(i,t)}`$ may include the execution result, execution
status, and runtime error messages.

Second, an LLM-based critic $`\mathcal{M}_{\phi}`$ produces a structured
critique conditioned on the question, schema, candidate query, and
execution record:

```math
\displaystyle e^{p}_{(i,t)}\sim\mathcal{M}_{\phi}(\cdot\mid x,\mathcal{D},\mathcal{S},q_{(i,t)},e^{d}_{(i,t)}). \tag{4}
```

This critique includes a rubric score vector (e.g., syntax, schema
consistency, logical correctness, and completeness) and optional
mutation instructions.

## 4 Methodology

### 4.1 Framework Overview

We propose EvoSQL (Co-Evolution-based Text2SQL), a Text2SQL-oriented
test-time harness that wraps a base SQL generator with execution,
critique, memory, and selection modules. Rather than replacing existing
Text2SQL models, EvoSQL is designed to be model-agnostic: a single-turn
optimized model, such as an SFT- or RLVR-trained generator, can be
directly plugged into the harness and further evolved at inference time.
The core online process is shown in Figure 2; an optional offline SDPO
alignment stage can further improve the generator with execution-aware
aggregation feedback.

Compared with execution-only Self-Evolution, which mainly reuses
previously generated candidates and database feedback, EvoSQL introduces
an explicit critic–generator Co-Evolution loop. The critic does not
generate SQL; instead, it diagnoses candidate programs based on
deterministic execution. These diagnoses are converted into calibrated
utilities and reusable memory, allowing the generator to perform
targeted revision rather than unconstrained resampling. This additional
critic role is the key distinction from Self-Evolution: it provides
clause-level guidance, filters misleading executable queries, and helps
decide when further evolution is unnecessary.

The online workflow follows three steps. First, EvoSQL performs an
elicitation step, where the generator samples multiple initial SQL
candidates for the given question and schema. Second, each candidate is
executed and then evaluated by the critic; the resulting execution
records, scores, and a round summary are stored in the candidate memory.
Third, in later rounds, EvoSQL retrieves high-utility and informative
candidates from memory as few-shot payloads, asks the generator to
synthesize improved SQL candidates, and repeats verification, memory
update, and utility-based selection until early stopping or the round
budget is reached. Finally, the best candidate based on the utility
score is selected from the accumulated memory.

### 4.2 Multi-Round Episodic Memory

For each problem, EvoSQL maintains a memory pool
$`\mathcal{Q}=\{\hat{q}_{(i,t)}\mid i\in[K],\ t\in[T]\}`$, where $`K`$
denotes the sampling number per round and $`T`$ denotes maximal evolving
rounds.

#### 4.2.1 Utility function for Payload Selection

##### Execution-grounded verifier as candidate priority

Execution feedback is precise for catastrophic failures (syntax error,
schema error, timeout, empty set) but insufficient to rank semantically
close candidates that all execute. We therefore use an LLM-based
critic/verifier $`\mathcal{M}_{\phi}`$ that parses $`c^{t}_{i}`$ and
emits either a single scalar score or a vector of rubric scores. Let
$`\mathbf{s}_{(i,t)}`$ denote the returned scores and
$`m=|\mathbf{s}_{(i,t)}|`$ for this candidate. We first compute a raw
score by averaging multiple rubric dimensions, or by directly using the
single score when only one dimension is returned:

```math
\displaystyle s_{\text{raw}}(q_{(i,t)})=\begin{cases}\frac{1}{m}\sum_{\ell=1}^{m}s_{(i,t),\ell},&m>1,\\
s_{(i,t),1},&m=1.\end{cases} \tag{5}
```

To prevent ungrounded over-confidence, we calibrate with execution-based
caps:

```math
\displaystyle\text{Conf}(q_{(i,t)})=\begin{cases}-1,&e^{d}_{(i,t)}\in\mathcal{E}_{\text{invalid}}\\
0,&e^{d}_{(i,t)}\in\mathcal{E}_{\text{none}}\\
s_{\text{raw}}(q_{(i,t)}),&\text{otherwise}\end{cases} \tag{6}
```

Specifically, invalid SQL is suppressed and should be refined only if
all candidates are invalid, and empty outputs are explicitly
down-weighted.

Multi-round refinement must balance exploration (trying diverse
structures, such as alternative joins and nesting) and exploitation
(refining promising hypotheses). EvoSQL instantiates this balance
through a time-aware utility and a consistency bonus.

##### Time-discounted utility and consistency bonus

For each current timestamp $`t`$, we rank all candidates stored in
$`\mathcal{Q}_{\leq t}`$ based on the given utility (Fig. 2). Let
$`q_{(i,t^{\prime})}`$ denote a candidate whose latest occurrence
timestamp is $`t^{\prime}\leq t`$. If the same SQL string appears again
in a later round, we update $`t^{\prime}`$ to its latest occurrence
rather than treating the older copy as a separate fresh candidate. The
utility is defined as

```math
\displaystyle U_{t}(q_{(i,t^{\prime})}) \displaystyle=\gamma^{(t-t^{\prime})}\cdot\mathrm{Conf}(q_{(i,t^{\prime})}) \tag{7}
```

```math
\displaystyle+\lambda_{\mathrm{cons}}\cdot\mathrm{Cons}_{t}(q_{(i,t^{\prime})}), \tag{8}
```

where $`\gamma\in(0,1]`$ down-weights stale candidates while preserving
alternative paths, and $`\mathrm{Cons}_{t}(q_{(i,t^{\prime})})`$
functions as a majority-based bonus. Specifically,

```math
\displaystyle\mathrm{Cons}_{t}(q_{(i,t^{\prime})})=\log\big(1+N_{t}(q_{(i,t^{\prime})})\big),
```

where $`N_{t}(q_{(i,t^{\prime})})`$ is the number of candidates in
$`\mathcal{Q}_{\leq t}`$ that share the same execution result as
$`q_{(i,t^{\prime})}`$ and have confidence of at least $`\tau`$. This
term increases when multiple high-confidence candidates agree on the
same execution outcome.

We then sample candidates from the append-only pool
$`\mathcal{Q}_{\leq t}`$ according to their utility:

```math
\displaystyle\mathbb{P}(q_{i}\mid\mathcal{Q})=\frac{\exp\!\left(U(q_{i})/\kappa\right)}{\sum_{q_{j}\in\mathcal{Q}}\exp\!\left(U(q_{j})/\kappa\right)}, \tag{9}
```

where $`\kappa>0`$ controls the exploration–exploitation trade-off. We
sample $`M`$ candidates as payload $`k_{(i,t)}`$.

#### 4.2.2 Early Stopping

We stop refinement once the candidate pool exhibits both high confidence
and stable execution outcomes. Let
$`\mathcal{B}_{t}=\operatorname{TopK}(\mathcal{Q})`$. Concretely, at
timestamp $`t`$, we terminate early if there exists an execution outcome
$`r^{*}`$ such that

```math
\displaystyle\frac{\left|\left\{q\in\mathcal{B}_{t}:d(q)=r^{*},\ \mathrm{Conf}(q)\geq\tau\right\}\right|}{\left|\mathcal{B}_{t}\right|}\geq\pi^{\star}, \tag{10}
```

where $`\pi^{\star}`$ is the stopping ratio. To produce the final SQL,
we select the execution cluster with the top utility score from
$`\mathcal{Q}`$.

### 4.3 Co-Evolution Fine-tuning with Rich Feedback

Our Co-Evolution framework couples a Generator $`\mathcal{M}_{\theta}`$
that proposes SQL candidates with a Critic $`\mathcal{M}_{\phi}`$ that
diagnoses semantic and execution-level errors. Here, we apply an offline
SQL-oriented SDPO stage mainly to strengthen SQL synthesis. Using SQL-R1
data (Ma et al., 2025), we construct privileged teacher signals from the
gold SQL $`q`$ and its execution result
$`e^{d}=\operatorname{Exec}(q\mid\mathcal{D},\mathcal{S})`$, and distill
this execution-aware supervision into the model.

#### 4.3.1 Objective Alignment

The offline alignment focuses on the induction side, i.e., evolving the
generator on SQL synthesis. For each SQL-R1 training instance, we take
the natural-language question, schema, database, gold query, and the
gold query’s execution result as the supervision tuple. The generator is
trained to predict SQL tokens directly under the original problem
context, while the teacher additionally observes the correct query and
its execution output.

##### SQL-Induction Construction

For a training SQL trajectory $`\hat{q}`$ and each SQL-token prefix
$`\hat{q}_{<\ell}`$, we define the student and teacher next-token
distributions as

```math
\displaystyle P_{\ell}^{S} \displaystyle=\mathcal{M}_{\theta}^{S}(\cdot\mid x,\mathcal{D},\mathcal{S},\hat{q}_{<\ell}) \tag{11}
```

```math
\displaystyle P_{\ell}^{T} \displaystyle=\mathcal{M}_{\theta}^{T}(\cdot\mid x,\mathcal{D},\mathcal{S},\hat{q}_{<\ell},q,e^{d}) \tag{12}
```

where $`q`$ and
$`e^{d}=\operatorname{Exec}(q\mid\mathcal{D},\mathcal{S})`$ are
privileged signals available only to the teacher during offline
alignment. We then apply logit-level on-policy distillation:

```math
\displaystyle\mathcal{L}_{\mathrm{SDPO}}^{\mathrm{SQL}} \displaystyle:=\mathbb{E}_{\mathcal{T}}\Bigg[\frac{1}{|\hat{q}|}\sum_{\ell=1}^{|\hat{q}|}\mathrm{KL}\big(P_{\ell}^{S}\,\|\,\operatorname{sg}(P_{\ell}^{T})\big)\Bigg], \tag{13}
```

where $`\mathcal{T}`$ denotes the offline alignment data and
$`\operatorname{sg}(\cdot)`$ denotes the stop-gradient operator. Thus,
SDPO transfers the teacher’s execution-aware preference into next-token
SQL prediction.

## 5 Experiments

### 5.1 Setup

##### Evaluation Benchmarks

We evaluate EvoSQL on two widely used NL2SQL benchmarks: Spider (Yu et
al., 2018) (dev/test) and BIRD (Li et al., 2023b) (dev only). Spider
contains 10,181 questions paired with 5,693 complex SQL queries over 200
databases, while BIRD consists of 12,751 NL2SQL pairs across 95
databases.

##### Metric

We report _Execution Accuracy_ (EX). Prediction $`\hat{q}`$ is counted
as correct if it is executable and its denotation matches the gold query
$`q`$. EX is computed as the number of correct predictions divided by
the total number of examples. We enforce a 30-second timeout with
single-core execution for each query on both Spider and BIRD.

For all methods, we use an identical schema serialization to ensure
input integrity and fair comparison. The input sequence concatenates the
question and the database schema formatted as CREATE TABLE statements,
augmented with column attribute descriptions and representative values
following prior work (Talaei et al., 2024; Li et al., 2025a; Yang et
al., 2024; Rajkumar et al., 2022).

##### Compared Settings

Our primary focus is to compare _evolution at inference time_. We
therefore establish strong model-specific baselines and then measure
gains brought by EvoSQL. (i) Maj@16 denotes the backbone model’s
best-effort decoding baseline using _self-consistency_ with majority
voting where $`K{=}16`$. (ii) EvoSQL (Base) runs our full test-time
evolution framework on the same backbone, using the same schema input
format and candidate budget. (iii) EvoSQL (SDPO) further applies SDPO
fine-tuning to selected base backbones before running EvoSQL.

##### Implementation Details

We evaluate four backbone settings: Coder-3B, Coder-7B, Qwen3-4B, and
SQL-R1 (Ma et al., 2025). For inference, we sample $`16`$ SQL candidates
with temperature $`0.8`$ and keep at most $`3`$ evolution rounds, since
additional rounds yield diminishing marginal gains.

In EvoSQL (SDPO), we only fine-tune two base backbones, Coder-3B and
Qwen3-4B. We use a two-stage SDPO procedure: the first stage extracts
execution feedback $`e^{d}`$, and the second stage applies SDPO to
refine the model. We train on a 5k-example selection set derived from
the SQL-R1 SynSQL-5k set (Ma et al., 2025).

##### Environment

All experiments are conducted on Ubuntu 22.04 LTS with 128 Intel CPU
cores, 1 TB of system memory, and 4 NVIDIA H200 GPUs.

### 5.2 Main Results

#### 5.2.1 Performance on Main Benchmarks

Table 1 reports the strict execution accuracy (EX) on Spider-Dev,
Spider-Test, and BIRD-Dev. Under the same Maj@16 sampling budget, EvoSQL
(Base) consistently improves all four backbones across all three
benchmarks, indicating that the gain is not tied to a specific model
family. The improvement is especially clear on BIRD-Dev, where EvoSQL
obtains +9.19 EX for Coder-3B and steady gains for stronger backbones,
including +1.44 for Coder-7B, +1.37 for Qwen3-4B, and +1.49 for SQL-R1.
This suggests that critic-guided Co-Evolution is particularly useful for
harder database-grounded queries where majority voting alone is
insufficient.

|               |            |            |             |           |
| ------------- | ---------- | ---------- | ----------- | --------- |
| Setting       | Backbone   | Spider-Dev | Spider-Test | BIRD-Dev  |
| Maj@16        | Coder-3B   | 76.40      | 76.01       | 51.24     |
|               | Coder-7B   | 80.08      | 81.23       | 61.60     |
|               | Qwen3-4B   | 84.53      | 82.35       | 65.19     |
|               | SQL-R1     | 83.08      | 83.74       | 65.65     |
| EvoSQL (Base) | Coder-3B   | 77.85      | 76.99       | 60.43     |
|               | $`\Delta`$ | $`+1.45`$  | $`+0.98`$   | $`+9.19`$ |
|               | Coder-7B   | 81.53      | 81.32       | 63.04     |
|               | $`\Delta`$ | $`+1.45`$  | $`+0.09`$   | $`+1.44`$ |
|               | Qwen3-4B   | 84.82      | 82.95       | 66.56     |
|               | $`\Delta`$ | $`+0.29`$  | $`+0.60`$   | $`+1.37`$ |
|               | SQL-R1     | 83.46      | 84.63       | 67.14     |
|               | $`\Delta`$ | $`+0.38`$  | $`+0.89`$   | $`+1.49`$ |
| EvoSQL (SDPO) | Coder-3B   | 76.02      | 79.41       | 60.89     |
|               | $`\Delta`$ | $`-0.38`$  | $`+3.40`$   | $`+9.65`$ |
|               | Qwen3-4B   | 82.88      | 84.07       | 67.08     |
|               | $`\Delta`$ | $`-1.65`$  | $`+1.72`$   | $`+1.89`$ |

Table 1: Strict execution accuracy (%) on Spider and BIRD benchmarks.
For both EvoSQL (Base) and EvoSQL (SDPO), $`\Delta`$ denotes the
percentage-point difference relative to the corresponding Maj@16 result.

With SDPO initialization, EvoSQL further improves Spider-Test and
BIRD-Dev for the two fine-tuned backbones: +3.40/+9.65 EX for Coder-3B
and +1.72/+1.89 EX for Qwen3-4B. The slight drop on Spider-Dev suggests
that SDPO may bias the model toward harder execution-aware correction
patterns, which do not uniformly benefit easier queries. Additional
results are reported in Appendix C.2.

#### 5.2.2 Performance on Multi-Turn Co-Evolution

Table 2 compares the first-round Co-Evolved prediction with the final
Co-Evolved prediction. Overall, the final prediction improves over T1 by
$`+1.37`$ points on average, with gains of $`+2.56`$, $`+0.39`$, and
$`+1.17`$ points on Spider-Dev, Spider-Test, and BIRD-Dev, respectively.

| Backbone | Round      | Spider-Dev | Spider-Test | BIRD-Dev  |
| -------- | ---------- | ---------- | ----------- | --------- |
| Coder-3B | T1         | 74.47      | 76.71       | 55.28     |
|          | T3         | 77.85      | 76.99       | 60.43     |
|          | $`\Delta`$ | $`+3.38`$  | $`+0.28`$   | $`+5.15`$ |
| Coder-7B | T1         | 78.82      | 80.53       | 63.75     |
|          | T3         | 81.53      | 81.32       | 63.04     |
|          | $`\Delta`$ | $`+2.71`$  | $`+0.79`$   | $`-0.71`$ |
| Qwen3-4B | T1         | 82.11      | 83.37       | 66.82     |
|          | T3         | 84.82      | 82.95       | 66.56     |
|          | $`\Delta`$ | $`+2.71`$  | $`-0.42`$   | $`-0.26`$ |
| SQL-R1   | T1         | 82.01      | 83.70       | 66.62     |
|          | T3         | 83.46      | 84.63       | 67.14     |
|          | $`\Delta`$ | $`+1.45`$  | $`+0.93`$   | $`+0.52`$ |
| Average  | T1         | 79.35      | 81.08       | 63.12     |
|          | T3         | 81.92      | 81.47       | 64.29     |
|          | $`\Delta`$ | $`+2.56`$  | $`+0.39`$   | $`+1.17`$ |

Table 2: Round-wise strict execution accuracy (%) of multi-turn
Co-Evolution. T1 denotes the first-round Co-Evolved prediction, and T3
denotes the final Co-Evolved prediction.

### 5.3 Sensitivity Analysis

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/figure-3.svg)

Figure 3: Sensitivity analysis of Co-Evolution hyperparameters. We
evaluate BIRD-Dev and Spider-Dev under a 200-example setting with
$`K=16`$ candidate samples and two backbones, Qwen3-4B and SQL-R1-7B.
Bubbles summarize repeated BIRD–Spider accuracy pairs, and curves mark
model-specific Pareto frontiers.

We further analyze the sensitivity of EvoSQL to its Co-Evolution
hyperparameters by sweeping critic variants, memory payload size,
evolution depth, consistency weighting, confidence thresholds, time
discounting, temperature, and tie-breaking rules on 200-example
Spider-Dev and BIRD-Dev subsets. The resulting accuracy pairs form
compact clusters rather than isolated optima, suggesting that the gains
of EvoSQL are not driven by a fragile hyperparameter recipe: many
substantially different settings converge to comparable Spider–BIRD
trade-offs. More importantly, the non-dominated configurations reveal a
structured backbone–dataset interaction. Qwen3-4B tends to push the
frontier toward higher Spider-Dev accuracy, whereas SQL-R1-7B attains
stronger BIRD-Dev trade-offs, indicating that Co-Evolution mainly
reallocates each backbone’s existing reasoning capacity rather than
imposing a universal optimum. We therefore adopt the default
configuration in Section 5.1 and Appendix A.2 as a balanced operating
point across benchmarks, instead of tuning a separate configuration for
each model–dataset pair. Appendix C.3 details more sensitivity analyses
for reference.

### 5.4 Ablation

We conduct ablation studies to examine whether Co-Evolution benefits
from critic-guided diagnosis and whether an additional Best-of-$`K`$
selection stage provides reliable improvements over the default greedy
utility selection.

#### 5.4.1 Comparison with Self-Evolution Counterpart

We evaluate an execution-only Self-Evolution variant that removes
LLM-critic diagnosis. Table 3 reports the comparison on BIRD-Dev, with
full Spider/BIRD results in Appendix C.4 and Table 11. Co-Evolution is
generally more reliable, especially on Coder-3B and SQL-R1, while the
margin is smaller on Qwen3-4B.

| Backbone | Self-Evolution | Co-Evolution | $`\Delta`$ |
| -------- | -------------- | ------------ | ---------- |
| Coder-3B | 54.30          | 60.43        | $`+6.13`$  |
| Coder-7B | 60.10          | 63.04        | $`+2.94`$  |
| Qwen3-4B | 66.43          | 66.56        | $`+0.13`$  |
| SQL-R1   | 64.15          | 67.14        | $`+2.99`$  |

Table 3: BIRD-Dev strict EX (%) for Self-Evolution and Co-Evolution.
$`\Delta`$ denotes Co-Evolution minus Self-Evolution.

#### 5.4.2 Add-on Best-of-$`K`$ selector

Table 4 shows that adding a final Best-of-$`K`$ selector yields only
marginal and inconsistent changes over greedy utility selection. This
suggests that most of the usable credit-assignment signal has already
been captured during Co-Evolution.

| Backbone | Selector      | Spider-Test | BIRD-Dev  |
| -------- | ------------- | ----------- | --------- |
| Coder-3B | Greedy        | 76.99       | 60.43     |
|          | Best-of-$`K`$ | 77.22       | 60.69     |
|          | $`\Delta`$    | $`+0.23`$   | $`+0.26`$ |
| Coder-7B | Greedy        | 81.32       | 63.04     |
|          | Best-of-$`K`$ | 80.67       | 63.17     |
|          | $`\Delta`$    | $`-0.65`$   | $`+0.13`$ |
| Qwen3-4B | Greedy        | 82.95       | 66.56     |
|          | Best-of-$`K`$ | 83.14       | 67.01     |
|          | $`\Delta`$    | $`+0.19`$   | $`+0.45`$ |
| SQL-R1   | Greedy        | 84.63       | 67.14     |
|          | Best-of-$`K`$ | 84.35       | 67.01     |
|          | $`\Delta`$    | $`-0.28`$   | $`-0.13`$ |

Table 4: Strict EX (%) of the add-on Best-of-$`K`$ selector. $`\Delta`$
is relative to greedy utility selection.

## 6 Conclusion

We introduced EvoSQL, a Co-Evolution framework for Text2SQL that
integrates generation, execution, critique, memory, and utility-based
selection into an iterative refinement loop. Overall, EvoSQL
consistently outperforms strong Maj@16 baselines on Spider-Dev,
Spider-Test, and BIRD-Dev across multiple open-source backbones. The
round-wise results demonstrate clear benefits from iterative evolution:
the utility signal identifies high-quality candidates early, and later
rounds further correct errors left by the initial generation. The
sensitivity analysis shows that the framework remains robust under
different hyperparameter settings. Ablations further show that
critic-guided Co-Evolution is more reliable than execution-only
Self-Evolution. Overall, these findings suggest that EvoSQL offers a
practical inference-time scaling approach for Text-to-SQL by combining
execution-grounded feedback with contextualized candidate memory,
improving generation reliability while better leveraging the native
strengths of different backbones.

## Limitations

Despite the progress made by EvoSQL on Co-Evolution for NL2SQL, this
study still has the following limitations:

##### Bounded test-time evolution.

Although EvoSQL performs multi-round refinement, its evolution is still
largely problem-local. The candidate memory is maintained for each input
instance and is reset after inference, which means that errors, useful
critiques, or schema-specific repair patterns discovered on earlier
queries are not persistently reused by later queries. This design avoids
uncontrolled memory growth and reduces context pressure, but it also
limits EvoSQL from becoming a truly online-evolving Text2SQL system.
Moreover, the memory–retrieval–selection loop is inherently discrete and
non-differentiable. As a result, directly applying RLVR-style end-to-end
optimization to the full system is difficult: execution, critique,
memory update, and utility-based selection must be optimized in stages,
which may be suboptimal and increases engineering complexity.

##### Critic calibration and credit assignment.

A second bottleneck lies in critic initialization and score calibration.
EvoSQL relies on the critic to assign useful credit to partially correct
or repairable candidates, but cold-start critics, especially smaller
LLMs, can produce poorly calibrated scores in early rounds.
Miscalibrated feedback can destabilize candidate filtering, prematurely
collapse population diversity, or over-rank syntactically plausible but
semantically wrong SQL programs. We explored several critic-driven
population sampling and re-ranking strategies, but the benefit is not
always monotonic: once the group critic and utility function have
already extracted the reliable signal from a small candidate pool,
additional critic-based selection can mostly re-rank noisy candidates
rather than provide new supervision. This suggests that stronger critic
pretraining, explicit calibration, or uncertainty-aware scoring may be
necessary for more reliable Co-Evolution.

##### Optimization cost and benchmark saturation.

Finally, scaling the full refinement harness is computationally
expensive. A heavier environment with richer execution traces, external
tools, MCP-style interaction, or detailed SQL debugging harnesses may
provide stronger supervision, but it also substantially increases token
and execution cost; in our preliminary trials, harness-based evaluation
can require on the order of billions of tokens per thousand candidate
programs. This cost makes large-scale end-to-end optimization difficult.
In addition, on stronger recent backbones such as Qwen3-series models,
additional fine-tuning on common Text2SQL benchmarks often yields only
marginal gains, likely because these models have already absorbed
substantial benchmark-adjacent SQL ability. Future work should therefore
focus on persistent cross-query memory, calibrated lightweight critics,
and lower-cost training signals that can improve difficult
out-of-distribution schemas without relying on prohibitively heavy
harnesses.

## References

- Cao et al. (2024) Z. Cao, Y. Zheng, Z. Fan, X. Zhang, W. Chen, and X.
  Bai Rsl-sql: robust schema linking in text-to-sql generation. arXiv
  preprint arXiv:2411.00073. Cited by: §1.
- Deng et al. (2025) M. Deng, A. Ramachandran, C. Xu, L. Hu, Z. Yao, A.
  Datta, and H. Zhang ReFoRCE: a text-to-sql agent with self-refinement,
  consensus enforcement, and column exploration. arXiv preprint
  arXiv:2502.00675. Cited by: §1, §1.
- Dong et al. (2023) X. Dong, C. Zhang, Y. Ge, Y. Mao, Y. Gao, J.
  Lin, D. Lou, et al. C3: zero-shot text-to-sql with chatgpt. arXiv
  preprint arXiv:2307.07306. Cited by: §1, §2.
- Eyal et al. (2023) B. Eyal, A. Bachar, O. Haroche, M. Mahabi, and M.
  Elhadad Semantic decomposition of question and sql for text-to-sql
  parsing. arXiv preprint arXiv:2310.13575. Cited by: §2.
- Fu et al. (2023) H. Fu, C. Liu, B. Wu, F. Li, J. Tan, and J. Sun
  Catsql: towards real world natural language to sql applications.
  Proceedings of the VLDB Endowment 16 (6), pp. 1534–1547. Cited by: §2.
- Gan et al. (2021) Y. Gan, X. Chen, J. Xie, M. Purver, J. R.
  Woodward, J. Drake, and Q. Zhang Natural SQL: making SQL easier to
  infer from natural language specifications. In Findings of the
  Association for Computational Linguistics: EMNLP 2021, Punta Cana,
  Dominican Republic, pp. 2030–2042. External Links:
  [Link](https://aclanthology.org/2021.findings-emnlp.174),
  [Document](https://dx.doi.org/10.18653/v1/2021.findings-emnlp.174)
  Cited by: §2.
- Gao et al. (2022) C. Gao, B. Li, W. Zhang, W. Lam, B. Li, F. Huang, L.
  Si, and Y. Li Towards generalizable and robust text-to-sql parsing.
  arXiv preprint arXiv:2210.12674. Cited by: §2.
- Gao et al. (2023) D. Gao, H. Wang, Y. Li, X. Sun, Y. Qian, B. Ding,
  and J. Zhou Text-to-sql empowered by large language models: a
  benchmark evaluation. arXiv preprint arXiv:2308.15363. Cited by: §1,
  §2.
- Gu et al. (2023a) Z. Gu, J. Fan, N. Tang, L. Cao, B. Jia, S. Madden,
  and X. Du Few-shot text-to-sql translation using structure and content
  prompt learning. Proceedings of the ACM on Management of Data 1 (2),
  pp. 1–28. Cited by: §2.
- Gu et al. (2023b) Z. Gu, J. Fan, N. Tang, S. Zhang, Y. Zhang, Z.
  Chen, L. Cao, G. Li, S. Madden, and X. Du Interleaving pre-trained
  language models and large language models for zero-shot nl2sql
  generation. corr abs/2306.08891 (2023). arXiv preprint
  arXiv:2306.08891. Cited by: §2.
- Guo et al. (2025) D. Guo, D. Yang, H. Zhang, J. Song, R. Zhang, R.
  Xu, Q. Zhu, S. Ma, P. Wang, X. Bi, et al. Deepseek-r1: incentivizing
  reasoning capability in llms via reinforcement learning. arXiv
  preprint arXiv:2501.12948. Cited by: §2.
- He et al. (2025) M. He, Y. Shen, W. Zhang, Q. Peng, J. Wang, and W. Lu
  Star-sql: self-taught reasoner for text-to-sql. arXiv preprint
  arXiv:2502.13550. Cited by: §1, §1.
- Hong et al. (2024) Z. Hong, Z. Yuan, Q. Zhang, H. Chen, J. Dong, F.
  Huang, and X. Huang Next-generation database interfaces: a survey of
  llm-based text-to-sql. arXiv preprint arXiv:2406.08426. Cited by: §1,
  §2.
- Huang et al. (2025) C. Huang, W. Yu, X. Wang, H. Zhang, Z. Li, R.
  Li, J. Huang, H. Mi, and D. Yu R-zero: self-evolving reasoning llm
  from zero data. arXiv preprint arXiv:2508.05004. Cited by: §2.
- Hübotter et al. (2026) J. Hübotter, F. Lübeck, L. Behric, A.
  Baumann, M. Bagatella, D. Marta, I. Hakimi, I. Shenfeld, T. K.
  Buening, C. Guestrin, et al. Reinforcement learning via
  self-distillation. arXiv preprint arXiv:2601.20802. Cited by: §2.
- Jiang et al. (2025) P. Jiang, J. Lin, L. Cao, R. Tian, S. Kang, Z.
  Wang, J. Sun, and J. Han DeepRetrieval: hacking real search engines
  and retrievers with large language models via reinforcement learning.
  arXiv preprint arXiv:2503.00223. Cited by: §2.
- Jin et al. (2025) B. Jin, H. Zeng, Z. Yue, D. Wang, H. Zamani, and J.
  Han Search-r1: training llms to reason and leverage search engines
  with reinforcement learning. arXiv preprint arXiv:2503.09516. Cited
  by: §2.
- Katsogiannis-Meimarakis and Koutrika (2023) G. Katsogiannis-Meimarakis
  and G. Koutrika A survey on deep learning approaches for text-to-sql.
  The VLDB Journal 32 (4), pp. 905–936. Cited by: §2.
- Lange et al. (2025) R. T. Lange, Y. Imajuku, and E. Cetin
  Shinkaevolve: towards open-ended and sample-efficient program
  evolution. arXiv preprint arXiv:2509.19349. Cited by: §2.
- Lei et al. (2024) F. Lei, J. Chen, Y. Ye, R. Cao, D. Shin, H. Su, Z.
  Suo, H. Gao, W. Hu, P. Yin, et al. Spider 2.0: evaluating language
  models on real-world enterprise text-to-sql workflows. arXiv preprint
  arXiv:2411.07763. Cited by: §2.
- Li et al. (2026) G. Li, T. Yang, J. Fang, M. Song, M. Zheng, H.
  Guo, D. Zhang, J. Wang, and T. Chua Unifying group-relative and
  self-distillation policy optimization via sample routing. arXiv
  preprint arXiv:2604.02288. Cited by: §2.
- Li et al. (2025a) H. Li, S. Wu, X. Zhang, X. Huang, J. Zhang, F.
  Jiang, S. Wang, T. Zhang, J. Chen, R. Shi, et al. OmniSQL:
  synthesizing high-quality text-to-sql data at scale. arXiv preprint
  arXiv:2503.02240. Cited by: §1, §1, §2, §5.1.
- Li et al. (2023a) H. Li, J. Zhang, C. Li, and H. Chen RESDSQL:
  decoupling schema linking and skeleton parsing for text-to-sql. In
  AAAI, Cited by: §1, §2.
- Li et al. (2023b) J. Li, B. Hui, G. Qu, B. Li, J. Yang, B. Li, B.
  Wang, B. Qin, R. Geng, N. Huo, X. Zhou, C. Ma, G. Li, K. C. C.
  Chang, F. Huang, R. Cheng, and Y. Li Can llm already serve as a
  database interface? a big bench for large-scale database grounded
  text-to-sqls. External Links: 2305.03111 Cited by: §5.1.
- Li et al. (2025b) X. Li, H. Zou, and P. Liu Torl: scaling
  tool-integrated rl. arXiv preprint arXiv:2503.23383. Cited by: §2.
- Li et al. (2024) Z. Li, X. Wang, J. Zhao, S. Yang, G. Du, X. Hu, B.
  Zhang, Y. Ye, Z. Li, R. Zhao, et al. PET-sql: a prompt-enhanced
  two-stage text-to-sql framework with cross-consistency. arXiv preprint
  arXiv:2403.09732. Cited by: §2.
- Liu et al. (2025) X. Liu, S. Shen, B. Li, N. Tang, and Y. Luo
  NL2SQL-bugs: a benchmark for detecting semantic errors in nl2sql
  translation. arXiv preprint arXiv:2503.11984. Cited by: §2.
- Ma et al. (2025) P. Ma, X. Zhuang, C. Xu, X. Jiang, R. Chen, and J.
  Guo Sql-r1: training natural language to sql reasoning model by
  reinforcement learning. arXiv preprint arXiv:2504.08600. Cited by: §1,
  §1, §2, §4.3, §5.1, §5.1.
- Novikov et al. (2025) A. Novikov, N. Vũ, M. Eisenberger, E. Dupont, P.
  Huang, A. Z. Wagner, S. Shirobokov, B. Kozlovskii, F. J. Ruiz, A.
  Mehrabian, et al. AlphaEvolve: a coding agent for scientific and
  algorithmic discovery. arXiv preprint arXiv:2506.13131. Cited by: §2.
- Pourreza et al. (2024) M. Pourreza, H. Li, R. Sun, Y. Chung, S.
  Talaei, G. T. Kakkar, Y. Gan, A. Saberi, F. Ozcan, and S. O. Arik
  Chase-sql: multi-path reasoning and preference optimized candidate
  selection in text-to-sql. arXiv preprint arXiv:2410.01943. Cited by:
  §1, §1.
- Pourreza and Rafiei (2023) M. Pourreza and D. Rafiei DIN-sql:
  decomposed in-context learning of text-to-sql with self-correction.
  arXiv preprint arXiv:2304.11015. Cited by: §1, §1, §2.
- Pourreza and Rafiei (2024) M. Pourreza and D. Rafiei DTS-sql:
  decomposed text-to-sql with small large language models. arXiv
  preprint arXiv:2402.01117. Cited by: §2.
- Rajkumar et al. (2022) N. Rajkumar, R. Li, and D. Bahdanau Evaluating
  the text-to-sql capabilities of large language models. arXiv preprint
  arXiv:2204.00498. Cited by: §5.1.
- Talaei et al. (2024) S. Talaei, M. Pourreza, Y. Chang, A. Mirhoseini,
  and A. Saberi Chess: contextual harnessing for efficient sql
  synthesis. arXiv preprint arXiv:2405.16755. Cited by: §1, §5.1.
- Venkatraman et al. (2025) S. Venkatraman, V. Jain, S. Mittal, V.
  Shah, J. Obando-Ceron, Y. Bengio, B. R. Bartoldson, B. Kailkhura, G.
  Lajoie, G. Berseth, N. Malkin, and M. Jain Recursive self-aggregation
  unlocks deep thinking in large language models. External Links:
  2509.26626, [Link](https://arxiv.org/abs/2509.26626) Cited by: §1, §2.
- Wang et al. (2019) B. Wang, R. Shin, X. Liu, O. Polozov, and M.
  Richardson Rat-sql: relation-aware schema encoding and linking for
  text-to-sql parsers. arXiv preprint arXiv:1911.04942. Cited by: §2.
- Wang et al. (2024) B. Wang, C. Ren, J. Yang, X. Liang, J. Bai, L.
  Chai, Z. Yan, Q. Zhang, D. Yin, X. Sun, and Z. Li MAC-sql: a
  multi-agent collaborative framework for text-to-sql. External Links:
  2312.11242 Cited by: §1, §1, §2.
- Wang et al. (2025) Z. Wang, K. Wang, Q. Wang, P. Zhang, L. Li, Z.
  Yang, X. Jin, K. Yu, M. N. Nguyen, L. Liu, et al. Ragen: understanding
  self-evolution in llm agents via multi-turn reinforcement learning.
  arXiv preprint arXiv:2504.20073. Cited by: §2.
- Wolfson et al. (2020) T. Wolfson, M. Geva, A. Gupta, M. Gardner, Y.
  Goldberg, D. Deutch, and J. Berant Break it down: a question
  understanding benchmark. Transactions of the Association for
  Computational Linguistics 8, pp. 183–198. Cited by: §2.
- Yang et al. (2024) J. Yang, B. Hui, M. Yang, J. Yang, J. Lin, and C.
  Zhou Synthesizing text-to-sql data from weak and strong llms. arXiv
  preprint arXiv:2408.03256. Cited by: §5.1.
- Yu et al. (2018) T. Yu, R. Zhang, K. Yang, M. Yasunaga, D. Wang, Z.
  Li, J. Ma, I. Li, Q. Yao, S. Roman, Z. Zhang, and D. Radev Spider: a
  large-scale human-labeled dataset for complex and cross-domain
  semantic parsing and text-to-sql task. In Proceedings of the 2018
  Conference on Empirical Methods in Natural Language Processing,
  Brussels, Belgium. Cited by: §5.1.
- Yue et al. (2025) Y. Yue, Z. Chen, R. Lu, A. Zhao, Z. Wang, Y. Yue, S.
  Song, and G. Huang Does reinforcement learning really incentivize
  reasoning capacity in llms beyond the base model?. In Advances in
  Neural Information Processing Systems, D. Belgrave, C. Zhang, H.
  Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen (Eds.), Vol. 38,
  Main Conference, pp. 57654–57689. External Links:
  [Document](https://dx.doi.org/10.52202/085713-1933),
  [Link](https://proceedings.neurips.cc/paper_files/paper/2025/file/537d5aa768c2d534016a4d06f87bc8fb-Paper-Conference.pdf)
  Cited by: §1.
- Zhao et al. (2025) A. Zhao, Y. Wu, Y. Yue, T. Wu, Q. Xu, M. Lin, S.
  Wang, Q. Wu, Z. Zheng, and G. Huang Absolute zero: reinforced
  self-play reasoning with zero data. arXiv preprint arXiv:2505.03335.
  Cited by: §2.
- Zhao et al. (2026) S. Zhao, Z. Xie, M. Liu, J. Huang, G. Pang, F.
  Chen, and A. Grover Self-distilled reasoner: on-policy
  self-distillation for large language models. arXiv preprint
  arXiv:2601.18734. Cited by: §2.

## Appendix A EvoSQL settings

### A.1 Online Co-evolution Algorithm

1: Question $`x`$, schema $`S`$, database $`D`$; generator
$`M_{\theta}`$; critic $`M_{\phi}`$; candidate number $`K`$; maximum
rounds $`T`$; payload size $`M`$; time discount $`\gamma`$; consistency
weight $`\lambda_{\mathrm{cons}}`$; confidence threshold $`\tau`$;
softmax temperature $`\kappa`$; early-stop threshold
$`\pi_{\mathrm{cons}}`$.

2: Final SQL prediction $`\hat{q}`$.

3: $`\mathcal{Q}_{\leq-1}\leftarrow\emptyset`$ $`\triangleright`$
Problem-local episodic memory.

4: $`H_{-1}\leftarrow\emptyset`$ $`\triangleright`$ Cumulative critic
summary.

5: $`U_{-1}\leftarrow\emptyset`$ $`\triangleright`$ No scored candidates
initially.

6: for $`t=0,1,\ldots,T-1`$ do

7:   if $`t=0`$ then

8:    $`\mathcal{C}_{t}\leftarrow\textsc{Elicit}(M_{\theta},x,S,D,K)`$
$`\triangleright`$ Sample $`K`$ initial SQL candidates with empty
payload.

9:   else

10:    for $`i=1,\ldots,K`$ do

11:
     $`\mathcal{P}_{(i,t)}\leftarrow\textsc{SoftmaxPayload}(\mathcal{Q}_{\leq t-1},U_{t-1},M,\kappa)`$
$`\triangleright`$ Sample $`M`$ memory entries as repair payload.

12:
     $`q_{(i,t)}\leftarrow\textsc{Aggregate}(M_{\theta},x,S,D,\mathcal{P}_{(i,t)},H_{t-1})`$

13:    end for

14:    $`\mathcal{C}_{t}\leftarrow\{q_{(i,t)}\}_{i=1}^{K}`$

15:   end if

16:   for all $`q_{(i,t)}\in\mathcal{C}_{t}`$ do

17:    $`e^{d}_{(i,t)}\leftarrow\mathrm{Exec}(q_{(i,t)}\mid D,S)`$
$`\triangleright`$ Execution status, result, and error log.

18:   end for

19:   if $`t=T-1`$ then

20:
   $`\mathcal{Q}_{\leq t}\leftarrow\textsc{UpdateExec}(\mathcal{Q}_{\leq t-1},\mathcal{C}_{t},\{e^{d}_{(i,t)}\}_{i=1}^{K})`$

21:
   $`\hat{q}\leftarrow\textsc{TerminalSelect}(\mathcal{Q}_{\leq t},U_{t-1})`$
$`\triangleright`$ Select by execution cluster; no terminal critic call.

22:    return $`\hat{q}`$

23:   end if

24:
  $`E^{p}_{t}\leftarrow\textsc{Critic}(M_{\phi},x,S,D,\mathcal{C}_{t},\{e^{d}_{(i,t)}\}_{i=1}^{K},H_{t-1})`$
$`\triangleright`$ Parsed critic output for all candidates.

25:   $`H_{t}\leftarrow\textsc{ParseSummary}(E^{p}_{t})`$

26:   $`\mathcal{Q}_{\leq t}\leftarrow\mathcal{Q}_{\leq t-1}`$

27:   for all $`q_{(i,t)}\in\mathcal{C}_{t}`$ do

28:    $`e^{p}_{(i,t)}\leftarrow\textsc{ParseEval}(E^{p}_{t},i)`$

29:    $`c_{(i,t)}\leftarrow\textsc{ParseConfidence}(e^{p}_{(i,t)})`$

30:
   $`\mathcal{Q}_{\leq t}\leftarrow\textsc{Update}(\mathcal{Q}_{\leq t},(q_{(i,t)},e^{d}_{(i,t)},e^{p}_{(i,t)},c_{(i,t)},t))`$
$`\triangleright`$ Update memory with the latest candidate record.

31:   end for

32:   for all $`q\in\mathcal{Q}_{\leq t}`$ do

33:
   $`N_{t}(q)\leftarrow\left|\{q^{\prime}\in\mathcal{Q}_{\leq t}:e^{d}(q^{\prime})=e^{d}(q),\;\mathrm{Conf}(q^{\prime})\geq\tau\}\right|`$

34:    $`\mathrm{Cons}_{t}(q)\leftarrow\log(1+N_{t}(q))`$

35:
   $`U_{t}(q)\leftarrow\gamma^{\,t-t(q)}\cdot\mathrm{Conf}(q)+\lambda_{\mathrm{cons}}\cdot\mathrm{Cons}_{t}(q)`$
$`\triangleright`$ Time-discounted utility with consistency bonus.

36:   end for

37:
  $`\mathcal{B}_{t}\leftarrow\mathrm{TopK}(\mathcal{Q}_{\leq t};U_{t},K)`$

38:
  $`r_{t}^{\star}\leftarrow\arg\max_{r}\left|\{q\in\mathcal{B}_{t}:e^{d}(q)=r,\;\mathrm{Conf}(q)\geq\tau\}\right|`$

39:
  $`\rho^{\mathrm{cons}}_{t}\leftarrow\frac{\left|\{q\in\mathcal{B}_{t}:e^{d}(q)=r_{t}^{\star},\;\mathrm{Conf}(q)\geq\tau\}\right|}{|\mathcal{B}_{t}|}`$

40:   if $`\rho^{\mathrm{cons}}_{t}\geq\pi_{\mathrm{cons}}`$ then

41:    break $`\triangleright`$ Early stop: candidate pool is
execution-stable.

42:   end if

43: end for

44:
$`\hat{q}\leftarrow\textsc{GreedySelect}(\mathrm{TopK}(\mathcal{Q}_{\leq t};U_{t}))`$
$`\triangleright`$ Select the highest-utility SQL from the dominant
execution cluster.

45: return $`\hat{q}`$

Algorithm 1 Online co-evolution inference in EvoSQL

##### Description.

Algorithm 1 summarizes the online co-evolution procedure used by EvoSQL.
Given a natural-language question, database schema, and database
instance, the algorithm maintains a problem-local episodic memory of SQL
candidates. The Elicit operator initializes the candidate population by
sampling independent SQL rollouts from the generator. The Critic
operator performs two-stage verification: deterministic execution first
records execution status, result, and error messages, and an LLM critic
then produces rubric scores, error diagnoses, and mutation hints. The
Utility operator converts critic scores and execution feedback into
calibrated candidate utilities, where invalid programs are suppressed,
empty-result programs are down-weighted, stale candidates are
discounted, and execution-consistent candidates receive a majority-style
bonus. Before each non-initial round, the SoftmaxPayload operator
samples memory entries according to a softmax distribution over
utilities; these entries form the few-shot repair payload for the
Aggregate operator, which synthesizes the next candidate population from
selected candidates, execution logs, critic diagnoses, and the
cumulative summary. The loop terminates when the top candidates become
sufficiently execution-consistent, or when the maximum round budget is
reached. At the terminal budget, TerminalSelect forms execution-result
clusters over all accumulated candidates, returns the highest-utility
scored member of the dominant cluster when one exists, and otherwise
returns the earliest member of a terminal-only cluster.

|                                                      |                                          |
| ---------------------------------------------------- | ---------------------------------------- |
| Hyperparameter                                       | Value / Description                      |
| Candidates per round $`K`$                           | 16                                       |
| Maximum rounds $`T`$                                 | 3                                        |
| Payload size $`M`$                                   | 4                                        |
| Critic mode                                          | Grouped critic w/ 1_score utility prompt |
| Time discount $`\gamma`$                             | 0.9                                      |
| Consistency coefficient $`\lambda_{\mathrm{cons}}`$  | 0.3                                      |
| Confidence threshold $`\tau`$                        | 8.0                                      |
| Sampling temperature $`\kappa`$                      | 1.0                                      |
| Early-stop consistency ratio $`\pi_{\mathrm{cons}}`$ | 0.90                                     |

Table 5: Co-evolving and memory-related hyperparameters of EvoSQL.

| Hyperparameter               | Value / Description                |
| ---------------------------- | ---------------------------------- |
| SDPO stage learning rate     | $`1\times 10^{-5}`$                |
| Training epochs              | 5                                  |
| Rollouts per question        | 8                                  |
| Policy loss                  | SDPO                               |
| Distillation granularity     | Top-$`K`$ logit-level distillation |
| Distillation objective       | KL divergence                      |
| Top-$`K`$ distillation       | 100 with tail bucket               |
| Teacher regularization       | EMA teacher                        |
| EMA update rate              | 0.05                               |
| Optimizer                    | AdamW                              |
| Weight decay                 | 0.01                               |
| Warmup ratio                 | 0.0                                |
| Gradient clipping            | 1.0                                |
| PPO mini-batch size          | 48                                 |
| PPO micro-batch size per GPU | 2                                  |

Table 6: Training hyperparameters of EvoSQL (SDPO).

### A.2 Co-evolution hyperparameters

Table 5 summarizes the inference-time hyperparameters used by EvoSQL.
Unless otherwise specified, all backbone models use the same
configuration. We sample $`K=16`$ SQL candidates per round and run at
most $`T=3`$ co-evolution rounds. The memory payload size is set to
$`M=4`$, so each refinement step conditions on the most useful retrieved
candidate summary rather than a large prompt payload. Candidate utility
is computed with time discounting and consistency bonus. The early-stop
threshold terminates refinement when the top candidate set becomes
execution-stable. This configuration is chosen as a balanced setting
between search depth, prompt cost, and refinement reliability.

### A.3 SDPO training recipes

Table 6 reports the hyperparameters for the additional SQL-oriented SDPO
training stage. This stage is applied only to selected base backbones
before running inference-time co-evolution. We use rollouts from the
policy model and optimize an SDPO objective with GRPO-style advantage
estimation. The distillation signal is applied at the top-$`K`$ logit
level, with a tail bucket to preserve probability mass outside the
retained logits. An EMA teacher is used for regularization, stabilizing
the privileged execution-aware supervision during training. All other
optimization settings, including AdamW, weight decay, gradient clipping,
and batch sizes, are kept fixed across the SDPO runs.

## Appendix B Case Study

### B.1 Co-Evolve Finds the Correct SQL Through Iteration

We present a BIRD case study in which EvoSQL recovers the correct SQL
only through iterative test-time co-evolution. The generator is
Qwen2.5-Coder-3B, the critic is Qwen3-4B, and each round samples
$`K=16`$ candidates with branch count $`M=4`$ for at most $`T=3`$
rounds. The critic uses the group four-score setting and evaluates the
candidates jointly; execution-equivalence clustering is not used in this
example. We report the answer selected greedily by the utility score at
each round.

The question asks: _“Please specify all of the schools and their related
mailing zip codes that are under Avetik Atoian’s administration.”_ The
gold query is a direct filter over the schools table:

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-1.svg)

This case is challenging for single-round selection because the initial
candidate pool contains no correct SQL. As shown in Table 7, all 16
Round 0 candidates fail execution. The SQL trace below further shows
that the greedy top-utility candidate hallucinates a table named
adm_acct. Since the correct program is absent from the first candidate
set, neither majority voting nor reranking the Round 0 pool can recover
the answer.

| Round | Utility     | Conf.    | Correct | Valid | Buckets    | Cumulative pool |
| ----- | ----------- | -------- | ------- | ----- | ---------- | --------------- |
| 0     | $`-1.0000`$ | $`-1.0`$ | 0       | 0     | 16 / 0 / 0 | 16 / 0 / 0      |
| 1     | $`5.0497`$  | $`10.0`$ | 11      | 12    | 4 / 1 / 11 | 26 / 12 / 11    |
| 2     | $`5.0652`$  | $`10.0`$ | 14      | 14    | 2 / 0 / 14 | 31 / 26 / 25    |

Table 7: BIRD case study for multi-round co-evolution. Buckets are
reported as invalid/low/high counts: $`-1`$ denotes invalid or failed
candidates, $`1`$–$`4`$ denote low-confidence candidates, and $`10`$
denotes high-confidence candidates. For this example, utility and
confidence bucket counts are identical. The cumulative column reports
unique SQL / valid candidates / correct candidates after each round.

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-2.svg)

The SQL trace above illustrates how the critic-guided loop changes the
candidate distribution rather than merely reordering a fixed set. In
Round 0, the selected SQL fails because it joins against the
non-existent adm_acct table. The critic identifies this schema error and
points to the administrator fields already present in schools, namely
AdmFName1 and AdmLName1. With this feedback, Round 1 generates a correct
query that filters schools by the administrator’s first and last name
and returns the required columns, School and MailZip. Round 2 further
simplifies the answer by removing unnecessary aliasing and DISTINCT,
yielding the gold-equivalent SQL.

The key observation is that EvoSQL succeeds because it creates new,
better candidates after receiving structured criticism. The correct SQL
is unavailable in Round 0, appears in Round 1, and becomes dominant by
Round 2: the number of correct candidates increases from $`0/16`$ to
$`11/16`$ and then to $`14/16`$, while the accumulated pool contains 25
correct candidates out of 48 total candidates by the end of the trace.
This demonstrates that co-evolution can turn an initially unusable
candidate set into a high-confidence solution through iterative,
execution-grounded repair.

## Appendix C Additional Experiments

### C.1 Analysis of Single-Turn Models

Table 8 summarizes the single-turn performance of representative
backbones before multi-round evolution. With $`K=16`$ samples, Avg@16
measures the mean execution accuracy over all rollouts, while All@16
requires all rollouts to be correct and thus reflects stability. Pass@16
is an oracle-style metric that requires at least one correct candidate
among the 16 samples. Maj@16 measures whether majority aggregation can
recover the correct SQL from the sampled set.

The results show that Qwen3-4B is highly stable and even surpasses the
GRPO-trained Qwen2.5-Coder-7B variant (SQL-R1) on several single-turn
metrics, suggesting that the capability of the base model plays a
critical role in subsequent test-time scaling.

| Metric  | Backbone | Spider-Dev | Spider-Test | BIRD-Dev |
| ------- | -------- | ---------- | ----------- | -------- |
| Avg@16  | Coder-3B | 56.62      | 58.25       | 28.15    |
|         | Coder-7B | 73.34      | 75.01       | 46.99    |
|         | Qwen3-4B | 82.44      | 80.80       | 62.12    |
|         | SQL-R1   | 81.33      | 82.57       | 61.51    |
| All@16  | Coder-3B | 10.74      | 13.65       | 1.43     |
|         | Coder-7B | 42.55      | 42.85       | 14.67    |
|         | Qwen3-4B | 70.31      | 69.68       | 47.07    |
|         | SQL-R1   | 67.41      | 67.96       | 38.98    |
| Maj@16  | Coder-3B | 76.40      | 76.01       | 51.24    |
|         | Coder-7B | 80.08      | 81.23       | 61.60    |
|         | Qwen3-4B | 84.53      | 82.35       | 65.19    |
|         | SQL-R1   | 83.08      | 83.74       | 65.65    |
| Pass@16 | Coder-3B | 88.59      | 89.89       | 65.91    |
|         | Coder-7B | 90.91      | 91.06       | 75.23    |
|         | Qwen3-4B | 89.94      | 87.98       | 73.73    |
|         | SQL-R1   | 90.72      | 91.66       | 77.71    |

Table 8: Single-turn execution accuracy (%) of representative backbone
models under no thinking mode. Results are reported with 16 sampled
candidates.

For each pair, we also run one independent $`K=48`$ pool to match the
maximum equivalent computing resources of EvoSQL. Table 9 shows that
Maj@32 to Maj@48 adds only 0.17 EX on average; EvoSQL exceeds Maj@48 in
7/12 settings, including all four BIRD backbones, while Majority Voting
is competitive in several Spider settings.

| Dataset     | Backbone | Maj@16 | Maj@32 | Maj@48 | $`\Delta`$ vs. 16 | $`\Delta`$ vs. 32 | $`\Delta`$ vs. 48 |
| ----------- | -------- | ------ | ------ | ------ | ----------------- | ----------------- | ----------------- |
| BIRD-Dev    | Coder-3B | 50.98  | 53.00  | 53.78  | $`+9.45`$         | $`+7.43`$         | $`+6.65`$         |
|             | Coder-7B | 62.13  | 61.99  | 62.06  | $`+0.91`$         | $`+1.05`$         | $`+0.98`$         |
|             | Qwen3-4B | 65.12  | 64.80  | 65.12  | $`+1.44`$         | $`+1.76`$         | $`+1.44`$         |
|             | SQL-R1   | 65.19  | 65.65  | 66.04  | $`+1.95`$         | $`+1.49`$         | $`+1.10`$         |
| Spider-Dev  | Coder-3B | 76.69  | 77.66  | 77.47  | $`+1.16`$         | $`+0.19`$         | $`+0.38`$         |
|             | Coder-7B | 80.56  | 81.33  | 81.72  | $`+0.97`$         | $`+0.20`$         | $`-0.19`$         |
|             | Qwen3-4B | 84.62  | 85.01  | 84.91  | $`+0.20`$         | $`-0.19`$         | $`-0.09`$         |
|             | SQL-R1   | 83.37  | 84.14  | 83.85  | $`+0.09`$         | $`-0.68`$         | $`-0.39`$         |
| Spider-Test | Coder-3B | 76.43  | 76.99  | 77.41  | $`+0.56`$         | $`+0.00`$         | $`-0.42`$         |
|             | Coder-7B | 82.63  | 82.77  | 82.72  | $`-1.31`$         | $`-1.45`$         | $`-1.40`$         |
|             | Qwen3-4B | 82.44  | 82.58  | 82.77  | $`+0.51`$         | $`+0.37`$         | $`+0.18`$         |
|             | SQL-R1   | 83.56  | 83.70  | 83.79  | $`+1.07`$         | $`+0.93`$         | $`+0.84`$         |

Table 9: Strict EX (%) under different Majority-voting sampling budgets.
Deltas denote EvoSQL (Base) minus the corresponding Maj@$`K`$.

### C.2 Complete SQL Benchmark Results

Table  10 reports the complete SQL benchmark results under relaxed
execution accuracy. Here, Strict directly compares the execution result
of the predicted SQL against the gold result. Relaxed uses the same
execution criterion but ignores column order while preserving row order.
This relaxation is useful because permuting selected columns usually
does not change the semantic answer, whereas row order can be part of
the intended result when the query contains ordering modifiers such as
ORDER BY or DESC.

|               |          |            |            |             |            |          |            |
| ------------- | -------- | ---------- | ---------- | ----------- | ---------- | -------- | ---------- |
| Setting       | Backbone | Spider-Dev |            | Spider-Test |            | BIRD-Dev |            |
|               |          | Acc.       | $`\Delta`$ | Acc.        | $`\Delta`$ | Acc.     | $`\Delta`$ |
| Maj@16        | Coder-3B | 81.14      | –          | 80.39       | –          | 51.30    | –          |
|               | Coder-7B | 84.53      | –          | 85.93       | –          | 61.86    | –          |
|               | Qwen3-4B | 87.33      | –          | 87.19       | –          | 65.38    | –          |
|               | SQL-R1   | 87.04      | –          | 88.50       | –          | 66.04    | –          |
| EvoSQL (Base) | Coder-3B | 82.88      | $`+1.74`$  | 81.51       | $`+1.12`$  | 61.08    | $`+9.78`$  |
|               | Coder-7B | 85.78      | $`+1.25`$  | 85.98       | $`+0.05`$  | 63.30    | $`+1.44`$  |
|               | Qwen3-4B | 87.62      | $`+0.29`$  | 87.89       | $`+0.70`$  | 66.82    | $`+1.44`$  |
|               | SQL-R1   | 87.04      | $`+0.00`$  | 89.10       | $`+0.60`$  | 67.47    | $`+1.43`$  |
| EvoSQL (SDPO) | Coder-3B | 80.95      | $`-0.19`$  | 83.23       | $`+2.84`$  | 61.28    | $`+9.98`$  |
|               | Qwen3-4B | 86.17      | $`-1.16`$  | 87.80       | $`+0.61`$  | 67.28    | $`+1.90`$  |

Table 10: Relaxed execution accuracy (%) on Spider and BIRD benchmarks.

### C.3 Sensitivity on EvoSQL

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/figure-4.svg)

Figure 4: Sensitivity Analysis of Co-Evolution Hyperparameters. We
evaluate BIRD-Dev and Spider-Dev under a 200-example setting with
$`K=16`$ candidate samples and two backbones, Qwen3-4B and SQL-R1-7B.
Bubbles summarize repeated BIRD–Spider accuracy pairs, and curves mark
model-specific Pareto frontiers across strict/relaxed accuracy and
greedy/Pass@16 protocols.

Figure 4 visualizes a broad ablation grid over group and no-group critic
variants, 1-score and 4-score utility prompts, payload sizes
$`M\in\{1,4\}`$, iteration depths $`T\in\{1,2,3\}`$, consistency weights
$`\{0.0,0.1,0.3\}`$, confidence thresholds $`\tau\in\{8,10\}`$, time
discounts $`\gamma\in\{0.9,1.0\}`$, temperature variants
$`\{0.5,0.7\}`$, tie-breaking rules, consistency-bonus caps, and
checklist-style critic prompts. In total, the ablation catalog contains
110 variant specifications with 372 paired BIRD-Spider configuration
points for each evaluation protocol. Rows compare strict execution
accuracy and relaxed execution accuracy, while columns report greedy
accuracy and Pass@16. Each bubble corresponds to a unique Spider-Dev
accuracy and BIRD-Dev accuracy pair; bubble size and opacity indicate
how many hyperparameter configurations collapse to the same pair, making
the background a discrete density summary rather than a set of
independent repeated marks. The foreground curves show the Pareto
structure of the sensitivity sweep.

The sweep suggests some practical observations. First, not every nominal
hyperparameter acts as an effective degree of freedom: many different
ablation settings map to the same bubble, indicating that several design
choices are robust within the evaluated range. Second, the preferred
setting depends on both the backbone model and the target dataset.
Qwen3-4B provides stronger Spider-Dev trade-off regions, while SQL-R1-7B
provides stronger BIRD-Dev frontiers, suggesting that co-evolution
policies can benefit from model- or dataset-specific calibration.

### C.4 Ablation on Evolution Method

To isolate the contribution of the LLM-based critic, we consider a
_Self-Evolution_ variant that removes critic scoring and textual
diagnosis, and lets the generator carry out the refinement process using
only its own generated candidates and deterministic execution feedback.
As illustrated in Figure 5, this variant preserves the multi-round
candidate memory and execution-based verification, but replaces
critic-guided mutation with generator-driven self-refinement. The final
answer is selected greedily by utility from the Self-Evolved candidate
pool. Table 11 reports the corresponding Self-Evolution results on
Spider and BIRD.

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/figure-5.webp)

Figure 5: Self-Evolution Counterpart. Given the question and schema, the
Self-Evolution method initializes multiple role-based groups to generate
SQL candidates in parallel, followed only by execution-based
verification. Candidates are stored in a candidate pool, retrieved based
on execution type, and the final answer is selected greedily or an
additional Best-of-$`K`$ selector.

| Backbone | Spider-Dev | Spider-Test | BIRD-Dev |
| -------- | ---------- | ----------- | -------- |
| Coder-3B | 73.21      | 74.20       | 54.30    |
| Coder-7B | 76.50      | 79.13       | 60.10    |
| Qwen3-4B | 80.17      | 83.79       | 66.43    |
| SQL-R1   | 80.85      | 83.42       | 64.15    |

Table 11: Greedy strict EX (%) of the Self-Evolution counterpart on
Spider and BIRD benchmarks.

Overall, Self-Evolution recovers part of the benefit from
multi-candidate inference, but it remains less stable than critic-guided
co-evolution because it lacks explicit LLM-critic diagnosis.

### C.5 Analysis and Comparison of Efficiency

We further compare the inference efficiency of critic-guided
co-evolution and the Self-Evolution counterpart on the full BIRD
development set with 1,534 problems and four backbones: Coder-3B,
Coder-7B, Qwen3-4B, and SQL-R1. We exclude the optional Best-of-$`K`$
add-on here. For clean token accounting, we run the 1-score critic
version; the 4-score counterpart has nearly identical early-stop
generation volume with a slightly higher parsing-error rate because the
JSON schema is relatively more complex.

Table 12 gives the full method-level comparison and decomposes token
usage by round. Self-Evolution spends 1,071.37M maj@16-equivalent
tokens, while co-evolution with critic-guided early stopping spends
753.92M tokens, corresponding to a 29.6% reduction. Under the logged
accounting used by the actual batched run, co-evolution reduces total
tokens from 799.38M to 481.94M, a 39.7% reduction. The critic is
therefore not merely additional overhead: its 38.07M-token cost enables
early stopping that reduces aggregate-generation cost from 746.23M to
390.77M, saving 355.46M aggregate tokens.

The main difference is in the aggregate rounds: Self-Evolution continues
to produce 98,176 aggregate outputs in both round 1 and round 2, whereas
co-evolution produces only 51,824 and 44,400 aggregate outputs after
critic-guided filtering. Thus co-evolution reduces aggregate generation
by

```math
1-\frac{51{,}824+44{,}400}{98{,}176+98{,}176}=51.0\%. \tag{14}
```

The critic is shown with the preceding generation round because it
scores the current candidate set and supplies the signal used by the
next aggregation step. There are two critic rounds: after round 0
candidates and after round 1 candidates.

| Method            | Round   | Gen. phase | Gen. infill     | Gen. decode     | Critic infill | Critic decode | Total            |
| ----------------- | ------- | ---------- | --------------- | --------------- | ------------- | ------------- | ---------------- |
| Co-evolve         | round 0 | elicit     | 18.13 (290.11)  | 34.96 (34.96)   | 17.22 (17.22) | 3.34 (3.34)   | 73.65 (345.63)   |
| Co-evolve         | round 1 | aggregate  | 194.62 (194.62) | 16.15 (16.15)   | 14.72 (14.72) | 2.80 (2.80)   | 228.29 (228.29)  |
| Co-evolve         | round 2 | aggregate  | 166.92 (166.92) | 13.08 (13.08)   | –             | –             | 180.01 (180.01)  |
| Co-evolve total   | –       | –          | 379.67 (651.65) | 64.19 (64.19)   | 31.94 (31.94) | 6.14 (6.14)   | 481.94 (753.92)  |
| Self-Evolve       | round 0 | elicit     | 18.13 (290.11)  | 35.02 (35.02)   | –             | –             | 53.15 (325.14)   |
| Self-Evolve       | round 1 | aggregate  | 333.45 (333.45) | 39.12 (39.12)   | –             | –             | 372.58 (372.58)  |
| Self-Evolve       | round 2 | aggregate  | 334.84 (334.84) | 38.81 (38.81)   | –             | –             | 373.65 (373.65)  |
| Self-Evolve total | –       | –          | 686.42 (958.41) | 112.96 (112.96) | –             | –             | 799.38 (1071.37) |

Table 12: Round-level token decomposition on BIRD full dev. Values are
in millions. Parentheses denote maj@16-equivalent token counts, where
the initial SamplingParams(n=16) elicitation prefill is counted once per
generated completion rather than once per request. Dashes indicate that
the method has no critic call or no subsequent scoring round.

Table 13 reports where this reduction comes from. Since each active
problem produces 16 aggregate outputs per round, the active-problem
counts directly determine later-round generation volume. Self-Evolution
has no critic-guided early stop in this run and therefore generates
98,176 aggregate outputs in both round 1 and round 2.

| Model    | Round 0 | Round 1       | Round 2       |
| -------- | ------- | ------------- | ------------- |
| Coder-3B | 1,534   | 1,386 (9.6%)  | 1,371 (10.6%) |
| Coder-7B | 1,534   | 959 (37.5%)   | 864 (43.7%)   |
| Qwen3-4B | 1,534   | 430 (72.0%)   | 253 (83.5%)   |
| SQL-R1   | 1,534   | 464 (69.8%)   | 287 (81.3%)   |
| Total    | 6,136   | 3,239 (47.2%) | 2,775 (54.8%) |

Table 13: Early-stopping efficiency on BIRD full dev. We report the
number of active problems in each round, with the percentage stopped
relative to Round 0 in parentheses. Each active problem generates 16
candidate outputs per round.

The active set shrinks substantially after the first evaluation. Across
the four models, co-evolution stops 47.2% of instances before round 1
and 54.8% before round 2, directly avoiding subsequent generation for
these instances. This effect is particularly pronounced for Qwen3-4B and
SQL-R1, where more than 80% of instances no longer require round 2
generation. These results show that the critic enables adaptive compute
allocation: a modest scoring overhead substantially reduces the
generation cost of later rounds.

## Appendix D Prompt Templates

This appendix organizes the prompt templates into three functional
modules: (i) the _generator_, which proposes and refines SQL queries;
(ii) the _critic_, which evaluates candidate correctness or eliminates
wrong execution-equivalent clusters; and (iii) an optional
_Best-of-$`K`$ add-on_, which performs a final listwise selection among
top-ranked candidates. Across all modules, the prompts follow the same
core principle: the Schema, Question, and Hint are authoritative, while
candidate SQL and execution results are treated as useful but fallible
evidence. This design keeps the system conservative about schema usage,
output columns, filters, aggregation, ordering, limits, and row
cardinality.

### D.1 Generator

The generator module contains the prompts used to create and revise SQL
candidates. Its design goal is to make every generation step explicitly
grounded in the Schema, Question, and Hint, rather than in memorized SQL
patterns or previous candidates. The initial prompt elicits one
executable query from scratch, while the aggregation and Self-Evolution
prompts use previous candidates only as evidence for possible tables,
joins, filters, and aggregations. In all generator variants, the model
is instructed to reason about requested columns, row granularity, joins,
aggregation, ordering, limits, and numeric scale before emitting exactly
one final SQL query.

#### D.1.1 EvoSQL used in rollout phase

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-3.svg)

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-4.svg)

#### D.1.2 Self-Evolution variant used in rollout phase

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-5.svg)

### D.2 Critic

The critic module provides the diagnostic signal for online evolution.
Unlike the generator, the critic does not write new SQL; it judges
whether existing candidates satisfy the original task under SQLite
execution semantics. Its design principles are strictness,
repairability, and compact memory: execution success is not treated as
proof of correctness, semantic mistakes trigger hard score caps, issue
summaries must identify concrete repairs, and cumulative summaries
retain only stable task-relevant diagnostics. We use the four-score
critic as the default and most frequently used backbone, retain a
one-score variant as a lightweight ablation, and include a no-group
four-score variant for sensitivity studies that score individual
candidates without execution-equivalent clustering.

##### Scoring mode.

This mode applies when the critic must assign quality scores. The
four-score configuration, with alignment/schema/logic/completeness
dimensions, is the default backbone and the most frequently used setting
in our experiments. A one-score configuration is retained as a
lightweight variant that collapses these dimensions into a single scalar
quality score. We also include a no-group scoring variant as an
ablation: it reuses the same scoring rules but evaluates individual
candidates rather than execution-equivalent cluster representatives.
Fields such as cumulative_summary, issues, and execution_assessment are
returned by default for carrying compact cross-round diagnostics.

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-6.svg)

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-7.svg)

##### No-group four-score mode (sensitivity study used in EvoSQL).

This variant is the individual-candidate counterpart of the four-score
critic. It removes execution-equivalent grouping and cross-round
cumulative-memory fields, while keeping the same
alignment/schema/logic/completeness scoring dimensions. Since the
judging rubric is otherwise shared with the four-score backbone, we
report only the changed interface below.

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-8.svg)

### D.3 Best-of-$`K`$ Selection

The Best-of-$`K`$ module is an optional final-selection add-on rather
than a required part of every rollout. It performs listwise comparison
over the current top-$`K`$ candidates and returns a single preferred
answer. The design principle is to decouple final selection from
upstream utility rank: Candidate 1 may be wrong, execution success alone
is insufficient, and the selector must compare output shape, row
granularity, filters, joins, aggregation, ordering, limits, and Hint
faithfulness. When candidates are semantically and execution-equivalent,
the add-on chooses the earlier candidate for determinism. This module is
useful for ablations because it tests whether a strict listwise critic
can recover from utility ties or mis-scored candidates.

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-9.svg)

### D.4 SDPO training

The SDPO stage uses supervised tasks to align the model with both
execution-state prediction and SQL reconstruction. The induction
direction maps the task context plus an execution-result sketch back to
the SQL query. During teacher construction, deduction may receive the
privileged gold execution sketch, while induction may receive the
privileged gold SQL; these privileged fields are used only as
supervision targets and should not be leaked unless they are the
requested output.

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-10.svg)

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-11.svg)

![](arxiv-2607-20489v2--0d9bcdcb7bbb.figures/inline-12.svg)
