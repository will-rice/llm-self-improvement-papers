---
identifier: arxiv:2610.40023v1
title: "HEMO: Harness Self-Evolution for Multi-Objective Combinatorial Optimization"
authors:
  - Jianghan Zhu
  - Cong Zhang
  - Ni Zhang
  - Yifan Yang
  - Yew Soon Ong
  - Zhiguang Cao
published: "2026-10-29T13:32:00+00:00"
url: https://arxiv.org/abs/2610.40023v1
source: arxiv
doi: null
arxiv_id: 2610.40023v1
categories:
  - cs.AI
  - cs.NE
---

# HEMO: Harness Self-Evolution for Multi-Objective Combinatorial Optimization

Jianghan Zhu    Cong Zhang    Ni Zhang    Yifan Yang    Yew Soon Ong   
Zhiguang Cao ^(†)^(†)thanks: Jianghan Zhu, Ni Zhang, and Zhiguang Cao
are with the School of Computing and Information Systems, Singapore
Management University, Singapore. (E-mail:
[zhuj0044@ntu.edu.sg](mailto:zhuj0044@ntu.edu.sg))^(†)^(†)thanks: Yifan
Yang, and Yew Soon Ong are with the College of Computing and Data
Science, Nanyang Technological University, Singapore.^(†)^(†)thanks:
Cong Zhang used to be affiliated with Nanyang Technological University,
Huawei Noah’s Ark Lab, and TikTok Singapore. Now he is an independent
researcher.

###### Abstract

Automatic operator design (AOD) has increasingly adopted large language
models (LLMs) to generate problem-specific search and variation
operators for multi-objective combinatorial optimization (MOCO). Yet
most methods evolve the operators while leaving the process that
discovers them fixed. This limits adaptation as new Pareto trade-offs
and operator interactions change where and how the search should
proceed. We introduce HEMO, which makes the AOD harness itself a
self-evolving optimization target. HEMO maintains a persistent harness
state and updates one module at a time, revising the logic that
determines which experience to retrieve, which operators to improve,
which parents to select, and how to formulate the orchestration of
search steps. Downstream solution quality and runtime guide these
updates, while a discounted UCB scheduler directs adaptation toward
promising modules as their utility changes. A persistent memory
filesystem preserves candidate outcomes and diagnostic feedback across
harness states, enabling successive states to build on accumulated
optimization experience. Experiments across eight MOCO tasks and two
structurally distinct evolutionary backbones demonstrate strong
performance against conventional evolutionary, neural, and LLM-based AOD
baselines, together with effective transfer to related tasks. HEMO
extends automatic operator design beyond evolving individual operators
to improving the search process that discovers them.

###### Index Terms: 

Evolutionary computing and genetic algorithms, heuristics design,
heuristic methods, language models, multi-objective combinatorial
optimization, optimization.

## I Introduction

Multi-objective combinatorial optimization (MOCO) arises in many
discrete decision problems with competing objectives, including routing,
scheduling, and resource allocation \[1, 2, 3, 4\]. A spectrum of
methods has been developed for these problems, including exact
approaches \[5\], Pareto local search and related metaheuristics \[6\],
and population-based evolutionary algorithms such as NSGA-II and
MOEA/D \[7, 8\]. Despite their different search mechanisms, performance
often relies on problem-specific representations, and variation
operators, making the solving of a new MOCO problem closely tied to the
design of an effective search procedure.

Learning-based combinatorial optimization has sought to reduce this
manual effort by learning solution policies directly from data \[9, 10,
11\] while automatic algorithm design (AAD), particularly automatic
heuristic design (AHD), instead automates the generation and improvement
of algorithmic components \[12\]. Recent LLM-based methods further
enable evolutionary search over algorithms and heuristics \[13, 14,
15\]. Within MOCO, a particularly relevant direction is the automatic
design of problem-specific search and variation operators, which we
refer to as automatic operator design (AOD). LLMs have been used to
generate evolutionary operators with different trade-offs \[16, 17\],
while newer frameworks further emphasize population diversity and
operator interactions \[18, 19\]. These developments mark a shift from
generating isolated heuristics toward designing structured optimization
components.

LLM-based AOD relies on an outer control process that determines how
design context is formed, when candidates are evaluated, how search
state is recorded, and when search terminates. We call this control
process the _AOD harness_, specializing the broader notion of an LLM
harness as executable infrastructure governing model context,
environment interactions, and control flow \[20, 21\] to the search over
operator candidates. Most evolutionary AOD methods use a largely fixed
harness, with the main operator search steps governed by predefined
procedures. For example, AlphaEvolve retains a fixed search framework in
which the model context is assembled through predefined selection
rules \[22\]. Greater LLM autonomy can also be introduced within a fixed
search loop, whereas recent methods search over independently generated
abstraction-level heuristic-optimizers that serve as fixed search
controllers for the inner AHD process \[23\]. Figure 1 summarizes these
regimes along two dimensions, namely _agent autonomy in search control_
and _AOD harness adaptivity_.

This distinction matters for MOCO-oriented AOD, where the search state
changes continuously as new trade-offs, candidate structures, and
component interactions emerge. The effectiveness of a search decision
can vary over time, and a strategy that works well at one stage may
become less suitable as the explored regions and candidate population
change.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/figure-1.webp)

Fig. 1: Paradigms of LLM-based AOD characterized by agent autonomy and
harness adaptivity. Fixed evolutionary AOD (upper left) uses agents as
role-specific tools within a predefined evolutionary loop, whereas
independent AOD harness search (upper right) evaluates separately
sampled but internally fixed harnesses. Agent-autonomic AOD (lower left)
allows the agent to control candidate generation and feedback inspection
within a fixed outer AOD loop, while stateful AOD harness
self-evolution, adopted by HEMO in the lower-right quadrant, evolves the
stateful harness itself through persistent module-level transitions,
allowing search control and the use of accumulated experience to
co-adapt over time under outer-agent guidance.

A fixed AOD harness cannot revise its predefined control logic, while
independently generated high-level procedures lack a persistent
control-state trajectory. This motivates a stateful AOD harness that
evolves its search behavior as optimization experience accumulates. Such
self-evolution also requires access to relevant long-term experience. An
AOD run may produce hundreds or thousands of evaluated candidates with
their performance, lineage, and search context, yet storing this history
alone does not ensure useful evidence remains accessible. Recent harness
research likewise emphasizes detailed execution records and selective
retrieval in long-running searches \[20, 24\]. For MOCO, relevant
evidence can span Pareto regions, complementary candidates, and earlier
search stages, making persistent, selectively retrieved experience a
stable basis for adapting harness decisions.

Motivated by these observations, we introduce HEMO, a stateful AOD
harness for LLM-based operator design in multi-objective combinatorial
optimization. HEMO maintains a persistent harness state and
progressively adapts its search control through localized state
transitions. Successive harness states are assessed by their downstream
impact on multi-objective operator design, while optimization experience
from evaluated candidates is continuously retained in a _memory
filesystem_ and selectively reused by subsequent states. This
formulation allows the AOD harness to adapt across different search
stages while the memory filesystem evolves with the trajectory and
preserves a consistent archive of optimization experience, thereby
improving how an LLM-driven operator design process searches, learns
from feedback, and reuses experience over time.

Our main contributions are summarized as follows:

- •
  We introduce a _stateful harness self-evolution_ perspective for LLM
  driven AOD. The AOD harness maintains a persistent state and evolves
  through local updates along a single harness design trajectory,
  extending beyond fixed outer procedures, agent-directed search within
  fixed harnesses, and independently evaluated high-level search
  procedures.
- •
  We develop HEMO, a framework designed specifically for MOCO using
  downstream multi-objective AOD performance to guide harness state
  adaptation while preserving long-term experience in a memory
  filesystem. Later search decisions can thus draw on evidence from
  previous harness states without compressing the full history into a
  limited recent context.
- •
  Extensive experiments on eight MOCO tasks spanning routing, traveling
  salesman, knapsack, and scheduling, using two representative
  evolutionary backbones, demonstrate the effectiveness of HEMO across
  diverse settings against conventional evolutionary, neural, and
  LLM-based AOD baselines in both within-task evaluation and cross-task
  transfer.

## II Related Work

### II-A Automated Algorithm Design

Automated algorithm design (AAD) aims to reduce the expert effort
required to construct effective algorithms by automating design
processes such as algorithm selection, configuration, component design,
and code execution and validation \[25, 26, 27\]. Automated heuristic
design (AHD) forms an important research branch of this broader field,
with methods ranging from hyper-heuristics \[12\] and genetic
programming \[26\] to the automatic generation and composition of search
operators \[28\]. Although these approaches automate different parts of
algorithm development, the underlying heuristic spaces and composition
rules are commonly specified by human experts.

LLM reasoning and code generation have substantially expanded the scope
of automated design. FunSearch evolves executable programs through
island-based selection and generation \[13\], while EoH, ReEvo, and
MCTS-AHD combine LLM generation with evolutionary, reflective, or
tree-based search to improve one single-objective optimization heuristic
component \[14, 15, 29\]. SimpleEvol further organizes LLM-driven
heuristic generation within a lightweight agent loop designed to
minimize human-specified priors \[30\]. Beyond individual combinatorial
heuristics, LLaMEA and LLaMEA-BO evolve complete algorithms for
continuous black-box and Bayesian optimization, respectively \[31, 32\].
Outside optimization, AlphaEvolve demonstrates evolutionary code search
over broader scientific and computational algorithms \[22\]. More recent
work has begun to move the design target beyond solely heuristics. MoH
searches over heuristic optimizers that generate task-specific
heuristics \[23\], while related work explores higher-level algorithm
structures and control policies \[33\]. These developments indicate a
broader shift from designing isolated heuristics toward changing
increasingly large portions of the algorithm design process itself. Yet
the execution structure governing LLM access to accumulated experience,
forms design context, invokes evaluation, and maintains search state is
still typically specified by human designers. Designing a framework that
enables the stateful self-evolution of this surrounding control
structure is therefore the focus of our work.

### II-B Multi-Objective Optimization

Most of recent research can be divided into two pathways. The first
improves multi-objective solvers through manually designed evolutionary
mechanisms or learned solution policies and search components. Classical
multi-objective evolutionary algorithms (MOEAs) include dominance-based
methods such as NSGA-II \[7\], decomposition-based methods like
MOEA/D \[8\], and archive- or local-search-based approaches such as
Pareto Local Search (PLS) \[34\], two-phase Pareto Local Search
(2PPLS) \[3\], and Simple Evolutionary Multi-objective Optimization
(SEMO) \[35\]. Their effectiveness depends strongly on carefully
designed mechanisms for selection, population management, neighborhood
exploration, and diversity preservation, motivating numerous modified
and hybrid variants \[36, 37\]. Neural approaches instead learn solution
policies or search components from data. PMOCO employs a single
preference-conditioned model to generate solutions under different
objective preferences \[9\]. NHDE explicitly promotes Pareto-set
diversity \[10\], while EMNH improves learning efficiency through
meta-learning \[38\].Neuro-PLS embeds learned components into Pareto
local search \[39\], while other work improves preference conditioning
and cross-size generalization through learned weight
representations \[40\]. Although neural methods reduce repeated
handcrafting and enable fast GPU-based inference, they generally require
model training and retain a largely predefined optimization backbone.

The second pathway uses LLMs to design problem-specific heuristics and
variation operators within prescribed multi-objective solvers, a setting
we refer to as automatic operator design (AOD). Here, an operator is an
algorithmic component that constructs, modifies, selects, or otherwise
guides candidate solutions, including heuristics studied in AHD when
they serve such a role. Huang et al. \[16\] use LLMs to iteratively
refine evolutionary operators. MEoH treats heuristic design as a
multi-objective optimization problem and searches for non-dominated
heuristics \[17\], while REMoH integrates LLM-generated operators into
NSGA-II with clustering-based reflection to promote diversity \[41\].
MPaGE combines LLM-based heuristic generation with
Pareto-front-grid-guided population management under SEMO \[18\]. E2OC
further models dependencies among multiple search operators and uses
Monte Carlo tree search to explore their design combinations \[19\].
These methods extend LLM-based AAD toward increasingly complex
multi-objective solver components. However, they primarily evolve
operators _within_ a prescribed search process, leaving its higher-level
harness unchanged.

### II-C Harness Engineering and Evolution

The performance of an LLM-based system depends not only on its backbone
model, but also on the surrounding execution machinery that determines
what information the model receives, which tools it can invoke, how
intermediate state is recorded and updated, and how multi-step execution
is guided by feedback. Mechanisms now associated with this layer were
initially studied separately, including retrieval-augmented
generation \[42\], interleaved reasoning and acting \[43\], and explicit
self-reflection \[44\]. Recent work increasingly integrates these
mechanisms into a broader _agent harness_. Natural-Language Agent
Harnesses separate control, contracts, and persistent state from the
underlying runtime \[45\], while recent surveys characterize harness
engineering as spanning execution environments, tool interfaces, context
and memory management, lifecycle and orchestration, execution
monitoring, and output validation \[21\]. A closely related line of work
also automates broader portions of agent and optimization systems \[46,
47\]. ADAS searches over code-defined agent systems \[48\], AFlow
formulates agentic workflow generation as search over executable
workflow graphs \[49\], and the Darwin Gödel Machine allows coding
agents to iteratively modify their own implementations \[50\]. In
optimization, AutoEP uses an external LLM-based controller to adapt the
hyperparameters of a structurally fixed metaheuristic \[51\], while
OKAEM adapts learned evolutionary operators using prior and online
optimization knowledge \[52\]. CORAL employs autonomous single- and
multi-agent evolution to determine what experience to retrieve, when to
evaluate candidates, and what knowledge to preserve \[24\]. Although
these approaches automate context construction, workflows, and search
control, they do not generally treat the complete task-specific
execution harness as the direct search object.

More recent studies explicitly optimize the harness surrounding an LLM.
Meta-Harness performs outer-loop search over harness code, allowing an
agentic proposer to inspect previous source code, evaluation scores, and
execution traces through a filesystem before constructing new harness
candidates \[20\]. Self-Harness similarly identifies recurring
weaknesses from execution traces, proposes targeted modifications, and
validates the resulting harness \[53\]. Existing harness evolution
studies primarily target general agent execution in coding, reasoning,
and interactive tasks. HEMO instead studies harness evolution for
LLM-based automatic operator design in MOCO. It maintains a persistent
AOD harness whose decision modules adapt through localized state
transitions while the execution-critical scaffold remains fixed,
connecting harness adaptation directly to downstream multi-objective
optimization performance and long-term operator design experience.

## III Preliminaries

### III-A Multi-Objective Combinatorial Optimization

Problem Formulation and Pareto Optimality. A multi-objective
combinatorial optimization problem (MOCOP) seeks to optimize multiple,
potentially conflicting objectives over a discrete feasible
space \[54\]. Let $`\mathcal{X}`$ be the feasible solution set and $`M`$
the number of objectives. Without loss of generality, we consider the
minimization form

```math
\min_{\mathbf{x}\in\mathcal{X}}\mathbf{f}(\mathbf{x})=\left(f_{1}(\mathbf{x}),f_{2}(\mathbf{x}),\ldots,f_{M}(\mathbf{x})\right). \tag{1}
```

For two feasible solutions $`\mathbf{x},\mathbf{y}\in\mathcal{X}`$,
$`\mathbf{x}`$ is said to _Pareto-dominate_ $`\mathbf{y}`$, denoted by
$`\mathbf{x}\prec\mathbf{y}`$, if

```math
f_{m}(\mathbf{x})\leq f_{m}(\mathbf{y}),\quad\forall m\in\{1,\ldots,M\}, \tag{2}
```

and the inequality is strict for at least one objective. A feasible
solution $`\mathbf{x}^{*}`$ is _Pareto optimal_ if there exists no other
feasible solution that dominates it. The collection of all
Pareto-optimal solutions constitutes the _Pareto set_ (PS), and its
image in the objective space constitutes the _Pareto front_ (PF).

For many MOCOPs, computing the complete Pareto set is computationally
prohibitive, and practical solvers therefore seek a finite approximation
of the PF under limited computational budgets \[5, 55\]. A useful
approximation should simultaneously approach the true PF and maintain
sufficient coverage across different trade-offs among objectives \[55\].

Multi-Objective Evolutionary Algorithms. Multi-objective evolutionary
algorithms (MOEAs) construct such approximations by evolving a
population or archive of candidate solutions. Early Pareto-based
evolutionary approaches established selection at the population level
based on dominance and diversity, with later methods developing
alternative mechanisms to balance convergence and diversity. The MOEA
behavior thus depends on both problem-specific variation operators and
higher-level mechanisms to select, retain, and propagate solutions
across iterations. We use two structurally distinct backbones, namely
SEMO \[35\], with incremental archive updates, and NSGA-II \[7\], which
uses generational population evolution with non-dominated sorting and
diversity preservation.

### III-B AOD Harnesses

Agent Harnesses. An LLM-based system includes an execution layer that
governs the context presented to the model, interactions with tools and
evaluators, persistent state, and control across multiple model calls.
We refer to this execution layer as an _agent harness_. In automatic
operator design, the harness governs the outer process through which an
LLM searches over operator candidates. It determines how prior search
experience is exposed, how design context is assembled, how candidate
generation and evaluation are coordinated, and how search state is
maintained across iterations. We use the term _AOD harness_ for this
task-specific execution structure. The methodology in Section IV focuses
on how such a harness can maintain a persistent state and adapt its
search-control behavior over time.

## IV Methodology

HEMO is an AOD harness with self-evolving decision modules for
multi-objective combinatorial optimization (MOCO). Its state evolves
through local module updates, while a memory filesystem retains
experience across states. These updates adapt experience retrieval,
target and parent selection, and candidate evolution, with new
optimization experience continuously recorded in memory.

Figure 2 summarizes the overall workflow. HEMO separates a fixed
execution scaffold from the set of decision modules, with harness state
transitions guided by the module-specific reward computed from
downstream task performance. Three LLM agents play distinct roles in
this process. The Proposer Agent specifies an updated version of one
selected module in a JSON blueprint using the current harness state,
task information, and recent harness traces. The Realizer Agent converts
this blueprint into executable Python code grounded in the current
harness implementation. The resulting child harness is then
operationalized by the Executor Agent within a bounded harness
evaluation episode, interacting with the memory filesystem and the task
evaluator, and producing evaluated candidates and search records. Memory
persists across episodes, accumulating experience along the outer
trajectory.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/figure-2.webp)

Fig. 2: Overview of HEMO. Along the outer state transition trajectory, a
selected decision module is revised and incorporated into the parent
harness to form the child harness for the next evaluation episode, while
optimization experience is retained in the memory filesystem.

### IV-A Stateful Harness Self-Evolution

Harness initialization. HEMO begins from a manually specified seed
harness that defines the basic execution interface and a simple
reference implementation for each evolvable module. To avoid committing
the search to a single manually designed starting point, a small set of
alternative harness blueprints, each specifying all evolvable modules,
is generated and realized to form an initial harness pool. These states
are evaluated to construct an initial Pareto archive over harness
states, from which the initial current state $`H_{0}`$ is selected for
subsequent harness self-evolution.

Harness state transitions. We represent the current harness state as
$`H_{t}=(C_{t},B_{t})`$, where $`C_{t}`$ denotes the full harness code
and $`B_{t}`$ denotes its corresponding blueprint that records the
current specifications of all evolvable modules. The memory filesystem
at step $`t`$ is denoted by $`M_{t}`$ and serves as an external
mechanism for retaining optimization experience across harness states.
At each outer step after initialization, one evolvable module
$`m_{t}\in\mathcal{M}`$ is selected for modification, where
$`\mathcal{M}=\{m^{(1)},\ldots,m^{(K)}\}`$ denotes the set of evolvable
modules. The Proposer Agent generates a module blueprint
$`b_{t}=\mathcal{P}(H_{t},m_{t},\mathcal{C}_{t})`$, where
$`\mathcal{C}_{t}`$ contains the task description and recent harness
evaluations. The Realizer Agent converts this blueprint into an
executable replacement $`\phi_{t}`$, yielding

```math
H^{\prime}_{t}=H_{t}[m_{t}\leftarrow\phi_{t}]. \tag{3}
```

After evaluating $`H^{\prime}_{t}`$, it becomes the next current harness
state if its parent $`H_{t}`$ does not Pareto-dominate it. The outer
Pareto archive is updated with the evaluated child according to Pareto
dominance. The resulting state transition is

```math
(H_{t},M_{t})\rightarrow(H_{t+1},M_{t+1}),
```

where an accepted harness modification updates the harness state and
newly generated experience updates the memory filesystem. This localized
transition preserves accumulated harness behavior, makes consecutive
states directly comparable, and localizes credit to the modified module.

Downstream harness evaluation. Let $`\mathcal{P}(H^{\prime}_{t})`$
denote the final Pareto archive of operator candidates produced during
the evaluation episode of $`H^{\prime}_{t}`$. We use the hypervolume
(HV) indicator together with runtime to summarize harness performance.
The summarization score is computed by averaging these quantities over
the final candidate Pareto archive:

```math
\mathbf{s}(H^{\prime}_{t})=\frac{1}{|\mathcal{P}(H^{\prime}_{t})|}\sum_{a\in\mathcal{P}(H^{\prime}_{t})}\left(-\mathrm{HV}(a),\mathrm{Runtime}(a)\right). \tag{4}
```

Both dimensions follow a lower-is-better convention. To obtain
scale-insensitive credit for the selected module, HEMO computes the
normalized parent-to-child improvement along each evaluation dimension:

```math
r_{t,d}=\operatorname{clip}\left(\frac{s_{d}(H_{t})-s_{d}(H^{\prime}_{t})}{\max\!\left(|s_{d}(H_{t})|,|s_{d}(H^{\prime}_{t})|\right)},-1,1\right). \tag{5}
```

The reward at module level is then aggregated as

```math
r_{t}=\frac{1}{D}\sum_{d=1}^{D}r_{t,d}. \tag{6}
```

The scalar reward $`r_{t}`$ is used only for adaptive module credit
assignment, while the original multi-dimensional harness evaluation is
retained for Pareto-based comparison and archival throughout the outer
search process.

Adaptive Scheduler via Discounted UCB. The Adaptive Scheduler determines
which evolvable module is updated at each outer step. The utility of a
module changes as the other modules in the harness are modified, making
module selection inherently non-stationary \[56\]. We therefore
instantiate the scheduler with discounted UCB \[57\], which favors
recent module outcomes while retaining an exploration bonus for less
frequently selected modules. For each module $`m`$, HEMO maintains a
discounted selection count $`n^{(\gamma)}_{m,t}`$ and discounted reward
sum $`R^{(\gamma)}_{m,t}`$. At each outer step, both statistics are
multiplied by a discount factor $`\gamma\in(0,1)`$, after which the
selected module receives one additional visit and its current reward.
Its discounted mean reward is
$`\bar{r}^{(\gamma)}_{m,t}=R^{(\gamma)}_{m,t}/n^{(\gamma)}_{m,t}.`$ The
next module is selected according to

```math
\operatorname{UCB}_{t}(m)=\bar{r}^{(\gamma)}_{m,t}+c\sqrt{\frac{\log\!\left(1+\sum_{j\in\mathcal{M}}n^{(\gamma)}_{j,t}\right)}{n^{(\gamma)}_{m,t}}}, \tag{7}
```

where $`c`$ controls exploration strength. Each module is selected
exactly once before applying Eq. (7). Discounting is used because the
reward of updating a module depends on the current harness state. A
module that was unproductive earlier may become useful again after other
modules have changed. Older observations are therefore gradually
downweighted instead of remaining equally influential throughout the
evolution trajectory. Appendix G formally shows how discounting supports
adaptive module selection under evolving harness states by attenuating
stale credit and restoring exploration pressure for modules that have
not been selected recently.

### IV-B Persistent Memory and Long-Horizon Feedback

Long-horizon AOD can produce hundreds or thousands of evaluated
candidates, making it impractical to expose the complete search history
to an LLM at every step. Moreover, retaining all records in external
storage does not imply that they remain effectively available to the
model. Finite context windows and repeated summarization can bias the
working context toward recent attempts. HEMO therefore separates
_persistent storage_ from _effective retrieval_ through an external
memory filesystem and explicit long-horizon feedback mechanisms.

Structured experience memory. The memory filesystem stores the search
experience of the evaluated operator candidates outside the transient
LLM context as structured optimization events. Each record can retain
candidate designs, evaluation results, parent information, validity or
failure information, Pareto-related status, operator context, and other
search metadata. This provides a persistent empirical history that
remains reusable across successive harness states.

Periodic long-term feedback. HEMO periodically transforms accumulated
search history into compact diagnostic feedback. These tools summarize
the evolving search trajectory and identify prolonged stagnation or
repeated search patterns, allowing subsequent harness modules to access
abstracted signals without rescanning the complete history. We refer to
each periodic invocation of these tools as a _heartbeat_, consisting
primarily of a summary report and a stagnation report, and the latest
report of each type is maintained as the only active reference record.

### IV-C MOCO-Specific Harness Design

HEMO separates its AOD harness into a fixed execution scaffold and a set
of evolvable decision roles. As shown in Fig. 2, the fixed scaffold
preserves the AOD harness lifecycle, while the evolvable roles capture
decisions whose preferred behavior depends on the current search state.

Fixed execution scaffold. Four operational interfaces remain fixed
throughout the entire stateful harness self-evolution process. 1)
Evaluation interface. It specifies solver configuration, dataset
generation, evaluation instances, and feedback construction
independently of the harness loop, preventing harness changes from
altering the evaluation protocol or gaming the intended objective. 2)
Multi-objective archive interface. It merges newly generated operator
candidates into the candidate Pareto archive using a fixed non-dominated
sorting rule, keeping Pareto filtering and diversity preservation
consistent throughout harness state transition. 3) Diagnostic and
heartbeat interface. It exposes standardized tools for summarizing the
search history and diagnosing stagnation patterns. The heartbeat tools
and callable interfaces remain fixed, while the decision modules
determine how the resulting diagnostic feedback is retrieved and
utilized. 4) Memory-writing interface. It records evaluated candidates
and search events using a common schema, ensuring a consistent empirical
history across successive harness states. This separates persistent
bookkeeping from the adaptive policy that determines which experience
becomes active context. Examples of evolved harness states and generated
operators are in Appendix F and  J.

Evolvable decision roles. Within this scaffold, HEMO exposes four
high-level roles whose behavior can be modified by the harness state
transition.

Experience Retrieval. This role determines which historical candidate
records and reports of the previously discovered search patterns should
be surfaced from memory filesystem for the current AOD step. Its purpose
is not merely to compress context, but to decide adaptively which parts
of the long-horizon optimization history are currently useful.

Target Selection. When the underlying optimization solver exposes
multiple search components or evolutionary operators, this role
determines which component should receive the next design intervention.
Such a decision is particularly relevant to multi-component evolutionary
solvers such as NSGA-II \[7\], where the marginal value of improving one
operator depends on the current behavior of the surrounding operators.
For solvers with only one evolvable component, this role can degenerate
to a trivial choice and need not introduce additional control
complexity.

Parent Selection. This role selects previously evaluated candidates that
serve as reference parents for the next generation action. These parents
provide concrete working context from which the LLM can identify
reusable structures, compare patterns associated with success and
failures, and decide whether to refine an existing design or redirect
the search toward a different region.

Candidate Evolution. This role determines the search strategy used to
produce successive candidates within a bounded harness evaluation
episode. It controls how the search progresses from one evaluated
candidate to the next, coordinating candidate generation, evaluation,
and subsequent iterations. The resulting strategy may follow iterative,
population based, trajectory based, staged, or hybrid search behavior,
allowing HEMO to adapt the dynamics of candidate evolution.

Overall self-evolution procedure. Algorithm 1 summarizes the complete
outer harness self-evolution procedure. To support controlled comparison
and cleaner credit assignment, each harness evaluation initializes its
local candidate population from the same fixed seed pool. The Executor
Agent returns the valid retained candidates, their mean score vector
containing negative HV and runtime, and an execution trace. Successfully
evaluated children update the external harness and candidate Pareto
archives, while their execution records remain in memory even when they
do not replace the current harness.

1: Seed harness $`H_{\mathrm{seed}}`$; fixed seed pool
$`\mathcal{P}_{\mathrm{seed}}`$; harness evaluation budget
$`B_{\mathrm{outer}}`$; per-harness candidate budget $`B_{H}`$

2: Notation: $`\mathbf{s}(H)`$ denotes the current harness score,
$`\mathbf{s}^{\prime}`$ the proposed harness score, $`\mathcal{V}`$ the
evaluated candidates returned by the executor, and $`\mathrm{ok}`$
evaluation success.

3: Initialize memory filesystem $`\mathcal{M}`$, harness archive
$`\mathcal{A}_{H}`$, and candidate archive $`\mathcal{A}_{A}`$

4: Generate initial harness states from $`H_{\mathrm{seed}}`$

5: Evaluate the seed and initial states using
$`(\mathcal{P}_{\mathrm{seed}},\mathcal{M},B_{H})`$

6: Update $`\mathcal{A}_{H}`$ and $`\mathcal{A}_{A}`$ with
initialization results

7: Sample current harness $`H`$ from $`\mathcal{A}_{H}`$

8: Initialize discounted UCB statistics for all evolvable modules

9: while harness evaluation budget remains do

10:   Select module $`m`$ using discounted UCB

11:   $`b\leftarrow\textsc{ProposerAgent}(H,m,\text{recent traces})`$
$`\triangleright`$ revise one module specification

12:   $`H^{\prime}\leftarrow\textsc{RealizerAgent}(H,m,b)`$
$`\triangleright`$ instantiate the proposed revision

13:
  $`(\mathcal{V},\mathbf{s}^{\prime},\mathrm{ok})\leftarrow\textsc{ExecutorAgent}(H^{\prime},\mathcal{P}_{\mathrm{seed}},\mathcal{M},B_{H})`$
$`\triangleright`$ run a bounded AOD episode

14:   if $`\mathrm{ok}`$ then

15:    Update Pareto archive $`\mathcal{A}_{A}`$ with $`\mathcal{V}`$

16:    Update Pareto archive $`\mathcal{A}_{H}`$ with
$`(H^{\prime},\mathbf{s}^{\prime})`$

17:    Compute reward $`r`$ from the relative improvement of
$`\mathbf{s}^{\prime}`$ over $`\mathbf{s}(H)`$ $`\triangleright`$ assign
credit to module $`m`$

18:    if $`\mathbf{s}(H)`$ does not dominate $`\mathbf{s}^{\prime}`$
then

19:      $`H\leftarrow H^{\prime}`$ $`\triangleright`$ retain child code
and blueprint

20:    end if

21:   else

22:    $`r\leftarrow-1`$ $`\triangleright`$ retain the parent after
repair retries fail

23:   end if

24:   Update discounted UCB statistics using module $`m`$ and reward
$`r`$

25: end while

26: return $`\mathcal{A}_{H},\mathcal{A}_{A},\mathcal{M}`$

Algorithm 1 Stateful Harness Self-Evolution in HEMO

## V Experiments

Benchmarks and generalization protocol. We evaluate HEMO on eight MOCO
tasks spanning four representative problem families \[36\], covering
knapsack, vehicle routing, TSP, and scheduling. Here, TSP, KP, MDKP,
CVRP, SPDP, and FJSP denote the traveling salesman problem, knapsack
problem, multi-dimensional knapsack problem, capacitated vehicle routing
problem, selective pickup and delivery problem, and flexible job shop
scheduling problem, respectively. The prefixes Bi- and Tri- denote
bi-objective and tri-objective formulations, respectively. The
source-to-target pairs are Bi-TSP $`\rightarrow`$ Tri-TSP, Bi-KP
$`\rightarrow`$ Bi-MDKP, Bi-CVRP $`\rightarrow`$ Bi-SPDP, and Bi-FJSP
$`\rightarrow`$ Tri-FJSP, where the source task is used for
in-distribution harness self-evolution and the target task for
intra-family cross-task generalization with the fixed harness state.
Synthetic problems are evaluated at multiple sizes, while FJSP uses the
Brandimarte benchmark \[58\] instances for final evaluation. Detailed
task formulations are provided in Appendix B.

HEMO configuration. We instantiate HEMO with both SEMO \[35\] and
NSGA-II \[7\] as two structurally distinct optimization backbones.
Harness self-evolution allows at most 200 harness state evaluations for
both SEMO and NSGA-II. Each SEMO harness evaluation generates 50
candidates with population size 5, while each NSGA-II evaluation allows
100 complete operator combination evaluations with operator and
combination population sizes of 10.

Objectives and evaluation metrics. During AOD, all generated operator
candidates are evaluated jointly by solution quality and computational
efficiency, represented by negative Hypervolume (HV) and runtime under a
common lower-is-better convention. Final performance is reported using
HV, runtime, and Inverted Generational Distance (IGD), where higher HV
and lower IGD indicate better Pareto-front coverage and smaller distance
to the reference Pareto front, respectively. Metric definitions,
reference points, and objective normalization are provided in
Appendix A.

|             |                |                    |                |                    |                |                    |                |                    |                |                    |                |                    |                |                    |                |                    |                |                    |
| ----------- | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ |
|             | Bi-TSP         |                    |                |                    |                |                    | Bi-CVRP        |                    |                |                    |                |                    | Bi-KP          |                    |                |                    |                |                    |
| Method      | $`N=20`$       |                    | $`N=50`$       |                    | $`N=100`$      |                    | $`N=20`$       |                    | $`N=50`$       |                    | $`N=100`$      |                    | $`N=50`$       |                    | $`N=100`$      |                    | $`N=200`$      |                    |
|             | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ |
| SEMO        | 0.5878         | 29.411             | 0.4612         | 35.476             | 0.3674         | 42.621             | 0.4840         | 9.726              | 0.3380         | 8.991              | 0.2987         | 10.691             | 0.3543         | 14.528             | 0.3917         | 8.146              | 0.2912         | 16.284             |
| NSGA-II     | 0.5600         | 1102.171           | 0.3860         | 1099.551           | 0.3120         | 985.188            | 0.6025         | 1178.418           | 0.5420         | 1162.623           | 0.5199         | 1530.646           | 0.3581         | 1045.565           | 0.4024         | 551.730            | 0.3207         | 529.589            |
| MOEA/D      | 0.5874         | 136.718            | 0.4385         | 146.027            | 0.3696         | 183.499            | 0.5893         | –                  | 0.5288         | –                  | 0.5347         | –                  | 0.3541         | –                  | 0.4040         | –                  | 0.3285         | –                  |
| PFG-MOEA    | 0.5906         | 74.886             | 0.4601         | 63.210             | 0.3847         | 86.956             | 0.5888         | 123.347            | 0.4527         | 225.457            | 0.3469         | 317.618            | 0.3562         | 68.912             | 0.4041         | 67.459             | 0.3250         | 67.129             |
| EoH         | 0.6266         | 81.095             | 0.5961         | 35.072             | 0.6338         | 103.753            | 0.5745         | 128.232            | 0.5073         | 182.330            | 0.4979         | 169.250            | 0.3609         | 21.226             | 0.4038         | 11.891             | 0.3274         | 41.940             |
| M-EoH       | 0.6004         | 57.486             | 0.5781         | 28.429             | 0.6155         | 88.323             | 0.5826         | 145.380            | 0.5366         | 207.620            | 0.5190         | 194.370            | 0.3576         | 14.739             | 0.3985         | 10.582             | 0.3049         | 27.431             |
| MPaGE       | 0.6206         | 78.712             | 0.6228         | 31.871             | 0.6628         | 97.819             | 0.6184         | 183.440            | 0.5532         | 243.641            | 0.5381         | 235.605            | 0.3621         | 15.783             | 0.4152         | 7.238              | 0.3350         | 19.219             |
| HEMO (ours) | 0.6258         | 43.557             | 0.6336         | 36.829             | 0.6818         | 42.134             | 0.6130         | 134.539            | 0.5777         | 191.809            | 0.5700         | 163.293            | 0.3653         | 16.053             | 0.4329         | 6.875              | 0.3619         | 12.620             |

TABLE I: Average performance of the best-HV candidate selected from the
final Pareto front of each of four independent runs on the three source
tasks. Time denotes runtime in seconds per instance. The best value in
each column is shown in bold; “–” denotes runs that exceeded the time
limit.

Compared baselines and evaluation protocol. We compare HEMO with three
groups of baselines: (1) Conventional MOEAs, including SEMO, NSGA-II,
MOEA/D \[8\], and PFG-MOEA \[37\], (2) Neural MOCO methods, represented
by PMOCO \[9\] and (3) LLM-based AOD methods, including EoH \[14\],
MEoH \[17\], MPaGE \[18\], and E2OC \[19\]. The HEMO Proposer, Realizer,
and Executor agents use Claude Opus 4.8, GPT-5, and GPT-4.1-nano,
respectively. During inference, all LLM-based AOD methods use GPT-5-nano
unless otherwise stated, with identical candidate generation budgets of
2,000 for SEMO and 4,000 for NSGA-II and the same per-candidate
evaluation timeout. Unless otherwise stated, LLM-based AOD results are
averaged over four independent trials. For inference, initialization
states are excluded, and the evolved harness state with the smallest
normalized Euclidean distance to the empirical ideal point is selected
from the remaining harness states. The selected harness is then applied
to both the source task and its corresponding transfer task. For all
MOEA solvers, a uniform timeout of 3,600 seconds is imposed on each test
run across all test instances. Additional configuration and
implementation details are provided in Appendix H.

### V-A Main Results

|             |                |                    |                |                    |                |                    |                |                    |                |                    |                |                    |                |                    |                |                    |                |                    |
| ----------- | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ |
|             | Tri-TSP        |                    |                |                    |                |                    | Bi-SPDP        |                    |                |                    |                |                    | Bi-MDKP        |                    |                |                    |                |                    |
| Method      | $`N=20`$       |                    | $`N=50`$       |                    | $`N=100`$      |                    | $`N=20`$       |                    | $`N=50`$       |                    | $`N=100`$      |                    | $`N=50`$       |                    | $`N=100`$      |                    | $`N=200`$      |                    |
|             | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ |
| SEMO        | 0.4055         | 11.166             | 0.1880         | 22.008             | 0.1041         | 43.133             | 0.7510         | 1.973              | 0.8343         | 3.645              | 0.8461         | 7.005              | 0.2536         | 2.875              | 0.2460         | 2.994              | 0.4866         | 3.144              |
| NSGA-II     | 0.4020         | 814.270            | 0.2050         | 1004.854           | 0.1310         | 1207.876           | 0.7531         | 568.591            | 0.8081         | 537.841            | 0.8137         | 563.270            | 0.2596         | 1050.822           | 0.2662         | 553.071            | 0.5469         | 558.297            |
| MOEA/D      | 0.4098         | 489.636            | 0.2230         | 1104.641           | 0.1534         | 2577.410           | 0.7579         | 61.224             | 0.8219         | 107.852            | 0.8317         | 140.504            | 0.2589         | –                  | 0.2729         | –                  | 0.5774         | –                  |
| PFG-MOEA    | 0.4520         | 265.914            | 0.2810         | 765.435            | 0.2125         | 963.652            | 0.7465         | 13.927             | 0.8029         | 31.840             | 0.8117         | 58.505             | 0.2535         | 76.271             | 0.2587         | 74.336             | 0.5420         | 70.115             |
| EoH         | 0.4230         | 57.480             | 0.3872         | 134.550            | 0.4463         | 297.430            | 0.7608         | 10.133             | 0.8655         | 85.564             | 0.8825         | 128.023            | 0.2700         | 175.451            | 0.2915         | 284.804            | 0.6147         | 423.494            |
| M-EoH       | 0.4520         | 103.870            | 0.4235         | 187.550            | 0.4612         | 418.950            | 0.7567         | 1.874              | 0.8523         | 8.090              | 0.8814         | 12.533             | 0.2611         | 124.392            | 0.2834         | 232.238            | 0.5835         | 312.023            |
| MPaGE       | 0.4709         | 87.400             | 0.4165         | 159.299            | 0.4702         | 359.478            | 0.7589         | 2.213              | 0.8501         | 13.221             | 0.8733         | 16.985             | 0.2653         | 93.242             | 0.3020         | 214.967            | 0.6260         | 291.463            |
| HEMO (ours) | 0.4693         | 94.891             | 0.4447         | 179.706            | 0.4967         | 386.932            | 0.7617         | 2.689              | 0.8648         | 8.884              | 0.9026         | 13.429             | 0.2679         | 91.784             | 0.2980         | 185.851            | 0.6336         | 213.299            |

TABLE II: Performance averaged over the best-HV candidate of each of
four independent runs on the three intra-family transfer tasks. The best
available value in each column is shown in bold.

Source-task performance with SEMO. Table I reports the detailed results
on the source tasks used during harness self-evolution. HEMO achieves
the highest HV in seven of the nine task-size settings across Bi-TSP,
Bi-CVRP, and Bi-KP. The advantage becomes clearer on larger testing
instances. For example, on Bi-CVRP with $`N=100`$, HEMO reaches an HV of
$`0.5700`$, compared with $`0.5381`$ for the strongest baseline, while
on Bi-KP with $`N=200`$ it achieves $`0.3619`$ compared with $`0.3350`$.
On Bi-TSP, the advantage of HEMO becomes more pronounced as the problem
size increases. These results show that harness adaptation can further
improve the quality of generated heuristics over existing LLM-based AOD
frameworks. Moreover, the HV gains are not accompanied by consistently
longer execution. HEMO remains competitive in runtime and is the fastest
method in several larger settings, including Bi-TSP with $`N=100`$ and
Bi-KP with $`N=100`$ and $`N=200`$, suggesting that the improvement in
solution quality does not systematically come at the cost of higher
heuristic runtime.

Intra-family cross-task generalization. Table II evaluates the
transferred harness in related target tasks. HEMO obtains the best HV in
five of nine settings and places second in the remaining four. Although
the target tasks are not seen during harness self-evolution, the
transferred harness remains competitive across all three tasks. HEMO
also achieves the fastest runtime among LLM-based AOD methods in several
transferred settings while consistently ranking first in HV at the
largest problem size, indicating that the learned harness behavior can
transfer effectively across related tasks. Additional FJSP results with
the SEMO backbone are provided in Appendix I-B, while comparisons with
expert-designed TSP operators and their sequential combinations are
provided in Appendix I-A

Performance with the NSGA-II.

|                                       |                |                   |                |                   |                |                   |
| ------------------------------------- | -------------- | ----------------- | -------------- | ----------------- | -------------- | ----------------- |
|                                       | Expert         |                   | E2OC           |                   | HEMO           |                   |
| Setting                               | HV$`\uparrow`$ | IGD$`\downarrow`$ | HV$`\uparrow`$ | IGD$`\downarrow`$ | HV$`\uparrow`$ | IGD$`\downarrow`$ |
| Traveling Salesman Problems           |                |                   |                |                   |                |                   |
| Bi-TSP 20                             | 0.5476         | 0.0579            | 0.6174         | 0.0081            | 0.6103         | 0.0093            |
| Bi-TSP 50                             | 0.3613         | 0.1330            | 0.4897         | 0.0437            | 0.4948         | 0.0215            |
| Bi-TSP 100                            | 0.2835         | 0.1021            | 0.3631         | 0.0367            | 0.3763         | 0.0214            |
| Tri-TSP 20                            | 0.3661         | 0.0660            | 0.4132         | 0.0206            | 0.4305         | 0.0160            |
| Tri-TSP 50                            | 0.1579         | 0.1514            | 0.2157         | 0.0559            | 0.2422         | 0.0300            |
| Tri-TSP 100                           | 0.0915         | 0.1034            | 0.1187         | 0.0393            | 0.1262         | 0.0293            |
| Flexible Job-Shop Scheduling Problems |                |                   |                |                   |                |                   |
| Bi-FJSP ID                            | 0.6836         | 0.0625            | 0.7610         | 0.0086            | 0.7660         | 0.0090            |
| Bi-FJSP OOD                           | 0.5716         | 0.0580            | 0.6123         | 0.0167            | 0.6233         | 0.0126            |
| Bi-FJSP All                           | 0.5790         | 0.0583            | 0.6222         | 0.0162            | 0.6328         | 0.0124            |
| Tri-FJSP ID                           | 0.1783         | 0.1125            | 0.2863         | 0.0059            | 0.2859         | 0.0051            |
| Tri-FJSP OOD                          | 0.1712         | 0.1342            | 0.2748         | 0.0134            | 0.2836         | 0.0090            |
| Tri-FJSP All                          | 0.1717         | 0.1328            | 0.2756         | 0.0129            | 0.2838         | 0.0087            |

TABLE III: NSGA-II results on TSP (averaged over 50 instances per size)
and FJSP (ID: Mk15; OOD: Mk01–Mk14).

TSP. Table III directly compares HEMO with expert-designed operators and
E2OC on Bi-TSP and Tri-TSP. HEMO achieves the best HV and IGD in five of
the six settings, with E2OC only slightly ahead on Bi-TSP with $`N=20`$.
On Bi-TSP with $`N=50`$ and $`N=100`$, HEMO improves both reported
metrics over E2OC. Notably, the fixed transferred harness consistently
achieves the best HV and IGD at all three Tri-TSP sizes, indicating that
the evolved harness improves multi-operator design under NSGA-II and
retains its effectiveness when transferred from bi-objective to
tri-objective TSP.

FJSP. Table III further evaluates operator design on Bi-FJSP and
Tri-FJSP. On Bi-FJSP, HEMO achieves the highest HV for both ID and OOD
instances and the best overall HV and IGD. On Tri-FJSP, E2OC has a
marginally higher HV on Mk15, but HEMO obtains better HV and IGD on the
OOD instances and consequently the best overall solution quality. This
pattern shows that the evolved harness generalizes well across objective
dimensionalities and different machine and job configurations.
Appendix I-C reports NSGA-II results on knapsack and routing tasks.

### V-B Further Analysis

Comparison with a neural baseline. We compare the SEMO heuristics
evolved by HEMO (HEMO-SEMO) with PMOCO \[9\], a preference-conditioned
neural solver, across 16 (task, size) combinations. Both methods are
evaluated on the same 50 test instances per setting, with consistent
objective normalization and hypervolume reference points. PMOCO uses the
corresponding pretrained checkpoint when available. For the larger TSP
settings with $`N=150`$ and $`N=200`$, we reuse its $`N=20`$ checkpoint
without retraining. For HEMO-SEMO, the compared heuristics are designed
only on 10 IID instances at a single design size for each problem
family, as summarized in Table XIV in the appendix. The heuristic with
the highest validation HV across all runs is selected for reporting the
test performance.

Table IV shows that HEMO-SEMO achieves higher HV in 11 of 16 settings
and lower empirical IGD in 12 of 16 settings. It outperforms PMOCO on
both metrics across all Tri-TSP and Bi-KP settings, and also performs
strongly on Bi-TSP, including both larger problem sizes. Overall, HEMO
with SEMO achieves wins in more settings under both metrics, although
the relative advantage remains problem dependent.

The larger-size TSP results further examine cross-size generalization
beyond the task sizes used by the default pretrained configurations,
where generalization across problem sizes remains an important challenge
for neural MOCO methods \[9\]. On Bi-TSP, HEMO-SEMO achieves higher HV
and lower empirical IGD than PMOCO at both $`N=150`$ and $`N=200`$. The
same pattern is observed on Tri-TSP, where HEMO-SEMO also achieves
higher HV and lower empirical IGD at both larger sizes. Neural methods
often require retraining on larger instances to improve generalization
across problem sizes. In contrast, HEMO with SEMO outperforms PMOCO on
both TSP tasks at $`N=150`$ and $`N=200`$ without additional training,
with both methods using the same training size.

|             |                |           |                   |           |
| ----------- | -------------- | --------- | ----------------- | --------- |
|             | HV$`\uparrow`$ |           | IGD$`\downarrow`$ |           |
| Setting     | PMOCO          | HEMO-SEMO | PMOCO             | HEMO-SEMO |
| Bi-TSP 20   | 0.6260         | 0.6269    | 0.005281          | 0.000781  |
| Bi-TSP 50   | 0.6350         | 0.6348    | 0.006773          | 0.001295  |
| Bi-TSP 100  | 0.6977         | 0.6853    | 0.004168          | 0.006003  |
| Bi-TSP 150  | 0.6958         | 0.7142    | 0.020435          | 0.003545  |
| Bi-TSP 200  | 0.7151         | 0.7276    | 0.019029          | 0.006109  |
| Tri-TSP 20  | 0.4660         | 0.4713    | 0.024427          | 0.000652  |
| Tri-TSP 50  | 0.4341         | 0.4495    | 0.035622          | 0.000678  |
| Tri-TSP 100 | 0.4889         | 0.5007    | 0.039789          | 0.000699  |
| Tri-TSP 150 | 0.5023         | 0.5325    | 0.045129          | 0.000636  |
| Tri-TSP 200 | 0.5262         | 0.5327    | 0.043203          | 0.001889  |
| Bi-CVRP 20  | 0.6834         | 0.6281    | 0.001973          | 0.080269  |
| Bi-CVRP 50  | 0.6414         | 0.5856    | 0.002224          | 0.103187  |
| Bi-CVRP 100 | 0.6718         | 0.6000    | 0.001141          | 0.099605  |
| Bi-KP 50    | 0.3641         | 0.3663    | 0.008123          | 0.000080  |
| Bi-KP 100   | 0.4331         | 0.4359    | 0.008765          | 0.000235  |
| Bi-KP 200   | 0.3622         | 0.3645    | 0.008241          | 0.000249  |
| Wins / 16   | 5              | 11        | 4                 | 12        |

TABLE IV: Solution-quality comparison with PMOCO without instance
augmentation. Results are averaged over 50 instances per setting. The
better value for each metric within each setting is shown in bold.
Winning HEMO-SEMO values are additionally shaded in blue.

Quality–runtime trade-offs. Figure 3(a) shows how the heuristic-front HV
evolves during inference. On the ID tasks, Bi-TSP and Bi-CVRP, HEMO
achieves the strongest final trade-offs despite not always leading
early, indicating the benefit of continued refinement beyond the initial
candidate population. On the OOD tasks, Tri-TSP and Bi-SPDP, the
trajectories are closer, but HEMO remains competitive late in search and
attains the highest final mean heuristic-front HV, suggesting that
effective search guidance persists after intra-family transfer.
Figure 3(b) shows a complementary view of the final quality–runtime
trade-offs. On the ID tasks, HEMO covers favorable regions across
quality levels, often matching solution quality at lower runtime and
offering alternatives for different computational budgets rather than a
single high-quality candidate. On the OOD tasks, the fronts overlap more
and no method dominates every region, yet HEMO remains on or near the
favorable boundary across quality and runtime levels. Appendix I-D
provides additional visualizations of the obtained solution sets.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/figure-3.svg)

(a) Evolution of heuristic-front HV.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/figure-4.svg)

(b) Final quality–runtime trade-offs.

Fig. 3: Search dynamics and final heuristic fronts across four tasks.
(a) Mean heuristic-front HV with $`\pm`$ std shading. (b) Aggregated
final heuristic Pareto fronts obtained by nondominated filtering.

Ablations.

|                       |                |                   |                |                   |
| --------------------- | -------------- | ----------------- | -------------- | ----------------- |
|                       | Bi-TSP20       |                   | Tri-TSP20      |                   |
| Variant               | HV$`\uparrow`$ | IGD$`\downarrow`$ | HV$`\uparrow`$ | IGD$`\downarrow`$ |
| HEMO                  | 0.9583         | 0.0046            | 0.9330         | 0.0084            |
| w/o harness evolution | 0.6133         | 0.0364            | 0.5754         | 0.0462            |
| w/o discounted UCB    | 0.8766         | 0.0097            | 0.8318         | 0.0153            |
| w/o global memory     | 0.7879         | 0.0122            | 0.7942         | 0.0168            |
| w/o retrieved context | 0.6842         | 0.0176            | 0.6366         | 0.0286            |

TABLE V: Ablation study of HEMO on Bi-TSP20 and Tri-TSP20, averaged over
four independent runs. HV and IGD for each variant are computed from the
aggregated non-dominated solution fronts of all heuristics in the final
heuristic Pareto front.

We ablate the main components of HEMO on two TSP tasks under SEMO.
Table V shows that the unevolved seed harness performs the worst,
lowering HV by $`0.3450`$ on Bi-TSP and $`0.3576`$ on Tri-TSP. Replacing
the discounted UCB with sequential module selection consistently worsens
HV and IGD, supporting adaptive credit assignment among the evolving
decision modules. Restricting memory access to records produced by the
current harness state further reduces performance, while removing the
retrieved memory context from subsequent search decisions causes an even
larger drop. These results indicate that the gains of HEMO arise jointly
from stateful harness self-evolution, adaptive module scheduling, and
memory filesystem, and that these benefits remain visible after
cross-task transfer.

Cost and performance across LLM backbones. We further evaluate HEMO with
different LLM backbones to examine the trade-off between search
performance and computational cost. Table VI reports token consumption,
API cost, wall-clock runtime, HV, and empirical IGD on Bi-CVRP and its
transferred Bi-SPDP task.

The comparison highlights a clear cost–performance trade-off across
different LLM backbones. GPT-4.1-nano is among the fastest and least
expensive models, but produces weaker final heuristic performance than
the stronger backbones. This motivates its use for high-volume candidate
generation during harness self-evolution, where a large number of
evaluations make inference speed and cost particularly important.

For inference with a fixed selected harness state, GPT-5-nano provides a
stronger overall balance between search quality and computational cost.
It achieves the best HV and IGD on Bi-CVRP while remaining substantially
less expensive to use than Claude Haiku 4.5 and the Qwen backbones. On
Bi-SPDP, several larger models obtain slightly better final solution
quality, but at considerably higher API cost or substantially longer
wall-clock runtime. We therefore use GPT-5-nano as the common inference
backbone for HEMO and all LLM-based AOD baselines in the main
experiments, providing a strong and relatively cost-efficient model
under a unified evaluation setting.

|                   |                         |                         |                              |                |                   |
| ----------------- | ----------------------- | ----------------------- | ---------------------------- | -------------- | ----------------- |
|                   |                         |                         |                              |                |                   |
| Bi-CVRP           |                         |                         |                              |                |                   |
|                   |                         |                         |                              |                |                   |
| Model             | Token (M)$`\downarrow`$ | Cost (\$)$`\downarrow`$ | Wall-clock (h)$`\downarrow`$ | HV$`\uparrow`$ | IGD$`\downarrow`$ |
|                   |                         |                         |                              |                |                   |
| GPT-5-nano        | 49.00                   | 7.46                    | 44.54                        | 0.6173         | 0.0082            |
| GPT-4.1-nano      | 29.80                   | 3.82                    | 13.95                        | 0.5832         | 0.0355            |
| Claude Haiku 4.5  | 45.51                   | 75.15                   | 12.63                        | 0.6015         | 0.0159            |
| Qwen3.5-27b       | 56.30                   | 32.74                   | 106.24                       | 0.5960         | 0.0306            |
| Qwen3.5-122b-a10b | 38.82                   | 31.29                   | 80.44                        | 0.5914         | 0.0414            |
| DeepSeek-V3.2     | 28.31                   | 6.18                    | 28.05                        | 0.6053         | 0.0162            |
|                   |                         |                         |                              |                |                   |
| Bi-SPDP           |                         |                         |                              |                |                   |
|                   |                         |                         |                              |                |                   |
| Model             | Token (M)$`\downarrow`$ | Cost (\$)$`\downarrow`$ | Wall-clock (h)$`\downarrow`$ | HV$`\uparrow`$ | IGD$`\downarrow`$ |
|                   |                         |                         |                              |                |                   |
| GPT-5-nano        | 29.06                   | 3.83                    | 18.62                        | 0.7617         | 0.0167            |
| GPT-4.1-nano      | 11.05                   | 1.42                    | 7.62                         | 0.7540         | 0.0272            |
| Claude Haiku 4.5  | 52.65                   | 86.94                   | 14.99                        | 0.7618         | 0.0165            |
| Qwen3.5-27b       | 28.41                   | 16.52                   | 64.95                        | 0.7674         | 0.0103            |
| Qwen3.5-122b-a10b | 32.27                   | 26.01                   | 52.22                        | 0.7625         | 0.0159            |
| DeepSeek-V3.2     | 20.26                   | 4.42                    | 15.75                        | 0.7642         | 0.0141            |
|                   |                         |                         |                              |                |                   |

TABLE VI: Cost and performance of HEMO under different LLM backbones on
Bi-CVRP and Bi-SPDP with $`N=20`$. Performance is evaluated separately
on 50 test instances for each task.

### V-C Limitations and Future Directions

Model accessibility. The Proposer and Realizer currently use proprietary
language models, making harness self-evolution dependent on external API
access and cost. Adapting smaller or open weight models to these roles,
potentially through distillation of successful harness design
trajectories, could make the framework more accessible.

Evaluation cost and cross-task memory transfer. Candidate evaluation
remains computationally demanding, as assessing a designed candidate
requires executing it on multiple problem instances. While HEMO reuses
accumulated memory within a task, our cross-task experiments transfer
the harness rather than the task-specific memory accumulated during
search. A promising extension is a transferable memory filesystem that
distinguishes reusable design knowledge from observations and evaluation
records specific to each task. Such a mechanism could reduce redundant
exploration and evaluation on new tasks, while requiring safeguards
against negative transfer from incompatible prior experience.

Generalization across tasks. Although HEMO-SEMO outperforms PMOCO in
several settings, including the larger size Bi-TSP and Tri-TSP
experiments, its advantage is not uniform across problem families. PMOCO
remains stronger on Bi-CVRP, indicating that the relative effectiveness
of the two approaches depends on the target problem. An important
direction is therefore to investigate how design datasets for operators
and evaluators can better support generalization across instance sizes
and distributions. In particular, more diverse design instances and
evaluation criteria that explicitly assess robustness to distribution
shifts may help produce more broadly transferable operators.

## VI Conclusion

We present HEMO, a stateful harness self-evolution framework for
LLM-based automatic operator design in multi-objective combinatorial
optimization. By adapting the harness itself through localized state
transitions while preserving long-term optimization experience in a
memory filesystem, HEMO enables search control to co-evolve with the
operator design process. Comparing against state-of-the-art LLM-based
AOD methods, HEMO achieves strong performance across diverse tasks and
two different evolutionary backbones, while also exhibiting effective
intra-family cross-task transfer. We believe HEMO opens a promising
direction in which the harness itself becomes a persistent and adaptive
optimization object, enabling more effective long-horizon and
transferable operator design.

## References

- \[1\] N. Jozefowiez, F. Semet, and E. Talbi (2008) Multi-objective
  vehicle routing problems. European Journal of Operational Research 189
  (2), pp. 293–309. External Links:
  [Document](https://dx.doi.org/10.1016/j.ejor.2007.05.055) Cited by:
  §I.
- \[2\] H. Hoogeveen (2005) Multicriteria scheduling. European Journal
  of operational research 167 (3), pp. 592–623. Cited by: §I.
- \[3\] T. Lust and J. Teghem (2012) The multiobjective multidimensional
  knapsack problem: a survey and a new approach. International
  Transactions in Operational Research 19 (4), pp. 495–520. Cited by:
  §B-A, §I, §II-B.
- \[4\] S. Zajac and S. Huber (2021) Objectives and methods in
  multi-objective routing problems: a survey and classification scheme.
  European journal of operational research 290 (1), pp. 1–25. Cited by:
  §I.
- \[5\] M. Ehrgott, X. Gandibleux, and A. Przybylski (2016) Exact
  methods for multi-objective combinatorial optimisation. In Multiple
  criteria decision analysis: State of the art surveys, pp. 817–850.
  Cited by: §I, §III-A.
- \[6\] A. Blot, M. Kessaci, and L. Jourdan (2018) Survey and
  unification of local search techniques in metaheuristics for
  multi-objective combinatorial optimisation: a. blot et al.. Journal of
  Heuristics 24 (6), pp. 853–877. Cited by: §I.
- \[7\] K. Deb, A. Pratap, S. Agarwal, and T. Meyarivan (2002) A fast
  and elitist multiobjective genetic algorithm: nsga-ii. IEEE
  transactions on evolutionary computation 6 (2), pp. 182–197. Cited by:
  §C-B, §H-B, §I, §II-B, §III-A, §IV-C, §V.
- \[8\] Q. Zhang and H. Li (2007) MOEA/d: a multiobjective evolutionary
  algorithm based on decomposition. IEEE Transactions on evolutionary
  computation 11 (6), pp. 712–731. Cited by: §H-B, §I, §II-B, §V.
- \[9\] X. Lin, Z. Yang, and Q. Zhang (2022) Pareto set learning for
  neural multi-objective combinatorial optimization. arXiv preprint
  arXiv:2203.15386. Cited by: §I, §II-B, §V-B, §V-B, §V.
- \[10\] J. Chen, Z. Zhang, Z. Cao, Y. Wu, Y. Ma, T. Ye, and J.
  Wang (2023) Neural multi-objective combinatorial optimization with
  diversity enhancement. Advances in Neural Information Processing
  Systems 36, pp. 39176–39188. Cited by: §I, §II-B.
- \[11\] C. Wang, Z. Yu, S. McAleer, T. Yu, and Y. Yang (2024) ASP:
  learn a universal neural solver!. IEEE Transactions on Pattern
  Analysis and Machine Intelligence 46 (6), pp. 4102–4114. Cited by: §I.
- \[12\] E. K. Burke, M. Gendreau, M. Hyde, G. Kendall, G. Ochoa, E.
  Özcan, and R. Qu (2013) Hyper-heuristics: a survey of the state of the
  art. Journal of the Operational Research Society 64 (12),
  pp. 1695–1724. Cited by: §I, §II-A.
- \[13\] B. Romera-Paredes, M. Barekatain, A. Novikov, M. Balog, M. P.
  Kumar, E. Dupont, F. J. Ruiz, J. S. Ellenberg, P. Wang, O. Fawzi, et
  al. (2024) Mathematical discoveries from program search with large
  language models. Nature 625 (7995), pp. 468–475. Cited by: §I, §II-A.
- \[14\] F. Liu, X. Tong, M. Yuan, X. Lin, F. Luo, Z. Wang, Z. Lu,
  and Q. Zhang (2024) Evolution of heuristics: towards efficient
  automatic algorithm design using large language model. arXiv preprint
  arXiv:2401.02051. Cited by: §H-B, §I, §II-A, §V.
- \[15\] H. Ye, J. Wang, Z. Cao, F. Berto, C. Hua, H. Kim, J. Park,
  and G. Song (2024) Reevo: large language models as hyper-heuristics
  with reflective evolution. Advances in neural information processing
  systems 37, pp. 43571–43608. Cited by: §I, §II-A.
- \[16\] Y. Huang, S. Wu, W. Zhang, J. Wu, L. Feng, and K. C. Tan (2025)
  Autonomous multiobjective optimization using large language model.
  IEEE Transactions on Evolutionary Computation 30 (2), pp. 594–608.
  Cited by: §I, §II-B.
- \[17\] S. Yao, F. Liu, X. Lin, Z. Lu, Z. Wang, and Q. Zhang (2025)
  Multi-objective evolution of heuristic using large language model. In
  Proceedings of the AAAI Conference on Artificial Intelligence, Vol.
  39, pp. 27144–27152. Cited by: §H-B, §I, §II-B, §V.
- \[18\] H. M. Hieu, H. Phan, T. D. Doan, T. Dao, C. D. Tran,
  and H. T. T. Binh (2026) Pareto-grid-guided large language models for
  fast and high-quality heuristics design in multi-objective
  combinatorial optimization. In Proceedings of the AAAI Conference on
  Artificial Intelligence, Vol. 40, pp. 36964–36972. Cited by: §H-B,
  §H-B, §H-B, §I, §II-B, §V.
- \[19\] J. Qiu, X. Chen, L. Ge, L. Lin, Z. Lu, and Q. Zhang (2026)
  Evolving interdependent operators with large language models for
  multi-objective combinatorial optimization. In International
  Conference on Machine Learning (ICML), External Links:
  [Link](https://arxiv.org/abs/2601.17899) Cited by: §C-B, §H-A, §H-B,
  §H-B, §I-A, §I, §II-B, §V.
- \[20\] Y. Lee, R. Nair, Q. Zhang, K. Lee, O. Khattab, and C.
  Finn (2026) Meta-harness: end-to-end optimization of model harnesses.
  External Links: 2603.28052, [Link](https://arxiv.org/abs/2603.28052)
  Cited by: §I, §I, §II-C.
- \[21\] J. Li, X. Xiao, Y. Zhang, C. Liu, L. Zhao, X. Liao, Y. Ji, J.
  Wang, J. Gu, Y. Ge, et al. (2026) Agent harness engineering: a survey.
  OpenReview preprint. Cited by: §I, §II-C.
- \[22\] A. Novikov, N. Vũ, M. Eisenberger, E. Dupont, P. Huang, A. Z.
  Wagner, S. Shirobokov, B. Kozlovskii, F. J. Ruiz, A. Mehrabian, et
  al. (2025) Alphaevolve: a coding agent for scientific and algorithmic
  discovery. arXiv preprint arXiv:2506.13131. Cited by: §I, §II-A.
- \[23\] Y. Shi, J. Zhou, W. Song, J. Bi, Y. Wu, Z. Cao, and J.
  Zhang (2026) Generalizable heuristic generation through llms with
  meta-optimization. In International Conference on Learning
  Representations, Vol. 2026, pp. 119314–119349. Cited by: §I, §II-A.
- \[24\] A. Qu, H. Zheng, Z. Zhou, Y. Yan, Y. Tang, S. Y. Ong, F.
  Hong, K. Zhou, C. Jiang, M. Kong, et al. (2026) Coral: towards
  autonomous multi-agent evolution for open-ended discovery. arXiv
  preprint arXiv:2604.01658. Cited by: §I, §II-C.
- \[25\] N. Pillay and R. Qu (2021) Automated design of machine learning
  and search algorithms. Springer. Cited by: §II-A.
- \[26\] W. B. Langdon and R. Poli (2002) Foundations of genetic
  programming. Vol. 90, Springer. Cited by: §II-A.
- \[27\] N. Zhang, Z. Cao, J. Zhou, C. Zhang, and Y. Ong (2026) An
  agentic framework with llms for solving complex vehicle routing
  problems. In International Conference on Learning Representations,
  Vol. 2026, pp. 114166–114206. Cited by: §II-A.
- \[28\] K. Xu, J. Wang, N. Zhang, Y. Wu, Y. Wang, and Z. Cao (2026)
  Dream-COP: guiding algorithm discovery for combinatorial optimization
  problems in an experience world. External Links: 2610.36618,
  [Link](https://arxiv.org/abs/2610.36618) Cited by: §II-A.
- \[29\] Z. Zheng, Z. Xie, Z. Wang, and B. Hooi (2025) Monte carlo tree
  search for comprehensive exploration in llm-based automatic heuristic
  design. arXiv preprint arXiv:2501.08603. Cited by: §II-A.
- \[30\] J. Zhu, C. Zhang, R. Zhu, C. Zhang, and Z. Cao (2026)
  SimpleEvol: an agent-loop framework for LLM-driven automated heuristic
  design with minimal human priors. In Advances in Neural Information
  Processing Systems, Cited by: §II-A.
- \[31\] N. van Stein and T. Bäck (2025) LLaMEA: a large language model
  evolutionary algorithm for automatically generating metaheuristics.
  IEEE Transactions on Evolutionary Computation 29 (2), pp. 331–345.
  External Links:
  [Document](https://dx.doi.org/10.1109/TEVC.2024.3497793) Cited by:
  §II-A.
- \[32\] W. Li, N. van Stein, T. Bäck, and E. Raponi (2026) Llamea-bo: a
  large language model evolutionary algorithm for automatically
  generating bayesian optimization algorithms. In Proceedings of the
  Genetic and Evolutionary Computation Conference, pp. 909–918. Cited
  by: §II-A.
- \[33\] Z. Ma, H. Guo, Y. Gong, J. Zhang, and K. C. Tan (2025) Toward
  automated algorithm design: a survey and practical guide to
  meta-black-box-optimization. IEEE Transactions on Evolutionary
  Computation 30 (2), pp. 667–687. Cited by: §II-A.
- \[34\] L. Paquete, M. Chiarandini, and T. Stützle (2004) Pareto local
  optimum sets in the biobjective traveling salesman problem: an
  experimental study. In Metaheuristics for multiobjective optimisation,
  pp. 177–199. Cited by: §II-B.
- \[35\] M. Laumanns, L. Thiele, and E. Zitzler (2004) Running time
  analysis of multiobjective evolutionary algorithms on pseudo-boolean
  functions. IEEE Transactions on Evolutionary Computation 8 (2),
  pp. 170–182. Cited by: §C-A, §C-A, §II-B, §III-A, §V.
- \[36\] S. Verma, M. Pant, and V. Snasel (2021) A comprehensive review
  on nsga-ii for multi-objective combinatorial optimization problems.
  IEEE access 9, pp. 57757–57791. Cited by: Appendix B, §C-B, §II-B, §V.
- \[37\] Y. Xu, H. Zhang, L. Huang, R. Qu, and Y. Nojima (2023) A pareto
  front grid guided multi-objective evolutionary algorithm. Applied Soft
  Computing 136, pp. 110095. Cited by: §H-B, §II-B, §V.
- \[38\] J. Chen, J. Wang, Z. Zhang, Z. Cao, T. Ye, and S. Chen (2023)
  Efficient meta neural heuristic for multi-objective combinatorial
  optimization. Advances in neural information processing systems 36,
  pp. 56825–56837. Cited by: §II-B.
- \[39\] H. Zhang, J. Shi, J. Sun, Q. Zhang, and Z. Xu (2025) Neuro-pls:
  a generalizable local search framework for multi-objective
  combinatorial optimization. IEEE Transactions on Evolutionary
  Computation. Cited by: §II-B.
- \[40\] J. Chen, Z. Cao, J. Wang, Y. Wu, H. Qin, Z. Zhang, and Y.
  Gong (2025) Rethinking neural multi-objective combinatorial
  optimization via neat weight embedding. In International Conference on
  Learning Representations, Vol. 2025, pp. 48510–48529. Cited by: §II-B.
- \[41\] D. Forniés-Tabuenca, A. Uribe, U. Otamendi, A. Artetxe, J. C.
  Rivera, and O. L. de Lacalle (2025) REMoH: a reflective evolution of
  multi-objective heuristics approach via large language models. arXiv
  preprint arXiv:2506.07759. Cited by: §II-B.
- \[42\] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N.
  Goyal, H. Küttler, M. Lewis, W. Yih, T. Rocktäschel, et al. (2020)
  Retrieval-augmented generation for knowledge-intensive nlp tasks.
  Advances in neural information processing systems 33, pp. 9459–9474.
  Cited by: §II-C.
- \[43\] S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan,
  and Y. Cao (2022) React: synergizing reasoning and acting in language
  models. arXiv preprint arXiv:2210.03629. Cited by: §II-C.
- \[44\] N. Shinn, F. Cassano, A. Gopinath, K. Narasimhan, and S.
  Yao (2023) Reflexion: language agents with verbal reinforcement
  learning. Advances in neural information processing systems 36,
  pp. 8634–8652. Cited by: §II-C.
- \[45\] L. Pan, L. Zou, S. Guo, J. Ni, and H. Zheng (2026)
  Natural-language agent harnesses. arXiv preprint arXiv:2603.25723.
  Cited by: §II-C.
- \[46\] Y. Zeng, X. Chen, Y. Ong, J. Tang, and Y. Xiang (2016)
  Structured memetic automation for online human-like social behavior
  learning. IEEE Transactions on Evolutionary Computation 21 (1),
  pp. 102–115. Cited by: §II-C.
- \[47\] J. Dong, C. Wang, X. Lin, M. Gong, S. Wang, Y. Wen, J. Liu, C.
  Huang, G. G. Yen, X. Yao, et al. (2026) Evolutionary computation for
  trustworthy ai: from attacks and defenses to self-evolving era. arXiv
  preprint arXiv:2610.02996. Cited by: §II-C.
- \[48\] S. Hu, C. Lu, and J. Clune (2025) Automated design of agentic
  systems. In International Conference on Learning Representations, Vol.
  2025, pp. 21344–21377. Cited by: §II-C.
- \[49\] J. Zhang, J. Xiang, Z. Yu, F. Teng, X. Chen, J. Chen, M.
  Zhuge, X. Cheng, S. Hong, J. Wang, et al. (2025) Aflow: automating
  agentic workflow generation. In International Conference on Learning
  Representations, Vol. 2025, pp. 34040–34077. Cited by: §II-C.
- \[50\] J. Zhang, S. Hu, C. Lu, R. Lange, and J. Clune (2026) Darwin
  gödel machine: open-ended evolution of self-improving agents. In
  International Conference on Learning Representations, Vol. 2026,
  pp. 104223–104294. Cited by: §II-C.
- \[51\] Z. Xu, Y. Zhang, W. Bao, H. Wang, M. Chen, H. Ye, W. Jiang, H.
  Yan, and J. Wang (2026) AutoEP: llms-driven automation of
  hyperparameter evolution for metaheuristic algorithms. In
  International Conference on Learning Representations, Vol. 2026,
  pp. 139927–139945. Cited by: §II-C.
- \[52\] C. Wang, L. Li, L. Jiao, J. Zhao, F. Liu, and S. Yang (2026)
  Learning evolution via optimization knowledge adaptation. IEEE
  Transactions on Pattern Analysis and Machine Intelligence 48 (9),
  pp. 10442–10459. External Links:
  [Document](https://dx.doi.org/10.1109/TPAMI.2026.3686919) Cited by:
  §II-C.
- \[53\] H. Zhang, S. Zhang, K. Li, C. Zhang, Y. Chen, Y. Zhang, L. Bai,
  and S. Hu (2026) Self-harness: harnesses that improve themselves.
  External Links: 2606.09498, [Link](https://arxiv.org/abs/2606.09498)
  Cited by: §II-C.
- \[54\] M. Ehrgott (2005) Multicriteria optimization. Springer. Cited
  by: §III-A.
- \[55\] A. Herzel, S. Ruzika, and C. Thielen (2021) Approximation
  methods for multiobjective optimization problems: a survey. INFORMS
  Journal on Computing 33 (4), pp. 1284–1299. Cited by: §III-A.
- \[56\] X. Chen and Y. S. Ong (2012) A conceptual modeling of meme
  complexes in stochastic search. IEEE Transactions on Systems, Man, and
  Cybernetics, Part C (Applications and Reviews) 42 (5), pp. 612–625.
  Cited by: §IV-A.
- \[57\] A. Garivier and E. Moulines (2011) On upper-confidence bound
  policies for switching bandit problems. In International conference on
  algorithmic learning theory, pp. 174–188. Cited by: §G-B, §IV-A.
- \[58\] P. Brandimarte (1993) Routing and scheduling in a flexible job
  shop by tabu search. Annals of Operations research 41 (3),
  pp. 157–183. Cited by: §V.
- \[59\] G. Mavrotas, J. R. Figueira, and K. Florios (2009) Solving the
  bi-objective multi-dimensional knapsack problem exploiting the concept
  of core. Applied Mathematics and Computation 215 (7), pp. 2502–2514.
  Cited by: §J-B, §B-A.
- \[60\] X. Liao and C. Ting (2013) Solving the biobjective selective
  pickup and delivery problem with memetic algorithm. In 2013 IEEE
  Symposium on Computational Intelligence in Production and Logistics
  Systems (CIPLS), pp. 107–114. Cited by: §J-B, §B-B.
- \[61\] T. Lust and J. Teghem (2010) The multiobjective traveling
  salesman problem: a survey and a new approach. In Advances in
  Multi-Objective Nature Inspired Computing, pp. 119–141. Cited by:
  §J-B, §B-C.
- \[62\] G. Zhang, X. Shao, P. Li, and L. Gao (2009) An effective hybrid
  particle swarm optimization algorithm for multi-objective flexible
  job-shop scheduling problem. Computers & Industrial Engineering 56
  (4), pp. 1309–1318. Cited by: §J-B, §B-D.
- \[63\] J. Li, Q. Pan, and Y. Liang (2010) An effective hybrid tabu
  search algorithm for multi-objective flexible job-shop scheduling
  problems. Computers & Industrial Engineering 59 (4), pp. 647–662.
  Cited by: §J-B, §B-D.
- \[64\] M. Laumanns, L. Thiele, K. Deb, and E. Zitzler (2002) Combining
  convergence and diversity in evolutionary multiobjective optimization.
  Evolutionary Computation 10 (3), pp. 263–282. External Links:
  [Document](https://dx.doi.org/10.1162/106365602760234108) Cited by:
  §J-B, §H-A.
- \[65\] J. Knowles and D. Corne (2003) Properties of an adaptive
  archiving algorithm for storing nondominated vectors. IEEE
  Transactions on Evolutionary Computation 7 (2), pp. 100–116. Cited by:
  §J-B, §H-A.
- \[66\] P. Chen, J. Liang, K. Qiao, H. Song, P. N. Suganthan, L. Dai,
  and X. Ban (2025) A reinforced neighborhood search method combined
  with genetic algorithm for multi-objective multi-robot transportation
  system. IEEE Transactions on Intelligent Transportation Systems 26
  (8), pp. 12586–12599. Cited by: §J-B, §H-A.
- \[67\] R. Li, L. Wang, W. Gong, and F. Ming (2024) An evolutionary
  multitasking memetic algorithm for multiobjective distributed
  heterogeneous welding flow shop scheduling. IEEE Transactions on
  Evolutionary Computation 29 (6), pp. 2287–2298. Cited by: §J-B, §H-A.

## Appendix Contents

## Appendix A Multi-Objective Performance Metrics

We evaluate the quality of the Pareto-front approximations using two
widely adopted multi-objective optimization metrics, namely Hypervolume
(HV) and Inverted Generational Distance (IGD). Both metrics jointly
reflect convergence toward high-quality trade-off solutions and the
coverage of the obtained Pareto front, but evaluate these properties
from different perspectives. Higher HV and lower IGD indicate better
performance.

### A-A Hypervolume

Hypervolume. Given a non-dominated objective set
$`P=\{\mathbf{y}^{1},\ldots,\mathbf{y}^{K}\}\subset\mathbb{R}^{M}`$ and
a reference point $`\mathbf{r}=(r_{1},\ldots,r_{M})^{\top}`$ that is
dominated by all points of interest under the minimization convention,
the Hypervolume (HV) measures the volume of the objective-space region
dominated by $`P`$ and bounded by $`\mathbf{r}`$. Formally,

```math
\mathrm{HV}_{\mathbf{r}}(P)=\lambda_{M}\left(\bigcup_{\mathbf{y}\in P}[y_{1},r_{1}]\times\cdots\times[y_{M},r_{M}]\right), \tag{8}
```

where $`\lambda_{M}(\cdot)`$ denotes the $`M`$-dimensional Lebesgue
measure.

HV simultaneously rewards convergence and diversity because solutions
closer to the Pareto front extend the dominated region toward better
objective values, while well-distributed non-dominated solutions cover a
broader region of the objective space. Therefore, a larger HV value
indicates a better Pareto-front approximation.

Because different MOCOPs can have substantially different objective
scales, making direct comparison across problem settings difficult, we
report normalized HV. Given an ideal point
$`\mathbf{z}=(z_{1},\ldots,z_{M})^{\top}`$, the normalized HV is
computed as

```math
\mathrm{HV}^{\prime}_{\mathbf{r}}(P)=\frac{\mathrm{HV}_{\mathbf{r}}(P)}{\prod_{m=1}^{M}|r_{m}-z_{m}|}. \tag{9}
```

The same reference and ideal points are used for all compared methods on
a given benchmark setting. Their construction and the values used for
each problem are detailed in Appendix A-C.

### A-B Inverted Generational Distance

Inverted Generational Distance. IGD evaluates an approximation from the
perspective of a reference Pareto front. Let $`Q`$ denote a reference
set representing the target Pareto front and let $`P`$ denote the
non-dominated set obtained by an algorithm. IGD is defined as

```math
\mathrm{IGD}(P,Q)=\frac{1}{|Q|}\sum_{\mathbf{q}\in Q}\min_{\mathbf{p}\in P}\left\|\mathbf{q}-\mathbf{p}\right\|_{2}, \tag{10}
```

where $`\|\cdot\|_{2}`$ denotes Euclidean distance.

For every point on the reference front, IGD measures the distance to its
closest solution in the approximation and then averages these distances
over the entire reference front. Consequently, a low IGD requires both
good convergence and sufficient coverage, since an approximation
concentrated in only a small region of the Pareto front will retain
large distances to uncovered reference points. Lower IGD is therefore
better.

When an exact Pareto front is unavailable, we construct the reference
front from the union of the solution sets produced by all compared
methods and retain the non-dominated subset. The same reference front is
then used to evaluate every method under the corresponding benchmark
setting.

### A-C Objective Normalization and Reference Points

All objectives are represented under a minimization convention before
metric computation. We use fixed problem-specific and size-specific
reference and ideal points, as listed in Table VII. These points are
shared by the compared methods within each setting.

|          |      |                                |                            |
| -------- | ---- | ------------------------------ | -------------------------- |
| Problem  | Size | Reference point $`\mathbf{r}`$ | Ideal point $`\mathbf{z}`$ |
| Bi-KP    | 50   | $`(-5,-5)`$                    | $`(-30,-30)`$              |
|          | 100  | $`(-20,-20)`$                  | $`(-50,-50)`$              |
|          | 200  | $`(-30,-30)`$                  | $`(-75,-75)`$              |
| Bi-MDKP  | 50   | $`(-5,-5)`$                    | $`(-30,-30)`$              |
|          | 100  | $`(-20,-20)`$                  | $`(-50,-50)`$              |
|          | 200  | $`(-30,-30)`$                  | $`(-85,-85)`$              |
| Bi-CVRP  | 20   | $`(30,8)`$                     | $`(0,0)`$                  |
|          | 50   | $`(45,8)`$                     | $`(0,0)`$                  |
|          | 100  | $`(80,8)`$                     | $`(0,0)`$                  |
| Bi-SPDP  | 20   | $`(31.1,68.2)`$                | $`(0,0)`$                  |
|          | 50   | $`(77.8,160.6)`$               | $`(0,0)`$                  |
|          | 100  | $`(155.6,325.6)`$              | $`(0,0)`$                  |
| Bi-TSP   | 20   | $`(20,20)`$                    | $`(0,0)`$                  |
|          | 50   | $`(35,35)`$                    | $`(0,0)`$                  |
|          | 100  | $`(65,65)`$                    | $`(0,0)`$                  |
| Tri-TSP  | 20   | $`(20,20,20)`$                 | $`(0,0,0)`$                |
|          | 50   | $`(35,35,35)`$                 | $`(0,0,0)`$                |
|          | 100  | $`(65,65,65)`$                 | $`(0,0,0)`$                |
| Bi-FJSP  | All  | $`(1.1,1.1)`$                  | $`(0,0)`$                  |
| Tri-FJSP | All  | $`(1.1,1.1,1.1)`$              | $`(0,0,0)`$                |

TABLE VII: Reference points and ideal points for the MOCOP benchmarks.

FJSP objective normalization. For Bi-FJSP and Tri-FJSP, raw objective
values are divided by an instance-specific scale determined from
processing times, independently of the solutions produced by the
compared methods. For instance $`I`$, this scale is

```math
S_{I}=\sum_{o\in\mathcal{O}_{I}}\max_{k\in\mathcal{M}_{o}}p_{ok}, \tag{11}
```

where $`\mathcal{O}_{I}`$ is the set of operations, $`\mathcal{M}_{o}`$
contains the eligible machines for operation $`o`$, and $`p_{ok}`$ is
its processing time on machine $`k`$. The normalized objectives are

```math
f^{\prime}_{m}(\mathbf{x})=\frac{f_{m}(\mathbf{x})}{S_{I}}. \tag{12}
```

In this normalized objective space, we use the ideal point
$`\mathbf{z}=\mathbf{0}`$ and the HV reference point

```math
\mathbf{r}^{*}=(1.1,\ldots,1.1)^{\top}, \tag{13}
```

with two components for Bi-FJSP and three for Tri-FJSP. This scaling
does not use empirical ideal or nadir points estimated from the compared
methods’ solution fronts.

Other benchmarks and HV scaling. For the knapsack, routing, and
traveling salesman benchmarks, HV is computed using the fixed reference
and ideal points in Table VII. The reported HV is normalized by the
reference box volume:

```math
\mathrm{HV}_{\mathrm{norm}}(\mathcal{P})=\frac{\mathrm{HV}(\mathcal{P};\mathbf{r})}{\prod_{m=1}^{M}(r_{m}-z_{m})}, \tag{14}
```

where $`\mathcal{P}`$, $`\mathbf{r}`$, and $`\mathbf{z}`$ are expressed
in the same objective space.

## Appendix B Benchmark Problems

We evaluate HEMO on eight multi-objective combinatorial optimization
tasks spanning four well-studied families, covering _knapsack_,
_routing_, _traveling salesman_, and _scheduling_. These families are
among the most extensively studied classes of MOCOPs in the evolutionary
optimization literature \[36\]. For each family, one task is used for
harness self-evolution and a related task for intra-family cross-task
generalization, with source-to-target pairs of Bi-KP to Bi-MDKP, Bi-CVRP
to Bi-SPDP, Bi-TSP to Tri-TSP, and Bi-FJSP to Tri-FJSP. The benchmark
configuration is summarized in Table VIII. Detailed harness
self-evolution and inference settings are provided in Appendix H-B.

|            |          |                                                    |                        |
| ---------- | -------- | -------------------------------------------------- | ---------------------- |
| Family     | Problem  | Objectives                                         | Final test instances   |
| Knapsack   | Bi-KP    | two collected profits                              | $`n\in\{50,100,200\}`$ |
| Knapsack   | Bi-MDKP  | two collected profits                              | $`n\in\{50,100,200\}`$ |
| Routing    | Bi-CVRP  | total distance; longest route                      | $`n\in\{20,50,100\}`$  |
| Routing    | Bi-SPDP  | total distance; required vehicle capacity          | $`n\in\{20,50,100\}`$  |
| TSP        | Bi-TSP   | two tour lengths                                   | $`n\in\{20,50,100\}`$  |
| TSP        | Tri-TSP  | three tour lengths                                 | $`n\in\{20,50,100\}`$  |
| Scheduling | Bi-FJSP  | makespan; maximum machine load                     | Mk01–Mk15              |
| Scheduling | Tri-FJSP | makespan; maximum machine load; total machine load | Mk01–Mk15              |

TABLE VIII: Overview of the MOCOP benchmarks used in our experiments.
Each synthetic problem size contains $`50`$ fixed test instances. For
FJSP, Mk15 is used during operator design for NSGA-II, while all 15
Brandimarte instances are used for final evaluation.

### B-A Knapsack Problems

Bi-objective Knapsack Problem (Bi-KP). The bi-objective knapsack problem
extends the classical $`0`$–$`1`$ knapsack problem by associating each
item with two profit values. Given $`n`$ items, let $`w_{i}`$ denote the
weight of item $`i`$, and let $`p_{i}^{(1)}`$ and $`p_{i}^{(2)}`$ denote
its profits under the two objectives. A solution is represented by a
binary vector $`\mathbf{x}\in\{0,1\}^{n}`$, where $`x_{i}=1`$ indicates
that item $`i`$ is selected. The problem is formulated as

```math
\max_{\mathbf{x}\in\{0,1\}^{n}}\left(\sum_{i=1}^{n}p_{i}^{(1)}x_{i},\,\sum_{i=1}^{n}p_{i}^{(2)}x_{i}\right), \tag{15}
```

subject to

```math
\sum_{i=1}^{n}w_{i}x_{i}\leq C, \tag{16}
```

where $`C`$ denotes the knapsack capacity.

The two optimization backbones use different numerical coefficient
scales for Bi-KP. In the SEMO implementation, the weights $`w_{i}`$ and
the two profits $`p_{i}^{(1)}`$ and $`p_{i}^{(2)}`$ are sampled
independently from $`\operatorname{Unif}[0,1)`$. The capacity follows

```math
C=\begin{cases}12.5,&50\leq n<100,\\
25.0,&100\leq n\leq 200.\end{cases} \tag{17}
```

Thus, the tested instances use capacities $`12.5`$, $`25`$, and $`25`$
for $`n=50`$, $`100`$, and $`200`$, respectively.

In the NSGA-II implementation, the weights and both profits are sampled
independently from the discrete uniform distribution
$`\operatorname{Unif}\{1,\ldots,100\}`$, and the capacity is determined
from the generated weights as

```math
C=\left\lfloor 0.5\sum_{i=1}^{n}w_{i}\right\rfloor. \tag{18}
```

Both implementations are evaluated at $`n\in\{50,100,200\}`$, using
$`50`$ fixed test instances for each size.

Bi-objective Multi-dimensional Knapsack Problem (Bi-MDKP). Bi-MDKP
generalizes Bi-KP by introducing multiple resource constraints \[3\].
Each item $`i`$ has two profits $`p_{i}^{(1)}`$ and $`p_{i}^{(2)}`$ and
consumes $`w_{ji}`$ units of resource $`j`$. With $`m`$ resource
constraints, the problem is

```math
\max_{\mathbf{x}\in\{0,1\}^{n}}\left(\sum_{i=1}^{n}p_{i}^{(1)}x_{i},\,\sum_{i=1}^{n}p_{i}^{(2)}x_{i}\right), \tag{19}
```

subject to

```math
\sum_{i=1}^{n}w_{ji}x_{i}\leq C_{j},\qquad j=1,\ldots,m. \tag{20}
```

We use $`m=5`$ resource constraints and a tightness factor $`\tau=0.5`$.

In the SEMO implementation, all resource consumptions $`w_{ji}`$ and
profits $`p_{i}^{(1)},p_{i}^{(2)}`$ are independently sampled from
$`\operatorname{Unif}[0,1)`$, and the capacity of each resource is

```math
C_{j}=\tau\sum_{i=1}^{n}w_{ji}=0.5\sum_{i=1}^{n}w_{ji}. \tag{21}
```

In the NSGA-II implementation, the resource consumptions and profits are
independently sampled from $`\operatorname{Unif}\{1,\ldots,100\}`$, with

```math
C_{j}=\left\lfloor\tau\sum_{i=1}^{n}w_{ji}\right\rfloor=\left\lfloor 0.5\sum_{i=1}^{n}w_{ji}\right\rfloor. \tag{22}
```

We evaluate Bi-MDKP at $`n\in\{50,100,200\}`$, using $`50`$ fixed test
instances for each size. The formulation follows the standard
bi-objective multi-dimensional knapsack setting \[59\].

### B-B Routing Problems

Bi-objective Capacitated Vehicle Routing Problem (Bi-CVRP). Bi-CVRP
considers one depot and $`n`$ customer nodes. Each customer $`i`$ has a
demand $`d_{i}`$, and a homogeneous fleet of vehicles with capacity
$`Q`$ must serve every customer exactly once. Each route starts and ends
at the depot, and the total demand assigned to a route cannot exceed
$`Q`$. Given a set of routes $`\mathcal{R}`$, we minimize

```math
f_{1}(\mathcal{R})=\sum_{r\in\mathcal{R}}\mathrm{len}(r),\qquad f_{2}(\mathcal{R})=\max_{r\in\mathcal{R}}\mathrm{len}(r). \tag{23}
```

The first objective measures total routing cost, whereas the second
penalizes disproportionately long individual routes and therefore
encourages workload balance among vehicles.

For every instance, depot and customer coordinates are sampled
independently and uniformly from $`[0,1)^{2}`$, and customer demands are
sampled independently from $`\operatorname{Unif}\{1,\ldots,9\}`$.
Vehicle capacities are set to $`Q=30`$, $`40`$, and $`50`$ for $`n=20`$,
$`50`$, and $`100`$, respectively. We evaluate $`50`$ fixed instances at
each size $`n\in\{20,50,100\}`$.

Bi-objective Selective Pickup and Delivery Problem (Bi-SPDP). Bi-SPDP
jointly minimizes travel distance and required vehicle capacity \[60\].
A single vehicle starts and ends at a depot, visits every delivery node,
and selects a subset of pickup nodes that supplies the required
commodities. Pickups and deliveries are not paired, so commodities
collected at any pickup node can satisfy any subsequent delivery.

Let $`q_{i}>0`$ denote the supply at a pickup node and $`q_{i}<0`$ the
signed demand at a delivery node, with $`q_{0}=0`$ at the depot. For a
route $`\pi=(0,\pi_{1},\ldots,\pi_{m},0)`$, define the vehicle load
after the $`k`$th visit as

```math
L_{k}=\sum_{j=1}^{k}q_{\pi_{j}},\qquad L_{0}=0. \tag{24}
```

A feasible route visits each selected node once, includes all delivery
nodes, and satisfies $`L_{k}\geq 0`$ throughout the route. The two
minimization objectives are

```math
f_{1}(\pi)=\sum_{k=0}^{m}\|\mathbf{c}_{\pi_{k+1}}-\mathbf{c}_{\pi_{k}}\|_{2},\qquad f_{2}(\pi)=\max_{0\leq k\leq m}L_{k}, \tag{25}
```

where $`\pi_{0}=\pi_{m+1}=0`$ and $`\mathbf{c}_{i}`$ denotes node
coordinates. Thus, vehicle capacity is an objective determined by the
maximum route load, not a fixed capacity constraint.

We construct synthetic instances of this formulation using our own
generator. Here, size $`n`$ counts all nodes, including the depot.
Coordinates are sampled independently and uniformly from $`[0,1)^{2}`$.
The $`n-1`$ non-depot nodes are randomly partitioned into
$`\lfloor(n-1)/2\rfloor`$ pickup nodes and the remaining delivery nodes.
Pickup supplies are sampled uniformly from $`\{1,\ldots,9\}`$ and
delivery demand magnitudes from $`\{1,\ldots,6\}`$. If total supply is
insufficient, pickup supplies are incremented one unit at a time in
round-robin order until they cover total demand. We generate $`50`$
fixed test instances for each $`n\in\{20,50,100\}`$.

For each size, the test reference point is
$`(1.1n\sqrt{2},\,1.1S_{n})`$, where $`S_{n}`$ is the largest total
pickup supply among its test instances. The ideal point is $`(0,0)`$.
The Bi-SPDP reference points in Table VII are rounded to one decimal
place for presentation only. Evaluation uses the full-precision
reference points stored with the instances.

### B-C Traveling Salesman Problems

Bi-objective and Tri-objective TSP. The multi-objective traveling
salesman problem (MOTSP) requires a Hamiltonian tour that visits every
city exactly once and returns to its starting city. We follow the
commonly used synthetic Euclidean MOTSP construction in which each
objective is associated with an independent two-dimensional coordinate
space \[61\].

For an $`M`$-objective instance, city $`i`$ is associated with

```math
\mathbf{c}^{(m)}_{i}\in[0,1)^{2},\qquad m=1,\ldots,M, \tag{26}
```

where all coordinates are sampled independently. The edge cost under
objective $`m`$ is

```math
d_{ij}^{(m)}=\left\|\mathbf{c}^{(m)}_{i}-\mathbf{c}^{(m)}_{j}\right\|_{2}. \tag{27}
```

For a tour $`\pi=(\pi_{1},\ldots,\pi_{n})`$, its objective value is

```math
f_{m}(\pi)=\sum_{k=1}^{n-1}d_{\pi_{k},\pi_{k+1}}^{(m)}+d_{\pi_{n},\pi_{1}}^{(m)}. \tag{28}
```

Bi-TSP uses $`M=2`$ independent coordinate spaces, while Tri-TSP uses
$`M=3`$. Hence, one instance can equivalently be represented by
coordinates in $`[0,1)^{4}`$ and $`[0,1)^{6}`$, respectively. We
evaluate both variants at $`n\in\{20,50,100\}`$, with $`50`$ fixed test
instances at each size.

### B-D Scheduling Problems

Bi-objective and Tri-objective Flexible Job Shop Scheduling. The
flexible job shop scheduling problem (FJSP) consists of a set of jobs,
each containing an ordered sequence of operations. Unlike the standard
job shop scheduling problem, each operation can be processed by one of
several eligible machines, with a potentially different processing time
on each machine. Operations belonging to the same job must satisfy their
precedence constraints, and each machine can process at most one
operation at any time.

Following established multi-objective FJSP formulations \[62, 63\], we
use three common scheduling objectives. Let $`C_{j}`$ denote the
completion time of job $`j`$, and let $`L_{k}`$ denote the total
processing load assigned to machine $`k`$. We define

```math
C_{\max}=\max_{j}C_{j}, \tag{29}
```

```math
L_{\max}=\max_{k}L_{k}, \tag{30}
```

and

```math
L_{\mathrm{sum}}=\sum_{k}L_{k}. \tag{31}
```

Bi-FJSP minimizes $`(C_{\max},L_{\max})`$, whereas Tri-FJSP minimizes
$`(C_{\max},L_{\max},L_{\mathrm{sum}})`$.

For SEMO, heuristic design uses 15 synthetic FJSP instances, each with
20 jobs and a machine count in $`\{5,10,15\}`$. Each job contains 2 to
10 operations, each operation is eligible for 1 to 5 machines, and
processing times are sampled uniformly from the integers 1 to 99. For
NSGA-II, operator design instead uses the Brandimarte instance Mk15.
Consequently, all Brandimarte instances are out of distribution for
SEMO, whereas Mk15 is in distribution and Mk01–Mk14 are held out for
NSGA-II.

The held-out FJSP test suite therefore covers $`n\in\{10,15,20,30\}`$
jobs and machine counts ranging from $`4`$ to $`15`$. Compared with the
knapsack and routing families, FJSP also introduces a qualitatively
different decision structure in which each candidate jointly determines
an operation sequence and a machine assignment while satisfying
precedence and machine-capacity constraints.

## Appendix C Multi-Objective Optimization Backbones

HEMO is evaluated with two multi-objective evolutionary backbones, SEMO
and NSGA-II, which expose substantially different search structures and
operator design spaces. This section describes their procedures and
experimental configurations, and discusses why both backbones are
considered.

### C-A SEMO

Simple Evolutionary Multi-objective Optimization (SEMO) is a minimalist
Pareto-based evolutionary algorithm that maintains a set of mutually
non-dominated solutions \[35\]. Let $`\mathcal{P}_{t}`$ denote the
Pareto archive at iteration $`t`$. Each SEMO iteration consists of the
following steps:

1.  1.  Parent selection. A solution $`\mathbf{x}\in\mathcal{P}_{t}`$ is
        selected from the current archive.
2.  2.  Variation. A problem-specific mutation or neighborhood operator is
        applied to $`\mathbf{x}`$ to produce a candidate solution
        $`\mathbf{x}^{\prime}`$.
3.  3.  Evaluation. The candidate is checked for feasibility and its
        multi-objective fitness vector $`\mathbf{f}(\mathbf{x}^{\prime})`$
        is evaluated.
4.  4.  Pareto archive update. If $`\mathbf{x}^{\prime}`$ is dominated by an
        existing archive member, it is rejected. Otherwise,
        $`\mathbf{x}^{\prime}`$ is inserted and all solutions dominated by
        it are removed.

The archive update can be expressed compactly as

```math
\mathcal{P}_{t+1}=\mathrm{ND}\left(\mathcal{P}_{t}\cup\{\mathbf{x}^{\prime}\}\right), \tag{32}
```

where $`\mathrm{ND}(\cdot)`$ denotes the non-dominated subset.

SEMO is particularly suitable for HEMO for several reasons. First, its
deliberately simple control structure limits manually engineered
population-management mechanisms, making changes induced by the AOD
harness easier to isolate. Second, SEMO follows a lightweight
incremental update in which only one offspring is generated and
evaluated at each iteration. This is especially attractive for harness
evaluation, where each generated heuristic must be executed repeatedly
across optimization instances. The original analysis of SEMO also shows
that, despite its simplicity, it can achieve running time of the same
order as a multistart $`(1+1)`$-EA on the studied bi-objective model
problems  \[35\]. Third, SEMO maintains a variable-size archive
containing the nondominated solutions discovered so far, without
requiring a fixed population size or additional environmental selection.
This provides a direct representation of the evolving trade-offs while
keeping the underlying solver mechanics minimal.

In our implementation, each SEMO run is initialized with $`100`$
randomly generated feasible solutions. Candidate solutions are then
generated and evaluated sequentially, with the Pareto archive updated
after every iteration. We distinguish the relatively small search budget
used to evaluate candidates during harness self-evolution from the
substantially larger budget used for final evaluation. Table IX
summarizes these settings.

|          |              |              |            |            |
| -------- | ------------ | ------------ | ---------- | ---------- |
| Problem  | Design init. | Design steps | Test init. | Test steps |
| Bi-KP    | 100          | 2,000        | 100        | 10,000     |
| Bi-MDKP  | 100          | 2,000        | 100        | 10,000     |
| Bi-CVRP  | 100          | 2,000        | 100        | 10,000     |
| Bi-SPDP  | 100          | 2,000        | 100        | 20,000     |
| Bi-TSP   | 100          | 2,000        | 100        | 20,000     |
| Tri-TSP  | 100          | 2,000        | 100        | 20,000     |
| Bi-FJSP  | 100          | 750          | 100        | 15,000     |
| Tri-FJSP | 100          | 750          | 100        | 15,000     |

TABLE IX: SEMO initialization and iteration budgets. “Design” denotes
evaluation of candidates during harness self-evolution and inference of
HEMO, whereas “test” denotes final evaluation of the selected
candidates.

### C-B NSGA-II

NSGA-II is an elitist, population-based multi-objective evolutionary
algorithm \[7\]. Its design combines non-dominated sorting with
diversity preservation through crowding distance. Unlike SEMO, which
accepts or rejects every candidate immediately, NSGA-II collects an
entire offspring population before performing environmental selection at
the generation level.

Given a parent population $`P_{t}`$ of size $`N`$, one generation
proceeds as follows:

1.  1.  Parent selection. Parent solutions are selected by tournament
        selection. For the knapsack, routing, and TSP implementations,
        tournament fitness is determined by non-dominated rank. In the FJSP
        implementation, rank remains the primary criterion and crowding
        distance is used to break ties in favor of solutions located in less
        populated regions of objective space.
2.  2.  Variation. Problem-specific crossover and mutation operators are
        applied to the selected parents to construct an offspring population
        $`Q_{t}`$.
3.  3.  Population merging. The current parent population and its offspring
        are combined:

    ```math
    R_{t}=P_{t}\cup Q_{t}. \tag{33}
    ```

4.  4.  Non-dominated sorting. The combined population is partitioned into
        successive non-dominated fronts

    ```math
    F_{1},F_{2},\ldots, \tag{34}
    ```

    where $`F_{1}`$ contains the non-dominated members of $`R_{t}`$,
    $`F_{2}`$ contains the non-dominated members after removing
    $`F_{1}`$, and so forth.

5.  5.  Crowding-distance estimation. Within each front, crowding distance
        estimates the density of neighboring solutions in objective space.
        For an interior solution $`\mathbf{x}`$, it is computed as

    ```math
    d(\mathbf{x})=\sum_{m=1}^{M}\frac{f_{m}(\mathbf{x}^{\mathrm{next}})-f_{m}(\mathbf{x}^{\mathrm{prev}})}{f_{m}^{\max}-f_{m}^{\min}},
    ```

    where $`\mathbf{x}^{\mathrm{prev}}`$ and
    $`\mathbf{x}^{\mathrm{next}}`$ are the neighboring solutions after
    sorting the front by objective $`m`$. Boundary solutions are
    assigned infinite crowding distance. Larger values therefore
    indicate less densely populated regions and are preferred when
    diversity must be preserved.

6.  6.  Environmental selection. Complete fronts are inserted into the next
        population $`P_{t+1}`$ in increasing Pareto-rank order. If the next
        front cannot be accommodated in full, the remaining population slots
        are filled by selecting the solutions with the largest crowding
        distances from that front.

These components, including non-dominated sorting, elitist preservation,
crowding distance, and selection, constitute the central control
mechanisms of NSGA-II \[36\]. Compared with SEMO, NSGA-II therefore
exposes a richer set of interactions at the population level and delays
the effect of individual variation decisions until environmental
selection at the end of a generation.

In our implementation, the standard NSGA-II population management
procedure remains fixed, whereas the task-specific variation operators
exposed to the LLM constitute the inner operator design space. We
distinguish three evaluation stages, namely harness self-evolution,
inference with the selected harness, and final testing. During harness
self-evolution, we use small populations and short generation budgets to
compare harness states at low computational cost. During inference, both
the population size and generation budget are doubled to evaluate
candidate operator combinations more thoroughly and improve the
resolution of their quality–runtime comparisons. For example, a
population size of 50 and a generation budget of 15 become 100 and 30,
respectively. These larger solver budgets allow differences between
candidate operator combinations to emerge over a more substantial
optimization process. Final testing uses separate budgets to assess the
selected operators. Table XII summarizes the harness self-evolution and
final test budgets. For comparisons with HEMO designing SEMO heuristics,
all population-based MOEA baselines, including NSGA-II, MOEA/D, and
PFG-MOEA, use a population size of 300 and a generation budget of 300.
For comparisons between baseline NSGA-II and HEMO constructing NSGA-II
operators, both use the same task-specific test budgets listed in
Table XII.

Problem-specific operator design space. The inner design space consists
of task-specific operator implementations injected into the fixed
NSGA-II backbone. Table X lists the design targets and their execution
order, while Table XI summarizes their roles. Within each generation,
the selected offspring population passes through these operators
sequentially before objective evaluation and environmental selection.
Each operator receives and returns a chromosome matrix at the population
level. Operator names identify stable interfaces and their seed
reference operations. The chromosome representation, interface
contracts, and problem-specific decoding and feasibility safeguards
remain fixed.

|          |                                                           |                                                                                                                           |
| -------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Task     | Chromosome representation                                 | Design targets in execution order                                                                                         |
| Bi-TSP   | City permutation                                          | tsp_oropt $`\rightarrow`$ tsp_2opt $`\rightarrow`$ tsp_3opt                                                               |
| Tri-TSP  | City permutation                                          | tsp_oropt $`\rightarrow`$ tsp_2opt $`\rightarrow`$ tsp_3opt                                                               |
| Bi-CVRP  | Customer permutation (giant tour)                         | vrp_oropt $`\rightarrow`$ vrp_swap $`\rightarrow`$ vrp_2opt                                                               |
| Bi-SPDP  | Signed node permutation                                   | vrp_oropt $`\rightarrow`$ vrp_swap $`\rightarrow`$ vrp_2opt                                                               |
| Bi-KP    | Binary item-selection vector                              | kp_bitflip $`\rightarrow`$ kp_crossover $`\rightarrow`$ kp_repair_mutation                                                |
| Bi-MDKP  | Binary item-selection vector                              | kp_bitflip $`\rightarrow`$ kp_crossover $`\rightarrow`$ kp_repair_mutation                                                |
| Bi-FJSP  | Operation-priority random keys and machine-option indices | operation_crossover $`\rightarrow`$ operation_mutation $`\rightarrow`$ machine_crossover $`\rightarrow`$ machine_mutation |
| Tri-FJSP | Operation-priority random keys and machine-option indices | operation_crossover $`\rightarrow`$ operation_mutation $`\rightarrow`$ machine_crossover $`\rightarrow`$ machine_mutation |

TABLE X: NSGA-II operator design targets and default execution order
across the eight tasks. Every named operator is a design target. Arrows
indicate sequential calls on the offspring population, not alternative
operator choices.

|                     |                                                                                                                                                                                                                                           |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Operator name       | Operation and design scope                                                                                                                                                                                                                |
| tsp_oropt           | Relocate a contiguous tour segment by selecting its length, original location, and reinsertion position while preserving the order of nodes within the segment. The reference operator moves one to three consecutive nodes.              |
| tsp_2opt            | Reverse a contiguous tour segment to change its boundary connections and internal traversal direction. The design controls segment selection and reordering while preserving a valid city permutation.                                    |
| tsp_3opt            | Modify multiple tour segments through cut selection and reconnection. The reference operator reverses two segments defined by three cuts.                                                                                                 |
| vrp_oropt           | Relocate a contiguous customer or node segment, choosing which segment to move and where to insert it. The reference operators move one to three nodes.                                                                                   |
| vrp_swap            | Exchange two customer or node positions to modify visit order while preserving node identifiers. The seed operator uses route-quality sampling for CVRP and swaps signed entries for SPDP.                                                |
| vrp_2opt            | Reverse a contiguous segment to modify route ordering and neighboring connections. The seed operator acts within one capacity-decoded route for CVRP and on the signed node permutation for SPDP.                                         |
| kp_bitflip          | Mutate binary item-selection decisions by choosing which items to include or exclude. Weights, both objective profits, and capacity information can guide the selection and extent of these changes.                                      |
| kp_crossover        | Recombine binary item-selection vectors across individuals, controlling pairing and inheritance of item choices. The reference operator uses uniform crossover.                                                                           |
| kp_repair_mutation  | Repair or locally improve an item subset through selective item removal and insertion, balancing resource consumption against objective profits. The design accounts for a single capacity in KP or multiple resource capacities in MDKP. |
| operation_crossover | Recombine operation-priority random keys across individuals to alter the decoded operation sequence, preserving $`[0,1]`$ bounds and leaving machine-option genes unchanged.                                                              |
| operation_mutation  | Perturb operation-priority random keys to alter the decoded sequence, controlling key selection and perturbation magnitude while preserving $`[0,1]`$ bounds and leaving machine-option genes unchanged.                                  |
| machine_crossover   | Recombine machine-option genes across individuals to alter operation assignments, preserving eligible integer option indices and leaving operation-priority keys unchanged.                                                               |
| machine_mutation    | Change selected machine-option genes to eligible alternatives, controlling which operations are reassigned and to which machines while preserving valid option indices and leaving operation-priority keys unchanged.                     |

TABLE XI: Operator interfaces and their intended roles. Descriptions
summarize the operation and its design scope, and task-specific
feasibility safeguards are described below.

Representation-specific constraints. For Bi-CVRP, operators receive
customer demands, vehicle capacity, and distances and modify customer
permutations without depot markers. The fixed decoder inserts depot
visits and splits the giant tour according to vehicle capacity. For
Bi-SPDP, operators modify signed node permutations: absolute node
identifiers specify the visit order, while pickup node signs encode
inclusion or omission. For Bi-KP and Bi-MDKP, the same operator names
act on binary vectors, using a single capacity or multiple resource
capacities, respectively. A separate fixed feasibility repair is applied
after the operator sequence, independently of the designed
kp_repair_mutation implementation.

For TSP and FJSP, the representations and operator role decomposition
follow E2OC \[19\]. More specifically, for TSP, the three operator
interfaces, tsp_oropt, tsp_2opt, and tsp_3opt, act sequentially on the
same offspring permutation matrix. Their seed implementations perform
segment relocation, segment reversal, and multi-segment rearrangement,
respectively. Generated operators may redesign these transformations
while preserving the matrix shape and a complete city permutation in
each row. For FJSP, the chromosome contains two blocks, namely
continuous operation-priority keys and discrete machine-option indices.
The decoder selects the operation with the lowest priority key among the
next unscheduled operations of all jobs and schedules it subject to job
precedence and machine availability. The four interfaces separate
sequencing and assignment decisions, with crossover and mutation
provided for each block.

|          |                |                |           |           |
| -------- | -------------- | -------------- | --------- | --------- |
| Problem  | Evolution pop. | Evolution gen. | Test pop. | Test gen. |
| Bi-KP    | 50             | 15             | 200       | 200       |
| Bi-MDKP  | 50             | 15             | 200       | 200       |
| Bi-CVRP  | 30             | 15             | 200       | 100       |
| Bi-SPDP  | 50             | 15             | 200       | 200       |
| Bi-TSP   | 50             | 15             | 200       | 200       |
| Tri-TSP  | 50             | 15             | 200       | 100       |
| Bi-FJSP  | 50             | 15             | 100       | 30        |
| Tri-FJSP | 50             | 15             | 100       | 30        |

TABLE XII: NSGA-II population sizes and generation budgets. “Evolution”
denotes candidate evaluation during harness self-evolution. Inference
with the selected harness doubles both evolution budgets, whereas “test”
denotes final evaluation of the selected operator combinations.

### C-C Why Two Backbones?

SEMO and NSGA-II differ in both evolutionary control and the structure
of the operator design problem exposed to HEMO. SEMO performs an
incremental Pareto archive update after every candidate evaluation,
producing a tightly coupled loop between candidate generation and
acceptance. NSGA-II instead evaluates variation through a generational
population process with non-dominated sorting and diversity
preservation, introducing delayed interactions at the population level.

The two backbones also represent different levels of algorithmic
composition. Under SEMO, the AOD process primarily evolves a single
problem-specific neighborhood operator that determines how candidate
solutions are generated from the current archive. Under NSGA-II, the
solver contains multiple evolvable operators whose effects depend on the
surrounding operator configuration. The harness must therefore
additionally decide which component to improve and reason about
interactions among operator candidates.

These differences in solver structure and design granularity also change
the information available to the AOD harness. Under SEMO, the harness
can reason over a persistent non-dominated archive and the direct
consequence of individual neighborhood moves. Under NSGA-II, it must
additionally account for interactions at the population level, multiple
variation operators, and the delayed effect of environmental selection.
Evaluating HEMO under both settings tests whether a stateful AOD harness
can adapt effectively across both single-operator and multi-operator
design, as well as across substantially different evolutionary control
structures. This reduces the risk that the learned harness behavior is
specific to the idiosyncrasies of one solver architecture.

## Appendix D Algorithmic Details of HEMO

Algorithm 1 in the main paper presents the outer harness self-evolution
procedure. This section provides the backbone-specific execution
contracts for SEMO and NSGA-II.

We distinguish bounded internal populations from external Pareto
archives. $`\operatorname{Select}_{K}`$ performs non-dominated sorting,
retains successive fronts up to capacity $`K`$, and uses descending
crowding distance to truncate the first front that does not fit. In
contrast, external Pareto archives retain all unique non-dominated
entries without capacity truncation. Internal populations may therefore
contain multiple dominance fronts.

The harness comprises four decision modules, with retrieve_memory
retrieving relevant search experience and select_target_algorithm
selecting the operator component to improve, while
select_parent_algorithm selects reference implementations and
evolve_target_algorithm controls candidate evolution within a bounded
evaluation budget. Under SEMO, the target is a complete heuristic, so
target operator selection is fixed and the remaining three modules are
evolvable. Under NSGA-II, the target is an individual operator within a
combination, and all four modules are evolvable.

1: Seed heuristic operators $`\mathcal{P}_{\mathrm{seed}}`$; memory
filesystem $`\mathcal{M}`$; candidate budget $`B_{H}`$; population
capacity $`K`$

2: Notation: $`\tau`$ stores execution records, $`v`$ indicates
candidate validity, and $`\epsilon`$ contains error information, if any.

3: $`\mathcal{P}\leftarrow\mathcal{P}_{\mathrm{seed}}`$,
$`\tau\leftarrow[\,]`$

4: Target algorithm is the core decision operator within the SEMO
backbone (e.g., select_neighbor)

5: return evolve*target_algorithm($`B*{H}`$)

6:

7: function evolve*target_algorithm($`B*{H}`$) $`\triangleright`$
evolvable control policy

8:   $`e\leftarrow 0`$

9:   while $`e<B_{H}`$ and the evolution policy continues do

10:    $`R\leftarrow\textsc{retrieve\_memory}(\mathcal{M})`$
$`\triangleright`$ evolvable

11:    $`Q\leftarrow\textsc{select\_parent\_algorithm}(\mathcal{P})`$
$`\triangleright`$ evolvable

12:    ApplyHeartbeat($`e,R,\tau,\mathcal{M}`$)

13:    Generate heuristic $`h`$ with the Executor Agent using parents
$`Q`$ and retrieved context $`R`$

14:    Evaluate $`h`$ to obtain score $`\mathbf{s}(h)`$, validity $`v`$,
and error information $`\epsilon`$

15:
   $`\mathcal{P}\leftarrow\operatorname{Select}_{K}(\mathcal{P}\cup\{h\})`$

16:    Write $`(h,Q,R,\mathbf{s}(h),v,\epsilon)`$ to $`\mathcal{M}`$ and
append the execution record to $`\tau`$

17:    $`e\leftarrow e+1`$

18:   end while

19:   $`\mathcal{V}\leftarrow\{h\in\mathcal{P}\mid h\text{ is valid}\}`$

20:   return Finalize($`\mathcal{V},\tau`$)

21: end function

Algorithm 2 SEMO Harness Execution

Algorithm 2 specifies the SEMO execution contract:
evolve_target_algorithm may adopt staged or adaptive search policies
within the candidate budget, while generation, evaluation, population
updates, and outcome recording use fixed helpers. Every attempt is
recorded, including the invalid attempts and failures. The heartbeat
supplies periodic summaries or stagnation feedback through the tools in
Section E-D. Finalization excludes invalid or unscored candidates and
uses a penalty vector when no valid candidate remains.

1: Seed combinations $`\mathcal{C}_{\mathrm{seed}}`$; memory filesystem
$`\mathcal{M}`$; per-harness candidate budget $`B_{H}`$; inner budget
$`b`$; capacities $`K_{C},K_{O}`$

2: Notation: $`\tau`$ stores execution records, $`a`$ denotes heartbeat
feedback, $`v`$ indicates candidate validity, and $`\epsilon`$ contains
error information, if any.

3: function ExecuteHarness($`B_{H}`$) $`\triangleright`$ fixed
orchestration

4:
  $`\mathcal{C}\leftarrow\operatorname{Select}_{K_{C}}(\mathcal{C}_{\mathrm{seed}})`$

5:   Select an initial current combination $`C`$ from $`\mathcal{C}`$

6:   Initialize operator populations $`\{\mathcal{O}_{j}\}`$ from
$`\mathcal{C}`$

7:   $`e\leftarrow 0`$, $`t\leftarrow 0`$, $`\tau\leftarrow[\,]`$

8:   while $`e<B_{H}`$ do

9:    $`R\leftarrow`$ retrieve_memory($`\mathcal{M},t,e`$)
$`\triangleright`$ evolvable

10:    $`j\leftarrow`$ select_target_algorithm($`R,t,e`$)
$`\triangleright`$ evolvable

11:    $`a\leftarrow`$ ApplyHeartbeat($`t,j,R,\tau,\mathcal{M}`$)

12:    $`Q\leftarrow`$ select*parent_algorithm($`j,\mathcal{O}*{j},R`$)
$`\triangleright`$ evolvable

13:    $`b_{t}\leftarrow\min(b,B_{H}-e)`$

14:    Update selection statistics for target $`j`$

15:    $`k\leftarrow`$ evolve*target_algorithm($`j,Q,R,a,b*{t},e,\tau`$)
$`\triangleright`$ evolvable

16:    Require $`1\leq k\leq b_{t}`$

17:    $`e\leftarrow e+k`$, $`t\leftarrow t+1`$

18:   end while

19:   return Finalize($`\mathcal{C},C,\tau`$)

20: end function

21:

22: procedure EvaluateCandidate($`o^{\prime},j,Q,R,a,e^{\prime}`$)
$`\triangleright`$ fixed transaction

23:   $`C^{\prime}\leftarrow C[j\leftarrow o^{\prime}]`$

24:   Evaluate combination $`C^{\prime}`$ to obtain score
$`\mathbf{s}(C^{\prime})`$, validity $`v`$, and error information
$`\epsilon`$

25:   Assign $`(\mathbf{s}(C^{\prime}),v,\epsilon)`$ to $`C^{\prime}`$
and $`o^{\prime}`$

26:   Store the accompanying operator identities with $`o^{\prime}`$

27:
  $`\mathcal{C}\leftarrow\operatorname{Select}_{K_{C}}(\mathcal{C}\cup\{C^{\prime}\})`$

28:
  $`\mathcal{O}_{j}\leftarrow\operatorname{Select}_{K_{O}}(\mathcal{O}_{j}\cup\{o^{\prime}\})`$

29:   if AcceptAsCurrent($`C^{\prime},C,\mathcal{C},e^{\prime}`$) then

30:    $`C\leftarrow C^{\prime}`$

31:   end if

32:   Write
$`(o^{\prime},C^{\prime},Q,R,a,\mathbf{s}(C^{\prime}),v,\epsilon)`$ to
$`\mathcal{M}`$ and append the execution record to $`\tau`$

33: end procedure

Algorithm 3 NSGA-II Harness Execution

Under NSGA-II, Algorithm 3 uses fixed orchestration to allocate a
bounded episode to evolve_target_algorithm, which returns the number of
attempts consumed. Each attempt uses a fixed helper to generate an
operator with the Executor Agent, evaluate it, and record the outcome,
with the latter two steps detailed in EvaluateCandidate. Only the
selected operator is replaced, and its score is measured in the
resulting complete combination, with the accompanying operator
identities retained as evaluation context.

The fixed rule for updating the current combination accepts a valid
candidate if it dominates the current combination or survives population
selection. Otherwise, acceptance depends on the mean relative score
change, with a decreasing temperature making the rule more selective as
the search progresses. Finalization returns the valid retained
combinations and their mean score, with the valid current combination as
a fallback.

## Appendix E Prompts

We present the user prompt templates for harness design, harness code
realization, inner heuristic generation, and diagnostic tool calls. We
use the prompts for SEMO to illustrate harness self-evolution and
heuristic generation. Repeated context, detailed fixed-call protocols,
API safeguards, and output boilerplate are explicitly marked where
omitted. Complete user prompts and system prompts, seed implementations
and the corresponding prompts for the NSGA-II backbone are provided in
the supplementary materials.

The prompts for generating blueprints of retrieve memory, select parent
algorithm, and evolve target algorithm module prepend the following
shared context. It is reproduced once here and explicitly omitted from
the three boxes.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-1.svg)

### E-A Evolvable Harness-Module Prompts

The module-specific prompts guide the Proposer Agent in constructing a
replacement blueprint for one decision module. The retrieve_memory
prompt specifies how to select compact empirical evidence, including
complementary trade-offs and failure patterns, while
select_target_algorithm selects which operator to evolve next in
multi-operator MOEAs. The select_parent_algorithm prompt specifies how
to choose diverse reference implementations, and evolve_target_algorithm
defines how to organize candidate search within its budget. Each
blueprint states the module’s goal, signature, decision logic, and local
hyperparameters. SEMO exposes a single heuristic target, making target
selection trivial, so the three remaining module prompts are shown
below.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-2.svg)

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-3.svg)

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-4.svg)

### E-B Harness Initialization and Code-Realization Prompts

The initialization prompt requests a complete harness blueprint that
coordinates the retrieve memory, select parent algorithm, and evolve
target algorithm modules. It encourages alternatives to the seed
strategy while requiring concrete local hyperparameters and
compatibility with the fixed runtime interfaces. The placeholders
\_\_PROMPT_FOR_MODULE_1\_\_, \_\_PROMPT_FOR_MODULE_2\_\_, and
\_\_PROMPT_FOR_MODULE_3\_\_ are replaced at runtime by the complete
module prompts, whose abridged versions appear above.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-5.svg)

The Realizer Agent converts blueprints into executable Python methods.
The complete harness prompt implements all evolvable modules during
initialization, whereas the single module prompt implements a proposed
replacement using the current code and harness blueprint as context.
Both constrain edits to the designated modules, preserve compatible
interfaces, and require explicit local parameter values, leaving the
fixed infrastructure unchanged.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-6.svg)

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-7.svg)

### E-C Inner Heuristic Generation Prompt

The inner generation prompt produces one candidate heuristic from the
task description and function template, selected parent implementations,
retrieved empirical records, and any diagnostic feedback. The harness
supplies generation guidance, while the Executor Agent chooses a
concrete design using this evidence. The prompt preserves the required
interface and feasibility constraints, discourages excessive runtime
overhead, and requests executable code alongside a short
natural-language description for memory recording.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-8.svg)

### E-D Memory Summary and Stagnation Report Prompts

The heartbeat invokes two diagnostic tools to turn retrieved experience
into feedback for candidate generation. Each call writes the raw memory
records to a temporary file, whose path replaces {context_path}. Then
the Executor Agent reads or searches that file using local tools and
returns a structured JSON report. The summary prompt consolidates useful
and weak patterns, unresolved questions, and recommendations. The
stagnation prompt identifies overused mechanisms and proposes a
structural change, with a concrete instruction for the next generation
step. Reports are stored in memory, with each newly generated report
replacing the previous active version of its type.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-9.svg)

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-10.svg)

## Appendix F Seed and Evolved Harness Modules

This section presents the seed harnesses and representative
LLM-generated harnesses for SEMO and NSGA-II. These examples illustrate
how HEMO evolves adaptive search procedures that coordinate memory
retrieval, parent selection, and candidate generation using the search
feedback. The three modules of SEMO harness 141 and the four modules of
NSGA-II harness 98 originally span 416 and 1,241 source lines,
respectively. For readability, we present their core mechanisms with
concise module descriptions and summarize omitted implementation details
in comments. Captions report validation HV and runtime in seconds.

\# seed retrieve_memory

"""Retrieve valid records matching the task, family, representation and
objective dimensions, prioritizing Pareto candidates. The template also
allows quality or runtime preferences and recent summary or stagnation
reports when useful; the seed uses a fixed Pareto query."""

def retrieve_memory(self, \*\*kwargs):

memory_top_k = 5

query = {’family’: self.task_descriptor.get(’family’,
self.task_descriptor.get(’problem_family’)),

’representation’: self.task_descriptor.get(’representation’), ’tasks’:
\[self.task_id\],

’objective_dims’: \[self.task_descriptor.get(’objective_dim’)\],
’valid’: True, ’on_pareto_pf’: True}

records = self.memory_fs.query(task_id=self.task_id, query=query,
top_k=memory_top_k); return records

\# seed select_parent_algorithm

"""Rank valid scored heuristics by nondomination and crowding, then
sample one or two leading parents. Parent count sets the generation
context without prescribing mutation or crossover."""

def select_parent_algorithm(self, max_returned_parents=5, \*\*kwargs):

crossover_prob = 0.6; parent_top_pool_min_size = 4

valid = \[h for h in self.population if h.valid and h.score is not
None\]

if not valid: return \[\]

ordered = update_archive_by_crowding_distance(population=valid,
max_size=len(valid), score_key=’score’)

top_pool = ordered\[:min(len(ordered), max(parent_top_pool_min_size,
max_returned_parents))\]

if len(top_pool) \>= 2 and random.random() \< crossover_prob:
num_parents = 2

else: num_parents = 1

num_parents = min(num_parents, max_returned_parents, len(top_pool));
return random.sample(top_pool, k=num_parents)

\# seed evolve_target_algorithm

"""For each candidate, retrieve memory, select parents, apply heartbeat
once, then generate, evaluate and record through fixed helpers. Finalize
after the loop."""

def evolve_target_algorithm(self, budget):

trace = \[\]

for step in range(int(budget)):

memory_records = self.retrieve_memory(); parents =
self.select_parent_algorithm()

operator_decision = self.\_apply_heartbeat(step=step,
memory_records=memory_records)

candidate = self.\_generate_evaluate_record_candidate(...)

return self.\_finalize_harness_output(trace)

Harness 1: Seed SEMO harness (ID 0). Harness score vector on Bi-CVRP
$`(\mathrm{HV},\mathrm{runtime})=(0.316323,1.553284\,\mathrm{s})`$.
retrieve_memory retrieves valid Pareto records for the current task.
select_parent_algorithm samples one or two parents from candidates
ranked by nondominated sorting and crowding distance.
evolve_target_algorithm repeats retrieval, parent selection, generation,
evaluation, and recording under a simple fixed loop.

\# seed retrieve_memory

"""Query up to ten valid records matching task, family and
representation, covering operators, combinations and interactions;
return a list."""

def retrieve_memory(self, \*\*kwargs):

memory_top_k = 10

query = {’family’: self.task_descriptor.get(’family’,
self.task_descriptor.get(’problem_family’)),

’representation’: self.task_descriptor.get(’representation’), ’tasks’:
\[self.task_id\], ’valid’: True,

’text’: \[’operator’, ’combination’, ’interaction’\]}

records = self.memory_fs.query(task_id=self.task_id, query=query,
top_k=memory_top_k); return list(records or \[\])

\# seed select_target_algorithm

"""Rotate deterministically through operator slots in their declared
order, starting at the first slot. Return the chosen target with a
reason."""

def select_target_algorithm(self, memory_records, \*\*kwargs):

if self.last_selected_operator not in self.operator_names: selected_idx
= 0

else:

previous_idx = self.operator_names.index(self.last_selected_operator)

selected_idx = (previous_idx + 1) % len(self.operator_names)

target_operator = self.operator_names\[selected_idx\]

return TargetOperatorDecision(target_operator=target_operator,

reason=’Deterministic coordinate rotation over all executable
solver-operator slots.’)

\# seed select_parent_algorithm

"""Keep valid candidates for the target slot, favoring archive
improvements. Include the current implementation as fallback and return
at most six."""

def select_parent_algorithm(self, target_operator, memory_records,
\*\*kwargs):

max_returned_parents = 6

population = \[candidate for candidate in
self.operator_populations.get(target_operator,

\[\]) if candidate.valid and candidate.code and (candidate.operator_name
== target_operator)\]

current_operator =
self.current_combination.operators.get(target_operator)

if current_operator is not None and all((candidate.id !=
current_operator.id for candidate in population)):

population.append(current_operator)

if not population: return \[\]

population.sort(key=lambda candidate: (not
bool(candidate.meta.get(’improved_combination_archive’, False)),

candidate.id))

return population\[:max_returned_parents\]

\# seed evolve_target_algorithm

"""Deduplicate valid nondominated parents by code and generate from each
unique unordered pair. Then sample nondominated parents for individual
offspring, using mutation_rate and remaining budget to limit their
number. Refresh the parent pool and repeat within the inner budget."""

def evolve_target_algorithm(self, target_operator, operator_parents,
memory_records, episode_context, inner_budget,

start_eval_step, trace, \*\*kwargs):

mutation_rate = 0.2; outer_step = int(kwargs.get(’outer_step’, 0));
inner_budget = max(0, int(inner_budget))

num_evaluated = 0; candidate_ids = \[\]

while num_evaluated \< inner_budget:

parents =
self.\_get_nondominated_operator_parents(target_operator=target_operator,

candidates=operator_parents)

if not parents: parents =
list(self.operator_populations.get(target_operator, \[\]))

unique_parents = \[\]; seen_codes = set()

for parent in parents:

normalized_code = parent.code.strip()

if not parent.valid or not normalized_code or normalized_code in
seen_codes: continue

seen_codes.add(normalized_code); unique_parents.append(parent)

parent_pairs = list(itertools.combinations(unique_parents, 2));
random.shuffle(parent_pairs)

for parent_a, parent_b in parent_pairs:

if num_evaluated \>= inner_budget: break

pair = \[parent_a, parent_b\]

candidate, \_ = self.\_generate_evaluate_record_operator_candidate(...);
candidate_ids.append(candidate.id)

num_evaluated += 1

if num_evaluated \>= inner_budget: break

mutation_pool =
self.\_get_nondominated_operator_parents(target_operator=target_operator,

candidates=self.operator_populations.get(target_operator, \[\]))

if not mutation_pool: mutation_pool = unique_parents

if not mutation_pool: break

num_mutations = max(1, int(math.ceil(mutation_rate \*
len(mutation_pool))))

num_mutations = min(num_mutations, inner_budget - num_evaluated)

selected_mutation_parents = random.sample(mutation_pool,
k=min(num_mutations, len(mutation_pool)))

for mutation_parent in selected_mutation_parents:

if num_evaluated \>= inner_budget: break

candidate, \_ = self.\_generate_evaluate_record_operator_candidate(...);
candidate_ids.append(candidate.id)

num_evaluated += 1

operator_parents = list(self.operator_populations.get(target_operator,
\[\]))

return {’target_operator’: target_operator, ’num_evaluated’:
num_evaluated, ’candidate_ids’: candidate_ids}

Harness 2: Seed NSGA-II harness (ID 0). Harness score vector on Bi-TSP
$`(\mathrm{HV},\mathrm{runtime})=(0.458934,1.633936\,\mathrm{s})`$.
retrieve_memory queries valid records about operators, combinations, and
interactions. select_target_algorithm rotates deterministically through
operator slots. select_parent_algorithm prioritizes implementations
associated with combination archive improvements.
evolve_target_algorithm iterates over pairs of distinct nondominated
parents, followed by generation from individual parents, and refreshes
the parent pool within the inner budget.

\# retrieve_memory

"""Match records by family, representation and objective dimensions. Set
a small retrieval cap for exploration, refinement or exploitation,
allowing one extra record under deep stagnation. Query the current task
for high-HV Pareto records, then fast ones, followed by archive
improvements from related tasks. Outside exploitation, consult sibling
tasks while stagnation is moderate. If stalled and capacity remains,
request pivot reports and error records, then summaries under deeper
stagnation. Deduplicate IDs and stop as soon as the cap is filled, so
later queries are conditional on remaining space."""

def retrieve_memory(self, stage=’explore’, stagnation=0, \*\*kwargs):

pf_explore = 2; pf_exploit = 1; impr_k = 2; sibling_k = 1; report_k = 1;
fuzzy_k = 1; max_explore = 4

max_refine = 3; max_exploit = 2; stag_threshold = 6; deep_stag = 10

... \# OMITTED: Read task descriptors; normalize task names; build valid
base_filter and siblings.

stage_l = str(stage).lower().strip(); is_exploit =
stage_l.startswith(’exploit’)

is_refine = stage_l.startswith(’refine’)

if is_exploit: cap = max_exploit

elif is_refine: cap = max_refine

else: cap = max_explore

if stagnation \>= deep_stag: cap = min(cap + 1, 5)

pf_k = pf_exploit if is_exploit else pf_explore

if stagnation \>= deep_stag: pf_k = 1

records = \[\]; seen_keys = set()

... \# OMITTED: Define \_append: query safely, deduplicate IDs, stop at
cap; return whether cap is full.

if len(records) \< cap:

q1 = dict(base_filter); q1.update({’on_pareto_pf’: True, ’high_hv’:
True, ’tasks’: \[self.task_id\]})

if \_append(q1, pf_k): return records\[:cap\]

if len(records) \< cap:

q2 = dict(base_filter); q2.update({’on_pareto_pf’: True, ’low_runtime’:
True, ’tasks’: \[self.task_id\]})

if \_append(q2, max(1, pf_k)): return records\[:cap\]

if len(records) \< cap:

q3 = dict(base_filter); q3.update({’improved_archive’: True, ’tasks’:
all_related_tasks})

if \_append(q3, impr_k): return records\[:cap\]

if not is_exploit and siblings and (stagnation \< deep_stag) and
(len(records) \< cap):

q4 = {’family’: family, ’valid’: True, ’on_pareto_pf’: True, ’tasks’:
siblings}

if \_append(q4, sibling_k): return records\[:cap\]

... \# OMITTED: If stalled outside exploitation and space remains, query
pivot/error records, then summaries.

return records\[:cap\]

\# select_parent_algorithm

"""Filter valid finite scores, obtain the Pareto front and normalize
each objective. Build a diverse pool using crowding and points from the
middle of the front. As stagnation grows, raise the chance of multiple
parents: choose the first by a crowding tournament and the second by
maximum distance in normalized score space. Under deeper stagnation, add
a third farthest from their centroid. Otherwise, sample a random valid
heuristic or use a tournament among leading front members. Deduplicate
and cap the returned parents."""

def select_parent_algorithm(self, max_returned_parents=5,
crossover_prob=0.6, stagnation=0, diversity_boost=0.3,

\*\*kwargs):

elite_pool = 6; restart_stag = 7; min_pool = 3; top_k = 3;
third_parent_stag = 10; tournament_size = 2

random_explore = 0.12; default_diversity_boost = 0.3;
default_crossover_prob = 0.6

... \# OMITTED: Validate finite scores; obtain PF and crowding
distances; build a diverse candidate_pool.

... \# OMITTED: Min-max normalize PF vectors into pf_norm; build
pf_id_to_idx; define crowding tournament.

try:

scale = min(1.0, max(0.0, float(stagnation) / float(restart_stag))) if
restart_stag \> 0 else 0.0

except Exception:

scale = 0.0

eff_cross = min(1.0, float(crossover_prob) + float(diversity_boost) \*
scale)

limit = max(1, min(int(max_returned_parents), 5))

choose_multi = random.random() \< eff_cross and len(candidate_pool) \>=
2

if choose_multi:

half = max(1, len(pf_sorted_by_cd) // 2); pool_set = {h.id for h in
candidate_pool}

high_half_pf = pf_sorted_by_cd\[:half\] if pf_sorted_by_cd else \[\]

high_half = \[h for h in high_half_pf if h.id in pool_set\] or
list(candidate_pool)

p1 = \_crowding_weighted_tournament(high_half, pf_cd, tournament_size)
or high_half\[0\]

p1_idx_pf = pf_id_to_idx.get(p1.id, None); p1_vec = pf_norm\[p1_idx_pf\]
if p1_idx_pf is not None else None

best_idx = None; best_dist = -1.0

if p1_vec is not None:

for h in candidate_pool:

if h.id == p1.id: continue

idx_pf = pf_id_to_idx.get(h.id, None)

if idx_pf is None: continue

d = float(np.linalg.norm(pf_norm\[idx_pf\] - p1_vec))

if d \> best_dist: best_dist = d; best_idx = idx_pf

parents = \[p1\]

if best_idx is not None:

p2 = pf\[best_idx\]

if p2.id != p1.id: parents.append(p2)

else:

alt = next((h for h in candidate_pool if h.id != p1.id), None)

if alt is not None: parents.append(alt)

... \# OMITTED: At stagnation \>= third_parent_stag, add a third parent
farthest from the first two’s centroid.

... \# OMITTED: Deduplicate selected parent IDs into out and truncate to
limit.

return out

if random.random() \< float(random_explore) and valid_pop:

parent = random.choice(valid_pop); return \[parent\]\[:limit\]

top_k_eff = max(1, min(int(top_k), len(pf_sorted_by_cd)))

single_pool = pf_sorted_by_cd\[:top_k_eff\] if pf_sorted_by_cd else
list(candidate_pool)

if single_pool: parent = \_crowding_weighted_tournament(single_pool,
pf_cd, tournament_size) or single_pool\[0\]

else: parent = random.choice(candidate_pool)

return \[parent\]\[:limit\]

\# evolve_target_algorithm

"""Run the full candidate budget, using a cosine progress schedule
moderated by stagnation to choose exploration, refinement or
exploitation. Warmup, periodic injections and extended stagnation favor
exploration. Sustained improvement promotes refinement; stalled archive
updates move exploitation back to refinement, and a longer Pareto stall
restores exploration. Favor exploitation near the end if progress is not
stalled. Condition retrieval on stage and stagnation, and parent
selection on stagnation. Apply heartbeat on periodic or stall triggers,
subject to a minimum gap and a late cutoff. After each fixed
generation/evaluation call, update improvement streaks and stall
counters from archive membership, archive improvement and population
growth; finalize the trace."""

def evolve_target_algorithm(self, budget):

trace = \[\]; B = int(budget) if budget is not None else 0; explore_frac
= 0.22; exploit_frac = 0.56

heartbeat_period = 8; min_hb_gap = 4; stag_threshold = 6; restart_stag =
8; stag_ref = 8; stag_boost = 0.5

warmup = 3; cycle_len = 10; inject_frac = 0.1; hv_stall_thr = 5;
pf_stall_thr = 6; lock_streak = 3

late_hb_cutoff = 0.85; late_exploit_cut = 0.9; stagnation = 0; best_pf =
len(self.population or \[\]); last_hb = -99

hv_stall = 0; pf_stall = 0; improve_streak = 0

for step in range(B):

prog = step / max(1, B)

eff = 0.5 \* (1.0 - math.cos(math.pi \* prog)) \* (1.0 -
float(stag_boost) \* min(1.0,

float(stagnation) / float(stag_ref)))

cyc = step % int(max(1, cycle_len)) / float(max(1, cycle_len))

if stagnation \>= int(restart_stag) or step \< int(warmup) or cyc \<
float(inject_frac) or (eff \< float(explore_frac)):

stage = ’explore’

elif eff \< float(exploit_frac): stage = ’refine’

else: stage = ’exploit’

if improve_streak \>= int(lock_streak) and stage == ’explore’: stage =
’refine’

if (hv_stall \>= int(hv_stall_thr) or pf_stall \>= int(pf_stall_thr))
and stage == ’exploit’: stage = ’refine’

if pf_stall \>= int(pf_stall_thr) + 2 and stage == ’refine’: stage =
’explore’

if prog \>= float(late_exploit_cut) and pf_stall \< int(pf_stall_thr):
stage = ’exploit’

memory_records = self.retrieve_memory(stage=stage,
stagnation=stagnation)

parents = self.select_parent_algorithm(stagnation=stagnation)

... \# OMITTED: Apply heartbeat with periodic/stall triggers, minimum
gap, and late-budget cutoff.

self.\_generate_evaluate_record_candidate(...); last = trace\[-1\] if
trace else {}

hv = bool(last.get(’improved_archive’)); pf =
bool(last.get(’on_pareto_pf’)); cur = len(self.population or \[\])

grew = cur \> best_pf; best_pf = max(best_pf, cur); improved = hv or pf
or grew

stagnation = 0 if improved else stagnation + 1; improve_streak =
improve_streak + 1 if improved else 0

hv_stall = 0 if hv else hv_stall + 1; pf_stall = 0 if pf or grew else
pf_stall + 1

return self.\_finalize_harness_output(trace)

Harness 3: The LLM-generated SEMO harness with the best validation HV
during self-evolution (ID 141). Bi-CVRP validation
$`(\mathrm{HV},\mathrm{runtime})=(0.429794,3.147883\,\mathrm{s})`$.
retrieve_memory varies the context budget with search stage and
stagnation, prioritizing records with high HV or low runtime and
consulting additional evidence when space remains.
select_parent_algorithm combines crowding tournaments with distance in
normalized score space to choose complementary parents, increasing the
probability of multiple parents during stagnation.
evolve_target_algorithm switches among exploration, refinement, and
exploitation using progress and recent outcomes, and adjusts heartbeat
timing. Compared with the seed’s fixed retrieval limit, parent sampling,
and loop, these modules couple context selection and parent diversity to
search feedback, providing explicit mechanisms to redirect stalled
search.

\# retrieve_memory

"""Read search progress, recent archive stagnation and failures.
Retrieve TSP permutation records covering high HV, low runtime, archive
improvements and general Pareto membership, plus relevant records from
related tasks. Gather interaction evidence for recently selected
operators, filling gaps with underused ones. Add failed candidates after
failures or stagnation, and request pivot and summary reports when
stalled or late in the search. Use a smaller total cap during stable
progress. Interleave source groups and their records in turn,
deduplicate IDs and stop at the cap; safely ignore unusable query
results."""

def retrieve_memory(self, stagnation_window=3, \*\*kwargs):

pole_top_k = 4; interaction_top_k = 3; cross_task_top_k = 2;
failure_top_k = 2; max_total = 10; compact_total = 7

interaction_ops = 2; failure_lookback = 2; late_stage_fraction = 0.7

... \# OMITTED: Read recent history; compute stage, stagnant and
recent_failure; define safe capped query.

base = {’family’: ’tsp’, ’representation’: ’permutation’}; pole_sources
= \[\]

pole_sources.append(\_safe_query({\*\*base, ’valid’: True,
’on_pareto_pf’: True, ’high_hv’: True}, pole_top_k))

pole_sources.append(\_safe_query({\*\*base, ’valid’: True,
’on_pareto_pf’: True, ’low_runtime’: True}, pole_top_k))

pole_sources.append(\_safe_query({\*\*base, ’improved_archive’: True},
pole_top_k))

pole_sources.append(\_safe_query({\*\*base, ’valid’: True,
’on_pareto_pf’: True}, pole_top_k))

... \# OMITTED: Query related tasks; select recent or underused
operators and query interaction evidence.

failure_sources = \[\]

if recent_failure or stagnant:
failure_sources.append(\_safe_query({\*\*base, ’valid’: False},
failure_top_k))

report_sources = \[\]

if stagnant or stage \>= late_stage_fraction:

report_sources.append(\_safe_query({\*\*base, ’include_reports’:
\[’stagnation_pivot’, ’memory_summary’\]}, 1))

groups = \[pole_sources, interaction_sources, cross_task_sources,
failure_sources, report_sources\]

cap_total = compact_total if not stagnant and (not recent_failure) else
max_total

... \# OMITTED: Interleave source groups round-robin, then records
round-robin; deduplicate IDs up to cap_total.

return deduped

\# select_target_algorithm

"""Visit unseen operator slots first. For each target, compare the other
operators in the current combination with contexts recorded in recent
history and memory; retain sufficiently similar evidence and weight it
by overlap. Estimate improvement and failure rates, expected gain,
interaction strength, starvation, headroom and exploration bonuses.
Combine these signals while penalizing plateaus and conflicts. Shift
emphasis toward observed gains as the budget is consumed. During
stagnation, favor improving targets without plateaus and strong
interactions; also reward momentum from the latest episode. Penalize
immediate repetition unless that target is strictly best. Return the
highest score, breaking ties by fewer selections and then slot order,
with an explanatory reason."""

def select_target_algorithm(self, memory_records, \*\*kwargs):

w_starv = 1.0; w_gain = 1.2; w_fail = 0.6; w_impr = 0.9; w_inter = 0.6;
w_plateau = 0.85; w_ucb = 0.3

w_head = 0.4; w_conflict = 0.65; repeat_penalty = 0.3; starv_boost =
1.35; stag_pivot_bonus = 0.5

pivot_inter_bonus = 0.3; recent_gain_bonus = 0.45; exploit_bonus = 0.55;
exploit_stage = 0.7; recent_window = 20

plateau_window = 3; stagnation_window = 3; ctx_match_thresh = 0.66;
conflict_thresh = 0.75; min_ctx_attempts = 3

late_amplify = 0.6; shrink_prior = 2.0; remaining_budget =
int(kwargs.get(’remaining_budget’, 0))

total_budget = max(1, int(getattr(self, ’\_total_budget’, 1)))

progress = 1.0 - min(1.0, float(remaining_budget) / float(total_budget))

amp_impr = 1.0 + late_amplify \* max(0.0, min(1.0, progress))

counts = {name: int(self.operator_selection_counts.get(name, 0)) for
name in self.operator_names}

if any((counts.get(n, 0) == 0 for n in self.operator_names)):

best_unseen = min(self.operator_names, key=lambda n: (counts.get(n, 0),
self.operator_names.index(n)))

reason = f’Cold-start: {best_unseen}’

return TargetOperatorDecision(target_operator=best_unseen,
reason=reason)

... \# OMITTED: Detect stagnation from recent archive updates; extract
context IDs and outcomes.

... \# OMITTED: For each target, retain evidence with non-target context
overlap \>= ctx_match_thresh; weight by

\# overlap.

... \# OMITTED: Compute shrink-corrected improvement/failure rates,
positive gains, interaction scores, plateaus

\# and conflicts.

... \# OMITTED: Normalize gains; compute starvation/UCB terms and
momentum from the last episode.

scores = {}; headrooms = {}

for name in self.operator_names:

... \# OMITTED: Read this target’s rates, gain, starvation, UCB,
plateau/conflict flags and headroom.

score = 0.0; score += w_starv \* (starv_boost if stagnant else 1.0) \*
starvation; score += w_gain \* exp_gain

score += w_impr \* amp_impr \* improvement_rate; score += w_inter \*
interaction_rate

score += w_head \* (1.0 - progress) \* headroom; score += w_ucb \*
(1.0 - progress) \* ucb_bonus

score -= w_fail \* failure_rate; score -= w_plateau \* plateau; score -=
w_conflict \* conflict_flag

if progress \>= exploit_stage: score += exploit_bonus \* exp_gain

mom = last_momentum.get(name, 0.0)

if mom \> 0.0: score += recent_gain_bonus \* mom

scores\[name\] = score

if stagnant:

pivot_names = \[n for n in self.operator_names if plateaus.get(n, 0.0)
== 0.0 and per_op_hist_improve.get(n,

0.0) + per_op_mem_improve.get(n, 0.0) \> 0.0\]

for n in pivot_names: scores\[n\] = scores.get(n, 0.0) +
float(stag_pivot_bonus)

if interaction_rates:

best_inter_op = max(self.operator_names, key=lambda n:
interaction_rates.get(n, 0.0))

scores\[best_inter_op\] = scores.get(best_inter_op, 0.0) +
float(pivot_inter_bonus)

last = self.last_selected_operator

if isinstance(last, str) and last in scores:

last_score = scores\[last\]

strictly_best = all((other == last or last_score \> scores\[other\] for
other in scores))

if not strictly_best: scores\[last\] = scores\[last\] - repeat_penalty

def sort_key(n): return (scores.get(n, float(’-inf’)), -counts.get(n,
0), -self.operator_names.index(n))

best_name = max(self.operator_names, key=sort_key)

... \# OMITTED: Build reason from the selected target’s score
components.

return TargetOperatorDecision(target_operator=best_name, reason=reason)

\# select_parent_algorithm

"""Filter valid operators for the target slot, retaining the current
implementation as fallback. Score survivors using nondomination, archive
improvements, compatibility with the current combination, code and
context novelty, recency, crowding and objective extremes; penalize
duplicate code. Under stagnation, reduce the elite fraction and
strengthen novelty and diversity. Keep the current operator, leading
candidates and available crowding/objective extremes. Fill remaining
slots by alternating quality order with compatible candidates whose code
and context are not already selected. Deduplicate IDs, enforce the
target slot and cap the result."""

def select_parent_algorithm(self, target_operator, memory_records,
\*\*kwargs):

max_returned_parents = 6; elite_fraction = 0.5; explore_min_fraction =
0.34; nd_bonus = 1.0

context_match_bonus = 0.7; archive_improve_bonus = 0.5; dup_penalty =
0.15; novelty_weight = 0.3

recency_bonus = 0.2; crowd_bonus = 0.4; pole_bonus = 0.45;
stagnation_window = 3; explore_boost = 1.4

force_current_slot = True

... \# OMITTED: Filter valid target operators; retain current
implementation as fallback.

... \# OMITTED: Compute normalized scores, nondominated IDs, crowding,
objective poles, code frequencies and

\# recency.

... \# OMITTED: Count code/context occurrences in memory; define
context_match_ratio and candidate_ctx_sig.

... \# OMITTED: Compute stagnant from recent archive updates.

eff_elite_fraction = explore_min_fraction if stagnant else
elite_fraction

if stagnant:

novelty_weight = float(novelty_weight) \* float(explore_boost)

crowd_bonus = float(crowd_bonus) \* float(explore_boost)

def quality(cand):

q = 0.0; cid = getattr(cand, ’id’, None)

if cid in nd_set: q += nd_bonus

meta = getattr(cand, ’meta’, {}) or {}

if isinstance(meta, dict) and meta.get(’improved_combination_archive’):
q += archive_improve_bonus

q += context_match_bonus \* context_match_ratio(cand)

dup = max(0, code_freq.get(getattr(cand, ’code’, ’’) or ’’, 1) - 1); q
-= dup_penalty \* dup

code = getattr(cand, ’code’, ’’) or ’’; sig = candidate_ctx_sig(cand);
mem_c = mem_code_counts.get(code, 0)

mem_s = mem_ctx_counts.get(sig, 0); novelty = 1.0 / (1.0 + float(mem_c +
mem_s))

q += novelty_weight \* novelty; q += recency_bonus \*
recency_fresh(cand)

q += crowd_bonus \* float(dist_norm.get(getattr(cand, ’id’, ’’), 0.0))

if cid in pole_ids: q += pole_bonus

return q

ranked = sorted(survivors, key=lambda c: (quality(c),
-float(score_sum(c))), reverse=True)

... \# OMITTED: Keep current operator, top quality fraction, and
crowding/objective poles while capacity remains.

remaining = \[c for c in ranked if getattr(c, ’id’, None) not in
selected_ids\]

explore_sorted = sorted(remaining, key=lambda c:
(context_match_ratio(c), quality(c)), reverse=True)

exploit_idx = 0; explore_idx = 0; take_explore = True

while len(selected) \< max_returned_parents and (exploit_idx \<
len(remaining) or explore_idx \< len(explore_sorted)):

picked = None

if take_explore:

... \# OMITTED: Advance explore_sorted; skip selected IDs and already
used code/context signatures; set

\# picked.

else:

... \# OMITTED: Advance remaining by quality; skip selected IDs; set
picked.

if picked is None: take_explore = not take_explore; continue

pid = getattr(picked, ’id’, None); selected.append(picked)

... \# OMITTED: Record the selected ID, code and context signature.

take_explore = not take_explore

... \# OMITTED: Fill unused slots by quality; filter target IDs,
deduplicate and cap final_list.

return final_list

\# evolve_target_algorithm

"""Track Beta success estimates, observed rewards and counts for
exploration, exploitation, recombination, repair, annealing,
simplification and rebalancing guidance. Force repair after repeated
non-improvement and exploration early in the budget; otherwise combine a
Beta sample, mean reward and UCB bonus, with a late bias toward
exploitation. Require multiple parents for recombination, simplification
and rebalancing. Add the chosen instruction, best-score hint and any
weakest-objective focus to the LLM prompt, then generate and evaluate.
Update mode statistics, decay parent credits and credit parents of
improving offspring. Refresh a diverse pool ranked by validity,
improvement, contribution and score; update the best candidate and
failure streak."""

def evolve_target_algorithm(self, target_operator, operator_parents,
memory_records, episode_context, inner_budget,

start_eval_step, trace, \*\*kwargs):

max_parent_pool = 6; elite_keep = 2; explore_frac = 0.3; repair_after =
2; c_ucb = 1.2; ts_weight = 0.6

exploit_bias_late = 0.5; contribution_decay = 0.8; credit_gain = 0.5;
improved_base = 1.0; small_valid_bonus = 0.1

rebalance_worst_obj = True

... \# OMITTED: Read outer_step; define score/validity/context helpers
and initialize parent credits.

current_parents = list(operator_parents or \[\]); candidate_ids = \[\];
best_sum = float(’inf’); best_cand = None

best_vec = None; fail_streak = 0

modes = \[’explore’, ’exploit’, ’recombine’, ’repair’, ’anneal’,
’simplify’, ’rebalance’\]

mode_beta = {m: {’alpha’: 1.0, ’beta’: 1.0} for m in modes}

mode_stats = {m: {’reward_sum’: 0.0, ’count’: 0.0} for m in modes};
parent_credits = {}

... \# OMITTED: maintain_pool ranks by validity, improvement, credit,
then score; retains elites and diverse

\# parents.

total_iters = int(inner_budget)

for inner_step in range(total_iters):

... \# OMITTED: Ensure every current parent has a credit entry.

progress = (inner_step + 1) / float(max(1, total_iters))

if fail_streak \>= int(repair_after): mode = ’repair’

elif progress \<= float(explore_frac): mode = ’explore’

else:

eligible_modes = \[’explore’, ’exploit’, ’anneal’\]

if len(current_parents) \>= 2: eligible_modes.extend(\[’recombine’,
’simplify’, ’rebalance’\])

total_plays = sum((int(v.get(’count’, 0.0)) for v in
mode_stats.values())); best_val = float(’-inf’)

mode = ’explore’

for m in eligible_modes:

b = mode_beta.get(m, {’alpha’: 1.0, ’beta’: 1.0}); a =
float(b.get(’alpha’, 1.0))

bb = float(b.get(’beta’, 1.0))

try:

ts_sample = random.betavariate(max(1e-06, a), max(1e-06, bb))

except Exception:

ts_sample = a / (a + bb) if a + bb \> 0 else 0.5

stats = mode_stats.get(m, {’reward_sum’: 0.0, ’count’: 0.0}); count =
float(stats.get(’count’, 0.0))

reward_sum = float(stats.get(’reward_sum’, 0.0)); mean_r = reward_sum /
count if count \> 0 else 0.0

bonus = c_ucb \* math.sqrt(max(0.0, math.log(float(total_plays) + 1.0))
/ (count + 1.0))

bias = exploit_bias_late \* max(0.0, min(1.0, progress)) if m ==
’exploit’ else 0.0

val = float(ts_weight) \* float(ts_sample) + float(mean_r) +
float(bonus) + float(bias)

if val \> best_val: best_val = val; mode = m

... \# OMITTED: Build LLM guidance: mode instruction, best-score hint,
and weakest-objective focus for

\# rebalance.

candidate, update_out =
self.\_generate_evaluate_record_operator_candidate(...)

candidate_ids.append(getattr(candidate, ’id’, None))

... \# OMITTED: Compute score sum, improvement flag, and nonnegative
gain delta against best_sum.

if is_improved: reward = float(improved_base) + float(credit_gain) \*
float(delta)

elif bool(getattr(candidate, ’valid’, False)) and math.isfinite(ssum):
reward = float(small_valid_bonus)

else: reward = 0.0

mb = mode_beta.get(mode, {’alpha’: 1.0, ’beta’: 1.0})

if is_improved: mb\[’alpha’\] = float(mb.get(’alpha’, 1.0)) + 1.0

else: mb\[’beta’\] = float(mb.get(’beta’, 1.0)) + 1.0

mode_beta\[mode\] = mb

mode_stats\[mode\]\[’reward_sum’\] =
float(mode_stats\[mode\].get(’reward_sum’, 0.0)) + float(reward)

mode_stats\[mode\]\[’count’\] = float(mode_stats\[mode\].get(’count’,
0.0)) + 1.0

if bool(getattr(candidate, ’valid’, False)) and math.isfinite(ssum):

if ssum \< best_sum: best_sum = ssum; best_cand = candidate; best_vec =
score_vector(candidate)

for k in list(parent_credits.keys()): parent_credits\[k\] =
float(parent_credits\[k\]) \* float(contribution_decay)

if is_improved and current_parents:

inc = float(reward) / float(max(1, len(current_parents)))

for p in current_parents:

pid = getattr(p, ’id’, None)

if isinstance(pid, str): parent_credits\[pid\] = parent_credits.get(pid,
0.0) + float(inc)

updated_pool = list(current_parents) + \[candidate\]; current_parents =
maintain_pool(updated_pool)

... \# OMITTED: Initialize credit entries for newly retained parents.

fail_streak = 0 if is_improved else fail_streak + 1

return {’target_operator’: target_operator, ’num_evaluated’:
int(inner_budget), ’candidate_ids’: candidate_ids}

Harness 4: The LLM-generated NSGA-II harness with the best validation HV
during self-evolution (ID 98). Bi-TSP validation
$`(\mathrm{HV},\mathrm{runtime})=(0.468633,1.656327\,\mathrm{s})`$.
retrieve_memory interleaves evidence about quality, runtime, operator
interactions, and related tasks, adding failures and reports when
indicated by search history. select_target_algorithm ranks operator
slots using gains, failures, and exploration signals, matching past
evidence to the other operators in the current combination.
select_parent_algorithm balances quality, diversity, novelty, and
compatibility with that combination. evolve_target_algorithm combines
Beta sampling, observed rewards, and a UCB bonus to select generation
modes, and updates parent credit from offspring outcomes. Compared with
the seed’s fixed rotation and pairing schedule, this design makes target
and parent choices sensitive to operator interactions and adapts
generation guidance to the observed outcomes.

## Appendix G Why Discounted Credit is Suitable for Stateful Harness Self-Evolution

HEMO assigns credit to the decision module updated at each outer step
according to the downstream multi-objective performance of the resulting
harness state. The improvement from parent to child is normalized and
clipped to $`[-1,1]`$ for each score dimension, and the module reward is
their average. Hence, $`r_{t}\in[-1,1]`$. The expected utility of a
module depends on the current harness state:

```math
\mu_{m,t}=\mathbb{E}\left[r_{t}\mid m_{t}=m,H_{t}\right].
```

As other decision modules change, the expected benefit of updating
module $`m`$ may also change. Module selection in HEMO is therefore
naturally modeled as a nonstationary credit assignment problem.

### G-A Attenuation of Stale Module Credit

For each module $`m`$, HEMO maintains a discounted selection count and
reward sum,

```math
n^{(\gamma)}_{m,t}=\gamma n^{(\gamma)}_{m,t-1}+\mathbf{1}\{m_{t}=m\},\qquad R^{(\gamma)}_{m,t}=\gamma R^{(\gamma)}_{m,t-1}+\mathbf{1}\{m_{t}=m\}r_{t},
```

where $`\gamma\in(0,1)`$. Equivalently, an observation collected at
outer step $`s`$ contributes with weight $`\gamma^{t-s}`$ at step $`t`$.

Proposition 1 (Geometric attenuation of stale credit). Consider an outer
step $`\tau`$ after which the harness enters a different search regime.
Let

```math
W^{-}_{m,t}=\sum_{s\leq\tau}\mathbf{1}\{m_{s}=m\}\gamma^{t-s}.
```

denote the total weight at step $`t>\tau`$ assigned to observations of
module $`m`$ collected no later than $`\tau`$. Then

```math
W^{-}_{m,t}=\gamma^{t-\tau}W^{-}_{m,\tau}. \tag{35}
```

Proof. Factoring $`\gamma^{t-\tau}`$ from the definition gives

```math
W^{-}_{m,t}=\gamma^{t-\tau}\sum_{s\leq\tau}\mathbf{1}\{m_{s}=m\}\gamma^{\tau-s}=\gamma^{t-\tau}W^{-}_{m,\tau}.
```

Since $`\gamma\in(0,1)`$, credit collected under earlier harness states
loses weight geometrically as the outer trajectory proceeds. $`\square`$

This attenuation does not require module $`m`$ to be selected again. By
comparison, an undiscounted estimator retains unit weight for every
historical observation until additional observations of the same module
dilute their influence.

To illustrate the effect on module utility, consider a local model in
which the mean reward is $`\mu_{m}^{-}`$ up to $`\tau`$ and
$`\mu_{m}^{+}`$ afterward. Let $`W^{+}_{m,t}`$ denote the discounted
weight of observations collected after $`\tau`$. For
$`W^{-}_{m,t}+W^{+}_{m,t}>0`$, define the weighted average of these
means as

```math
\widetilde{\mu}_{m,t}=\frac{W^{-}_{m,t}\mu_{m}^{-}+W^{+}_{m,t}\mu_{m}^{+}}{W^{-}_{m,t}+W^{+}_{m,t}}.
```

Then

```math
\left|\widetilde{\mu}_{m,t}-\mu_{m}^{+}\right|=\frac{W^{-}_{m,t}}{W^{-}_{m,t}+W^{+}_{m,t}}\left|\mu_{m}^{-}-\mu_{m}^{+}\right|.
```

Together with Eq. (35), this identity shows that, as new observations of
module $`m`$ accumulate after the change, the relative contribution of
earlier observations to this weighted average decreases.

### G-B Recovery of Exploration Pressure

Discounting also affects modules that have not been selected recently.
Let

```math
N_{t}=\sum_{j\in\mathcal{M}}n^{(\gamma)}_{j,t},\qquad b_{m,t}=c\sqrt{\frac{\log(1+N_{t})}{n^{(\gamma)}_{m,t}}}
```

denote the total discounted count and the UCB exploration bonus,
respectively.

Proposition 2 (Exploration recovery for an unselected module). Suppose
module $`m`$ has previously been selected but is not selected during the
following $`\ell`$ outer steps. Then

```math
n^{(\gamma)}_{m,t+\ell}=\gamma^{\ell}n^{(\gamma)}_{m,t},\qquad\bar{r}^{(\gamma)}_{m,t+\ell}=\bar{r}^{(\gamma)}_{m,t}.
```

Moreover, because exactly one module is selected at every outer step,
$`N_{t+\ell}\geq 1`$, giving

```math
b_{m,t+\ell}\geq c\sqrt{\frac{\log 2}{\gamma^{\ell}n^{(\gamma)}_{m,t}}}. \tag{36}
```

Proof. When $`m`$ is not selected, its discounted count and reward sum
are both multiplied by $`\gamma`$ at every outer step. After $`\ell`$
steps,

```math
n^{(\gamma)}_{m,t+\ell}=\gamma^{\ell}n^{(\gamma)}_{m,t},\qquad R^{(\gamma)}_{m,t+\ell}=\gamma^{\ell}R^{(\gamma)}_{m,t}.
```

Their ratio is unchanged, while substituting the discounted count and
$`N_{t+\ell}\geq 1`$ into the exploration bonus gives Eq. (36). For
$`0<\gamma<1`$, this lower bound for the bonus at time $`t+\ell`$
increases with $`\ell`$ at a rate proportional to $`\gamma^{-\ell/2}`$.
Thus, the longer module $`m`$ remains unselected, the larger its
guaranteed exploration bonus becomes, increasing its opportunity to be
selected again even without an improvement in its estimated reward.
$`\square`$

Key Takeaway. Discounting provides two properties that are useful for
stateful harness self-evolution. Credit collected under earlier harness
states is attenuated geometrically, and modules that have not been
selected recently receive larger exploration bonuses as their discounted
counts decrease, making them more likely to be selected again. Together,
these effects allow the scheduler to respond when the utility of a
module changes after other parts of the harness have been updated.

These results do not imply that discounted UCB universally dominates
standard UCB. In a stationary setting, retaining the complete history
can provide a more accurate estimate of a fixed module utility. In HEMO,
however, module utility depends on the evolving harness state, so
discounting exchanges some statistical efficiency under stationarity for
greater responsiveness to changing module utility. This motivation is
consistent with established analyses of discounted UCB for nonstationary
bandit problems \[57\].

## Appendix H Experimental Details

### H-A Memory Filesystem and Record Schema

HEMO maintains a filesystem-based memory that persists optimization
experience across successive harness states. Fixed evaluation API and
memory logging routines ensure that different harness states produce
records under a common schema. Evaluated candidates are stored as
structured candidate records following the MemoryRecord schema, while
diagnostic summaries and stagnation reports are maintained as distinct
report records within the same memory filesystem.

Table XIII summarizes the fields most relevant to experience retrieval
and the memory context exposed to subsequent AOD steps. The schema
combines task information, evaluation outcomes, search lineage, and
multi-objective status. In particular, improved_archive, on_pareto_pf,
high_hv, and low_runtime provide compact descriptors of a candidate’s
contribution and current position in the candidate archive. The Pareto
related annotations are updated as the active archive changes, while the
original score vector remains available for detailed comparison. These
Pareto annotations expose whether a candidate contributes to the current
nondominated archive and which region of the quality–efficiency
trade-off it represents. Such information is useful because
multi-objective archives are designed not only to retain high-quality
solutions, but also to preserve convergence and diversity across
competing objectives \[64, 65\]. In HEMO, these archive statistics are
retained as explicit memory attributes so that later search decisions
can access this information directly.

For backbones with multiple interacting operators, the memory
additionally records the target operator through target_operator and the
operator composition mainly through operator_constitution and
combination_context. This preserves the context in which an operator
produced its observed performance, allowing subsequent search decisions
to reason about interactions among algorithmic components instead of
treating each operator candidate in isolation. Such context is important
because alternative designs of the same operator can exhibit different
strengths and inheritance relationships, while operators with different
functional roles may interact through complementary, conflicting, or
mutually exclusive effects \[19\]. Prior work on multi-operator
evolutionary search similarly shows that combining operators with
complementary behaviors and coordinating their usage can be critical to
overall search performance \[66, 67\].

|                      |                             |                                                                                                                                                                                                                    |
| -------------------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Role                 | Memory field                | Meaning and type                                                                                                                                                                                                   |
| Retrieval scope      | task_id                     | Task associated with the record (str), used to restrict retrieval to the current task or related scope.                                                                                                            |
|                      | family, representation      | Problem family and solution representation (Optional\[str\]), used for matching related search experience.                                                                                                         |
|                      | objective_dims              | Objective dimensionalities represented by the record (List\[str\], List\[int\]).                                                                                                                                   |
|                      | timestamp                   | Record creation time (float), providing a weak recency preference during retrieval.                                                                                                                                |
| Evaluation context   | score                       | Observed candidate score vector (Any, normally a numeric list), typically containing negative HV and per-instance runtime.                                                                                         |
|                      | valid, error                | Evaluation validity and failure information (Optional\[bool\], Optional\[str\]).                                                                                                                                   |
|                      | improved_archive            | Whether the candidate improved the candidate archive when first evaluated (Optional\[bool\]).                                                                                                                      |
|                      | on_pareto_pf                | Whether the candidate or operator combination currently belongs to the active Pareto archive (bool).                                                                                                               |
|                      | high_hv, low_runtime        | Indicators of relatively strong HV or runtime among active Pareto records (bool). Whether the record is above the median in HV or below the median in runtime among active candidate Pareto records, respectively. |
|                      |                             |                                                                                                                                                                                                                    |
| Search context       | parent_ids, used_memory_ids | Parent candidates and historical records used during generation (List\[str\]).                                                                                                                                     |
|                      | description, summary        | Textual description of the candidate and a compact summary of its search outcome (str).                                                                                                                            |
| Operator interaction | target_operator             | Operator selected for modification in a multi-operator solver (Optional\[str\]).                                                                                                                                   |
|                      | context_operator_ids        | Identifiers of the accompanying operators in the evaluated composition (Dict\[str, str\]).                                                                                                                         |
|                      | operator_constitution       | Complete operator composition associated with the observed evaluation result (Dict\[str, Any\]).                                                                                                                   |
|                      | combination_context         | Textual description of the operator combination and its search context (str).                                                                                                                                      |

TABLE XIII: Memory fields most relevant to experience retrieval and
subsequent search decisions.

### H-B Harness Self-Evolution and Inference Protocols for HEMO and AOD Baselines

Design instances. Table XIV summarizes the problem sizes and numbers of
instances used when evaluating generated heuristics or operator
combinations during algorithm design. For source tasks, these instances
are used during harness self-evolution. For the corresponding transfer
tasks, they are used only after the trained harness state has been fixed
for inference. Under the SEMO backbone, the instance settings and
evaluation protocol for TSP, Bi-CVRP, and Bi-KP follow MPaGE \[18\].
Under NSGA-II, the benchmark construction and design protocol for FJSP
follow E2OC \[19\]. The remaining tasks use the same evaluation pipeline
with the problem-specific configurations described in Appendix B.

|            |          |                                |           |                                        |           |
| ---------- | -------- | ------------------------------ | --------- | -------------------------------------- | --------- |
|            |          | SEMO                           |           | NSGA-II                                |           |
| Family     | Task     | Design size                    | Instances | Design size                            | Instances |
| TSP        | Bi-TSP   | 20 cities                      | 10        | 20 cities                              | 10        |
|            | Tri-TSP  | 20 cities                      | 10        | 20 cities                              | 10        |
| Routing    | Bi-CVRP  | 50 customers                   | 10        | 50 customers                           | 10        |
|            | Bi-SPDP  | 20 nodes incl. depot           | 20        | 20 nodes incl. depot                   | 20        |
| Knapsack   | Bi-KP    | 50 items                       | 10        | 50 items                               | 10        |
|            | Bi-MDKP  | 50 items                       | 10        | 50 items                               | 10        |
| Scheduling | Bi-FJSP  | 20 jobs; 5, 10, or 15 machines | 15        | Brandimarte Mk15; 30 jobs, 15 machines | 1         |
|            | Tri-FJSP | 20 jobs; 5, 10, or 15 machines | 15        | Brandimarte Mk15; 30 jobs, 15 machines | 1         |

TABLE XIV: Problem sizes and numbers of instances used for heuristic or
operator design.

HEMO self-evolution and inference settings. For both backbones, the
initial harness population contains five harness states. The discounted
UCB scheduler uses discount factor $`\gamma=0.98`$ and exploration
coefficient $`c=\sqrt{2}`$. During inference, the candidate population
size is 20 for SEMO, and, for NSGA-II, the population size of each
operator type and the complete operator combination population size are
both set to 20. For same-task inference, up to the latest 1,000 memory
records collected during harness self-evolution are loaded to warm-start
the memory filesystem. In intra-family cross-task inference, no
source-task memory is transferred and the target task starts with a
fresh memory filesystem. The LLM temperature is set to 1.0 for all
models used.

For inference, we exclude harness states produced during initialization
and select one state from the remaining harness state Pareto archive
using normalized Euclidean distance to the empirical ideal point. Let
$`\mathcal{H}`$ denote the eligible harness states and let
$`\mathbf{s}(H)=(s_{1}(H),\ldots,s_{D}(H))`$ denote the lower-is-better
harness score vector. For each dimension,

```math
z_{d}^{\mathrm{ideal}}=\min_{H\in\mathcal{H}}s_{d}(H),\qquad z_{d}^{\mathrm{nadir}}=\max_{H\in\mathcal{H}}s_{d}(H).
```

We normalize each harness score as

```math
\tilde{s}_{d}(H)=\frac{s_{d}(H)-z_{d}^{\mathrm{ideal}}}{z_{d}^{\mathrm{nadir}}-z_{d}^{\mathrm{ideal}}},
```

with $`\tilde{s}_{d}(H)=0`$ when the denominator is zero, and select

```math
H^{*}=\arg\min_{H\in\mathcal{H}}\sqrt{\sum_{d=1}^{D}\tilde{s}_{d}(H)^{2}}.
```

Thus, the ideal point is empirical, formed from the best observed value
of each harness score dimension among the eligible harness states. The
selected harness is subsequently fixed during inference on both the
source task and the related task used for intra-family transfer.

Traditional MOEA baselines. We implement SEMO, NSGA-II \[7\],
MOEA/D \[8\], and PFG-MOEA \[37\] within our evaluation pipeline, using
task-specific representations and variation operators. SEMO uses the
fixed seed heuristic operator provided for operator design, while
NSGA-II uses the corresponding seed operator combination without
modification by an LLM. MOEA/D reuses task-specific seed operators,
applying segment relocation, reversal, and multi-segment modification to
Bi-TSP and Tri-TSP, relocation, swap, and segment reversal to Bi-CVRP
and Bi-SPDP, and bit-flip mutation, uniform crossover, and repair-based
mutation to Bi-KP and Bi-MDKP. For PFG-MOEA, we use partially mapped
crossover and swap mutation on Bi-TSP, Tri-TSP, and Bi-CVRP, and uniform
crossover followed by bit-flip mutation and feasibility repair on Bi-KP
and Bi-MDKP. These operator types follow the permutation and binary
variation choices described by MPaGE \[18\]. For Bi-SPDP, PFG-MOEA
instead reuses the task-specific relocation, swap, and reversal
operators with signed-permutation repair. The task-specific decoders and
feasibility safeguards are retained in all implementations. For Bi-FJSP
and Tri-FJSP, NSGA-II, MOEA/D, and PFG-MOEA use the seed
operation-priority crossover and mutation, followed by
machine-assignment crossover and mutation.

LLM-based AOD baselines. We preserve the search mechanisms and
hyperparameters of the original LLM-based AOD frameworks, with two
common controls for comparison. The heuristic or operator population
size is set to 20 for EoH \[14\], MEoH \[17\], MPaGE \[18\], and
E2OC \[19\], matching the population size used during HEMO inference.
Each method terminates when the same maximum number of generated
operator candidates is reached. All CPU-based evaluations were conducted
on AMD EPYC 9555 processors. Traditional MOEAs and LLM-based AOD methods
were configured to evaluate five instances of the same problem size in
parallel. For final testing, every solver configuration is independently
evaluated five times, and the mean performance over these runs is used
as its reported performance to reduce stochastic variation from the
underlying MOEA.

HEMO self-evolution cost breakdown. Harness self-evolution introduces a
one-time computational cost from evaluating candidate harness states.
For Bi-KP with the SEMO backbone, self-evolution on the source task
requires approximately 37.67 wall-clock hours and \$4.22 in GPT-4.1-nano
API calling cost on average. For Bi-CVRP with NSGA-II, the corresponding
process requires approximately 80.08 hours and \$12.67 in API calling
cost on average. Across all four source-task settings and independent
runs, the largest wall-clock runtime is about 216.56 hours and the
largest GPT-4.1-nano token cost is about \$29.52. The Claude Opus 4.8
Proposer and GPT-5 Realizer incur average costs of approximately \$12.53
and \$21.80 per complete run, respectively, across all source tasks.
This self-evolution cost is a one-time investment for obtaining the
evolved harness and accumulated optimization memory. The resulting
harness is subsequently reused during inference and intra-family
transfer without repeating harness self-evolution, reducing the need to
rediscover favorable quality–runtime trade-off regions from scratch.

## Appendix I Additional Experiments

### I-A Comparison with Expert-Designed TSP Operators

To further assess the quality of the operator combinations produced by
HEMO, we compare the best-HV operator combinations of NSGA-II designed
by HEMO (HEMO-NSGA-II) with several commonly used expert-designed TSP
operators and their sequential compositions. We do not include OX-based
combinations, as OX is outside the three operator interfaces considered
in our NSGA-II TSP backbone. Moreover, the expert comparison in
E2OC \[19\] shows that augmenting OX and swap with additional
local-search operators generally degrades performance relative to the
corresponding expert configurations. We therefore evaluate the three
operators individually, three sequential compositions, E2OC, and the
operator combination generated by HEMO on Bi-TSP with
$`N\in\{20,50,100\}`$.

|                                  |                |                    |                |                    |                |                    |                     |                     |
| -------------------------------- | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | ------------------- | ------------------- |
|                                  | $`N=20`$       |                    | $`N=50`$       |                    | $`N=100`$      |                    | Overall             |                     |
| Method                           | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | Mean HV$`\uparrow`$ | Speedup$`\uparrow`$ |
| NSGA-II + 2-opt                  | 0.6241         | 257.486            | 0.4607         | 249.499            | 0.3549         | 251.704            | 0.4799              | 1.531$`\times`$     |
| NSGA-II + 3-opt                  | 0.6152         | 260.655            | 0.4607         | 253.314            | 0.3549         | 249.597            | 0.4769              | 1.521$`\times`$     |
| NSGA-II + Or-opt                 | 0.6150         | 266.671            | 0.3647         | 262.096            | 0.2832         | 272.126            | 0.4210              | 1.450$`\times`$     |
| NSGA-II + 2opt-3opt-oropt        | 0.5469         | 257.407            | 0.3612         | 252.412            | 0.2836         | 244.447            | 0.3972              | 1.540$`\times`$     |
| NSGA-II + 3opt-2opt-oropt        | 0.5474         | 175.315            | 0.3605         | 166.707            | 0.2782         | 205.978            | 0.3954              | 2.120$`\times`$     |
| NSGA-II + oropt-2opt-3opt (seed) | 0.5476         | 160.376            | 0.3613         | 158.706            | 0.2835         | 198.335            | 0.3975              | 2.245$`\times`$     |
| NSGA-II + E2OC                   | 0.6202         | 395.898            | 0.5013         | 380.750            | 0.3694         | 384.861            | 0.4970              | 1.000$`\times`$     |
| NSGA-II + HEMO                   | 0.6158         | 210.879            | 0.5105         | 202.730            | 0.3837         | 194.252            | 0.5033              | 1.911$`\times`$     |

TABLE XV: Comparison of HEMO-NSGA-II with expert-designed TSP operators
and operator combinations. HV and runtime are reported for 50 test
instances at each problem size. Mean HV averages the three problem
sizes. Speedup is computed from the mean runtime across the three sizes,
using the slowest method as $`1\times`$. Best values in each column are
shown in bold.

|          |                |                    |                |                    |                |                    |                |                    |                |                    |                |                    |
| -------- | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ | -------------- | ------------------ |
|          | Bi-FJSP        |                    |                |                    |                |                    | Tri-FJSP       |                    |                |                    |                |                    |
|          | ID             |                    | OOD            |                    | All            |                    | ID             |                    | OOD            |                    | All            |                    |
| Method   | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | Time$`\downarrow`$ |
| SEMO     | 0.7430         | 1.482              | 0.7789         | 14.672             | 0.7610         | 8.077              | 0.5434         | 5.014              | 0.3210         | 12.117             | 0.4322         | 8.566              |
| NSGA-II  | 0.7166         | 1339.077           | 0.5915         | 1295.714           | 0.6540         | 1317.396           | 0.3066         | 1293.551           | 0.1784         | 1183.967           | 0.2425         | 1238.759           |
| MOEA/D   | 0.8738         | –                  | 0.7801         | –                  | 0.8269         | –                  | 0.5516         | –                  | 0.3293         | –                  | 0.4404         | –                  |
| PFG-MOEA | 0.8565         | 287.431            | 0.7535         | 401.254            | 0.8050         | 344.343            | 0.5447         | 589.162            | 0.3218         | 879.100            | 0.4333         | 734.131            |
| EoH      | 0.8226         | 4.591              | 0.7824         | 14.657             | 0.8025         | 9.624              | 0.5533         | 9.233              | 0.3259         | 21.124             | 0.4396         | 15.179             |
| MEoH     | 0.8421         | 2.985              | 0.7838         | 14.960             | 0.8130         | 8.973              | 0.5563         | 7.545              | 0.3230         | 9.253              | 0.4397         | 8.399              |
| MPaGE    | 0.8735         | 3.754              | 0.7894         | 16.534             | 0.8315         | 10.144             | 0.5516         | 7.369              | 0.3311         | 11.129             | 0.4414         | 9.249              |
| HEMO     | 0.8651         | 2.035              | 0.7942         | 13.254             | 0.8296         | 7.645              | 0.5514         | 6.651              | 0.3369         | 9.775              | 0.4441         | 8.213              |

TABLE XVI: Additional FJSP results with the SEMO backbone. ID comprises
15 synthetic instances and OOD comprises 15 Brandimarte instances. Time
is in seconds per instance. Best displayed values are shown in bold,
including ties, and “–” denotes runs exceeding the time limit.

Table XV shows that HEMO achieves the highest HV at $`N=50`$ and
$`N=100`$, while 2-opt remains slightly better at $`N=20`$. Averaged
across the three problem sizes, HEMO obtains the highest HV, clearly
exceeding the strongest expert operator, 2-opt, and outperforming E2OC.
This result is notable because several manually composed operator
sequences perform substantially worse than the strongest individual
operators, indicating that simply combining multiple neighborhood
operators does not guarantee better search performance.

The operator combination designed by HEMO also achieves a favorable
runtime profile. It achieves a $`1.911\times`$ speedup relative to the
slowest method, while attaining a runtime close to that of the fastest
operator combination at the largest problem size. Some expert
combinations execute faster, but exhibit considerably lower HV. These
results provide additional evidence that HEMO can discover operator
combinations that remain competitive with strong expert operators in
both solution quality and computational efficiency.

### I-B Additional Results with the SEMO Backbone

Table XVI reports additional results on Bi-FJSP and Tri-FJSP. HEMO
achieves the highest OOD HV on both tasks. On Bi-FJSP, MPaGE achieves a
slightly higher overall HV, while HEMO has the lowest runtime among the
LLM-based AOD methods across all reported splits. On Tri-FJSP, HEMO
achieves the highest overall HV and the lowest overall runtime among the
LLM-based AOD methods, although MEoH is faster on the OOD instances.
These results highlight the effectiveness of the learned heuristics on
the OOD instances, despite not achieving the highest HV on the design
distribution used during harness self-evolution.

### I-C Additional Results with the NSGA-II Backbone

Table XVII reports results with the NSGA-II backbone on the
multi-objective routing tasks and the knapsack tasks. Expert, E2OC, and
HEMO are compared within the same NSGA-II backbone using HV, IGD, and
runtime. For the NSGA-II experiments on Bi-KP and Bi-MDKP, each
objective is the negative selected profit divided by the total available
profit for that objective:

```math
f_{k}(\mathbf{x})=-\frac{\sum_{i=1}^{n}p_{i}^{(k)}x_{i}}{\sum_{i=1}^{n}p_{i}^{(k)}},\qquad k\in\{1,2\}. \tag{37}
```

HV is computed in this normalized minimization space with reference
point $`\mathbf{r}=(0,0)`$. The bounding ideal point is
$`\mathbf{z}=(-1,-1)`$. This protocol is shared by all three methods and
differs from the protocol used in the SEMO knapsack experiments. Their
HV values are therefore not directly comparable across backbones, and
the test instances also follow different generation procedures.

|             |                |                   |                    |                |                   |                    |                |                   |                    |
| ----------- | -------------- | ----------------- | ------------------ | -------------- | ----------------- | ------------------ | -------------- | ----------------- | ------------------ |
|             | Expert         |                   |                    | E2OC           |                   |                    | HEMO           |                   |                    |
| Setting     | HV$`\uparrow`$ | IGD$`\downarrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | IGD$`\downarrow`$ | Time$`\downarrow`$ | HV$`\uparrow`$ | IGD$`\downarrow`$ | Time$`\downarrow`$ |
| Bi-CVRP 20  | 0.6001         | 0.011265          | 173.681            | 0.5953         | 0.012716          | 139.499            | 0.6011         | 0.011267          | 119.408            |
| Bi-CVRP 50  | 0.5232         | 0.031433          | 243.641            | 0.5179         | 0.039418          | 279.866            | 0.5467         | 0.012060          | 292.293            |
| Bi-CVRP 100 | 0.4579         | 0.095994          | 235.605            | 0.5138         | 0.043941          | 1651.226           | 0.5457         | 0.014028          | 1361.897           |
| Bi-SPDP 20  | 0.7447         | 0.036631          | 154.625            | 0.7671         | 0.012824          | 158.575            | 0.7670         | 0.011057          | 162.802            |
| Bi-SPDP 50  | 0.7951         | 0.041620          | 165.747            | 0.8185         | 0.020679          | 163.603            | 0.8268         | 0.015460          | 167.782            |
| Bi-SPDP 100 | 0.8010         | 0.024209          | 176.933            | 0.8128         | 0.015857          | 195.670            | 0.8200         | 0.011203          | 184.557            |
| Bi-KP 50    | 0.6237         | 0.009070          | 396.716            | 0.6323         | 0.000268          | 139.499            | 0.6380         | 0.000372          | 158.701            |
| Bi-KP 100   | 0.6039         | 0.019835          | 350.862            | 0.6299         | 0.001442          | 156.866            | 0.6388         | 0.000511          | 158.013            |
| Bi-KP 200   | 0.5914         | 0.028303          | 282.454            | 0.6353         | 0.000849          | 152.226            | 0.6467         | 0.000511          | 146.383            |
| Bi-MDKP 50  | 0.5083         | 0.004763          | 397.447            | 0.5153         | 0.001644          | 254.650            | 0.5148         | 0.002123          | 172.544            |
| Bi-MDKP 100 | 0.5011         | 0.005855          | 355.499            | 0.5148         | 0.001965          | 289.035            | 0.5138         | 0.001831          | 192.561            |
| Bi-MDKP 200 | 0.4891         | 0.007465          | 279.699            | 0.4957         | 0.003953          | 379.050            | 0.5034         | 0.001404          | 187.168            |

TABLE XVII: Additional NSGA-II-based results, averaged over 50 test
instances per setting. Time is in seconds per instance. Best displayed
values are shown in bold and HEMO columns are shaded.

HEMO achieves the highest HV in nine of the twelve settings and the
lowest IGD in nine settings. On Bi-CVRP, it achieves the highest HV at
every size and the lowest IGD at sizes 50 and 100. On Bi-SPDP, HEMO
still achieves the lowest IGD at all three sizes and the highest HV at
sizes 50 and 100, though E2OC has a slightly higher HV at size 20. On
Bi-KP, HEMO achieves the highest HV at all sizes, while E2OC achieves
the lowest IGD at size 50 and HEMO achieves the lowest IGD at sizes 100
and 200. On Bi-MDKP, E2OC has the highest HV at sizes 50 and 100 and the
lowest IGD at size 50. HEMO achieves the lowest IGD at sizes 100 and
200, the highest HV at size 200, and the lowest runtime at all three
sizes. Overall, both quality indicators generally favor HEMO,
highlighting its effectiveness and generalization ability across both
routing and knapsack tasks.

### I-D Visualization of Obtained Solutions

Figures 4 and 5 compare the final solution fronts obtained using
operators evolved by HEMO with those produced by traditional MOEAs on
Bi-KP, Bi-MDKP, Bi-TSP, and Tri-TSP at three problem sizes. These
comparisons complement the aggregate HV and IGD results by illustrating
the objective trade-offs achieved by the designed operators on both
source and transfer tasks.

With the SEMO backbone, Figure 4 compares HEMO with SEMO, NSGA-II,
MOEA/D, and PFG-MOEA. The advantage is particularly visible on the TSP
tasks: HEMO reaches regions with shorter distances across objectives,
with a clear separation from several baselines at larger problem sizes.
The knapsack solution distributions overlap more strongly, showing that
the advantage depends on the specific tasks.

With the NSGA-II backbone, Figure 5 compares HEMO-designed operators
with the expert-designed operator combination. The improved solution
distributions on Bi-TSP and Tri-TSP show that the learned operators
remain effective when transferred from two to three objectives. On Bi-KP
and Bi-MDKP, the distributions overlap more, while the quantitative
results show higher HV for HEMO at every displayed size. Together, these
results illustrate the ability of HEMO-designed heuristics to discover
competitive trade-offs beyond those obtained with fixed expert-designed
heuristics.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/figure-5.webp)

Fig. 4: Final solution archives of HEMO-SEMO and expert-designed
baselines across 50 test instances per setting. Rows correspond to
Bi-KP, Bi-MDKP, Bi-TSP, and Tri-TSP. Columns correspond to increasing
problem sizes. Knapsack objectives are shown as positive profits (higher
is better), and TSP objectives as distances (lower is better). All saved
final archive points are retained.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/figure-6.webp)

Fig. 5: Final solution archives of operator combinations designed by
HEMO and expert-designed operator combinations under NSGA-II, using
matched population and generation budgets. Each panel includes 50 test
instances. Rows correspond to Bi-KP, Bi-MDKP, Bi-TSP, and Tri-TSP.
Columns correspond to increasing problem sizes. Knapsack profits are
divided by the total available profit of the corresponding objective
(higher is better). TSP objectives are distances (lower is better). All
saved final archive points are retained.

## Appendix J Representative Discovered Heuristics and Operator Combinations

In this section, we give representative examples of two LLM-evolved
operator designs, with Bi-TSP under SEMO and Bi-KP under NSGA-II
providing comparisons with MPaGE and E2OC, respectively. For HEMO, each
box pairs a concise natural-language explanation with the complete
executable heuristic or operator implementation. Code formatting and
comments are condensed without changing the algorithmic logic. For each
candidate, we provide its design idea, reported score, unique
identifier, and an excerpt of the algorithm code. These examples
characterize particular discovered designs, while aggregate performance
is evaluated in the broader experimental results.

### J-A Bi-TSP with SEMO: HEMO and MPaGE

Both selected heuristics first filter the solution archive by Pareto
dominance and use randomly weighted, normalized tour costs to select a
parent tour. They differ mainly in neighborhood construction, with MPaGE
sampling from a broader menu, whereas HEMO pairs block relocation with
segment reversal and explicitly removes duplicate neighbors. Neither
implementation requires improvement over the parent, as each returns the
best sampled neighbor with a swap fallback if it coincides with the
parent. Thus, the comparison concerns how a bounded neighborhood is
explored.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-11.svg)

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-12.svg)

Compared with MPaGE, HEMO uses a similar sampling budget to explore two
complementary changes to each sampled segment, moving it elsewhere in
the tour or reversing its order. This gives each segment two ways to
improve the tour, while deduplication avoids evaluating the same
neighbor repeatedly. Together with removing the explicit no-operation
option, this focuses computation on distinct alternatives. Symmetric
scalarization weights also give both objectives equal emphasis across
search steps. These mechanisms make more effective use of the sampling
budget, consistent with the selected heuristic’s higher HV and lower
runtime.

### J-B Bi-KP with NSGA-II: HEMO and E2OC

The selected combinations contain three binary-chromosome operators:
kp_bitflip, kp_crossover, and kp_repair_mutation. Both designs use
profit and weight information. The principal distinction is where
randomized profit scalarization enters the combination and whether
repair preserves the incoming chromosome. E2OC constructs new greedy
solutions in its repair operator, whereas HEMO combines scalarized
construction with mutation and uses its final repair operator to modify
the incoming solution.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-13.svg)

E2OC’s final repair rebuilds from an empty selection, discarding the
mutation and crossover results. In HEMO, mutation mixes the incoming
solution with a greedy selection under a random objective preference,
while repair preserves and refines the result. Wider objective weights
encourage exploration near either objective extreme, and complementary
crossover preserves both parents’ bit values across the two children
before repair. Final repair fills unused capacity and allows feasible
exchanges favoring higher-density items. Together, these choices explore
diverse trade-offs while retaining useful inherited combinations.

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-14.svg)

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-15.svg)

![](arxiv-2610-40023v1--c4b0bdfcacd0.figures/inline-16.svg)

59, 60, 61, 62, 63, 64, 65, 66, 67
