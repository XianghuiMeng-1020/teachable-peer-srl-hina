# SRL Codebook

Status: **FROZEN FOR PILOT VALIDATION ONLY.**  
This codebook is standalone. It does **not** import, reuse, or translate the project’s Learning-by-Teaching (LBT) taxonomy.

Measurement term: **observable SRL-process evidence in dialogue**.  
A code never claims that latent self-regulated learning was directly observed.

Theoretical spine: Winne & Hadwin / COPES.  
Operationalize only dialogue-observable evidence of task definition/orientation, goals/planning, monitoring, evaluation, and adaptation. Generic cognitive or content work is **not** automatically SRL.

Reliability hard gate (frozen before any coding):

- raw agreement ≥ .80
- Cohen’s κ ≥ .75
- Krippendorff’s α (nominal) ≥ .75

Target performance ≥ .80 where feasible. Thresholds must not be weakened after seeing pilot results.

Coding mode: **condition-label masked and outcome-masked**. This is **not** condition-blind coding. `AGENT_PEER` appears only in the multi-AI configuration. Coders may infer configuration from that functional identity. Do not guess the experimental hypothesis.

---

## 1. Construct statement

This study codes **observable dialogue evidence consistent with a specified regulatory operation** in a shared inquiry task.

The latent construct of interest is learners’ regulation of that task (defining it, planning it, monitoring it, evaluating it, adapting it).  
The measured object is **evidence in a human message**, not the learner’s hidden cognitive state.

Preferred wording:

> “This turn contains observable dialogue evidence consistent with [ORIENT_TASK / PLAN / MONITOR / EVALUATE / ADAPT].”

Forbidden wording:

> “The student was planning / monitoring / self-regulating.”

---

## 2. Inferential boundary

| Claim allowed | Claim forbidden |
| --- | --- |
| The message is consistent with a named regulatory operation | The learner was in that SRL phase |
| The speaker checked progress / judged a product / changed a plan **in the text** | The learner learned, mastered, or improved |
| The speaker asked for content or produced content (`TASK_WORK`) | Asking an AI is automatically metacognitive seeking |
| No regulatory or task-work evidence is visible (`NO_SRL_EVIDENCE`) | Every human turn is SRL |

Not observable from these logs: self-efficacy, effort, cognitive load, mastery, unstated goals, learning outcomes, click/gaze monitoring, trait SRL.

---

## 3. Unit of coding

**One platform human message = one coding unit.**

- Do not split sentences into extra units.
- Assign exactly one `primary_srl_code`.
- If two regulatory functions are equally visible, set `multi_function=1` and optionally one `secondary_srl_code` from the five SRL codes. The primary network will use **PRIMARY only**.
- Timestamps and message order stay as in the log.

---

## 4. Minimum context

Use, in this order:

1. preceding dialogue turn #2 (may be blank);
2. preceding dialogue turn #1 (may be blank);
3. the TARGET human turn;
4. `stage`;
5. pseudonymous speaker (`HUMAN_A` / `HUMAN_B`).

Do **not** use a following turn.  
Do **not** use condition labels, scores, or any older research codes.

Actor labels you may see: `HUMAN_A`, `HUMAN_B`, `AGENT_ASSIST`, `AGENT_PEER`.

---

## 5. PRIMARY codes

Allowed `primary_srl_code` values:

`ORIENT_TASK` | `PLAN` | `MONITOR` | `EVALUATE` | `ADAPT` | `TASK_WORK` | `NO_SRL_EVIDENCE`

### 5.1 `ORIENT_TASK`

**Definition.** Observable evidence that the speaker is trying to understand **what the task, constraint, or requirement is**.

**Include when** the turn mainly:

- names a worksheet section or knowledge-card demand and asks what it requires;
- clarifies the deliverable, rule, or constraint before deciding what to do;
- checks “what are we supposed to produce / what does this cell mean?”

**Exclude when**:

- the speaker already decides order, strategy, or next action → `PLAN`;
- the speaker fills or requests content for a cell → `TASK_WORK`;
- the speaker only asks whether the group has started, with no task object → usually `NO_SRL_EVIDENCE`.

**Nearest competitors.** `PLAN` (action/order vs. requirement); `TASK_WORK` (producing vs. interpreting the task).

**Synthetic positives.**

1. “For the data-collection row, what counts as a required condition?”
2. “Does this cell want uses, limits, or both?”
3. “Which knowledge card is the ‘do not upload interviews’ rule on?”

**Hard negatives.**

1. “Let’s do data-collection first, then ethics.” → `PLAN` (order), not orientation.
2. “Data collection: AI may suggest keywords but we must read the sources.” → `TASK_WORK` unless the turn is judging or planning rather than supplying the answer.

**Target-layer guidance.** Required. Typical: `GROUP_TASK`. If asking an agent what the task requires: `AI_TOOL`. If asking the partner to explain the requirement: `PEER`.

---

### 5.2 `PLAN`

**Definition.** Observable evidence that the speaker is deciding **what action, order, or strategy should be taken**.

**Include when** the turn specifies future organization, sequence, or learning/task strategy:

- who will draft vs. check **as a work strategy**;
- “first align the four cards, then write principles”;
- “only ask the assistant about hard cells.”

**Exclude when**:

- the turn only interprets what is required → `ORIENT_TASK`;
- the turn requests or produces the content itself → `TASK_WORK`;
- “you click submit / I’ll type / you go first” with no learning or task strategy → `NO_SRL_EVIDENCE`;
- the turn announces a **change** to a prior plan → `ADAPT`.

**Nearest competitors.** `ORIENT_TASK`; `TASK_WORK`; `ADAPT`; pure coordination.

**Synthetic positives.**

1. “You draft the uses column; I will check it against card 2 before we lock it.”
2. “Let’s finish all four cards before writing the four principles.”
3. “If a cell is messy, we ask the assistant for a checklist, not for the final sentence.”

**Hard negatives.**

1. “@AGENT_ASSIST write the uses and limits for report-writing.” → `TASK_WORK` (instrumental request).
2. “You click submit.” → `NO_SRL_EVIDENCE` (pure interface coordination).

**Target-layer guidance.** Required. Strategy for the shared worksheet → `GROUP_TASK`. Assigning the partner a regulatory role → `PEER`. Telling an agent how it will be used as a tool in the plan → `AI_TOOL`. A plan only about one’s own next cognitive step → `SELF`.

---

### 5.3 `MONITOR`

**Definition.** Observable evidence that the speaker is **checking state**: progress, comprehension, completeness, or uncertainty about whether work is on track.

**Include when**:

- asking whether a section is still missing;
- reporting that the speaker cannot see part of the board;
- proposing a completeness check (“shall we look again before we stop?”);
- stating uncertainty about understanding, without yet judging quality against a standard.

**Exclude when**:

- the speaker judges a product against a standard → `EVALUATE`;
- the speaker only says “ok / yes / sure / mm” with no check object → `NO_SRL_EVIDENCE`;
- “I submitted” as a status ping with no gap or check → `NO_SRL_EVIDENCE`;
- the speaker changes the plan because of the check → if the **change** is the point, `ADAPT`.

**Nearest competitors.** `EVALUATE` (judgment vs. check); `NO_SRL_EVIDENCE` (bare ack).

**Synthetic positives.**

1. “Did we cover the ethics card yet?”
2. “I can only see part of the table — is the last row filled?”
3. “I’m not sure I understand ‘core analysis’ here; do we still have that cell open?”

**Hard negatives.**

1. “This wording is too weak for the course rule.” → `EVALUATE`.
2. “Ok.” after a partner statement, no check object → `NO_SRL_EVIDENCE`.

**Target-layer guidance.** Required. Checking own understanding → `SELF`. Asking the partner whether something is done → `PEER` or `GROUP_TASK`. Checking whether an agent answered the needed point → `AI_TOOL`.

---

### 5.4 `EVALUATE`

**Definition.** Observable evidence that the speaker is **judging a product or process against an explicit or contextually recoverable standard**.

**Include when**:

- a comparison is visible: adequate / not adequate, allowed / not allowed, consistent / inconsistent with a named or recoverable rule;
- the speaker rejects or accepts a draft **because** it meets or misses a standard.

**Exclude when**:

- a normative content sentence is simply the answer being written (“students must not paste private data”) with no judgment of a product → `TASK_WORK`;
- only completeness is checked (“is that row empty?”) → `MONITOR`;
- judgment plus an expressed change of plan/strategy → `ADAPT`;
- “sounds good / sure” with no standard → `NO_SRL_EVIDENCE`.

**Nearest competitors.** `TASK_WORK` (stating a rule vs. judging a product); `MONITOR`; `ADAPT`.

**Synthetic positives.**

1. “That sentence still lets AI write the conclusion — it fails the ‘core work stays human’ rule.”
2. “The assistant’s list is fine for keywords, but it is not good enough as our final wording.”
3. “Your example treats the model like a library; that does not match the ‘not a fact database’ card.”

**Hard negatives.**

1. “Do not upload interview audio without consent.” as filling the ethics cell → `TASK_WORK`.
2. “Nice.” / “Sure.” with no standard → `NO_SRL_EVIDENCE`.

**Target-layer guidance.** Required. Judging own draft → `SELF`. Judging partner text → `PEER`. Judging the shared table → `GROUP_TASK`. Judging agent output → `AI_TOOL`.

---

### 5.5 `ADAPT`

**Definition.** Observable evidence of **CHANGE** in plan, strategy, or intended action after some check or judgment.

**Include when** the text itself shows a revision:

- “Then let’s stop asking cell-by-cell and write from the four principles instead.”
- “We were going to paste the assistant text; let’s only keep the checklist and write the sentences ourselves.”

**Exclude when**:

- judgment only, no expressed change → `EVALUATE`;
- a first plan with no prior plan in the turn → `PLAN`;
- the learner later does something else in a **following** message — **do not infer adaptation from later actions**. Following turns are not in the packet.

**Nearest competitors.** `EVALUATE`; `PLAN`.

**Synthetic positives.**

1. “That check shows we skipped privacy — drop the examples and add a consent line first.”
2. “Asking the assistant for full paragraphs is making us copy; from here we only ask for risks, then we write.”
3. “Forget splitting by column. We’ll each take one knowledge card and then merge.”

**Hard negatives.**

1. “This draft is too close to the assistant’s wording.” (no change stated) → `EVALUATE`.
2. Next-turn silence or a new content sentence after a critique is **not** visible here → do not code `ADAPT` on the critique turn.

**Target-layer guidance.** Required. Changing one’s own approach → `SELF`. Redirecting the partner → `PEER`. Changing the shared procedure → `GROUP_TASK`. Changing how the agent will be used → `AI_TOOL`.

---

### 5.6 `TASK_WORK`

**Definition.** Contextual **non-SRL** node: substantive task cognition or production **without** observable regulatory evidence.

**Include when** the speaker:

- states, explains, or pastes task content;
- fills a cell;
- asks a peer or agent to **give the answer / write this / what should I put here?** (instrumental help-seeking);
- produces a normative rule as the worksheet answer rather than as a judgment of a draft.

**Exclude when** the turn’s main job is orienting, planning, monitoring, evaluating, or adapting.

**Nearest competitors.** All five SRL codes; `NO_SRL_EVIDENCE` (no task substance).

**Synthetic positives.**

1. “@AGENT_ASSIST list allowed and forbidden uses for the presentation row.”
2. “Images may be AI-generated; the spoken argument must be ours.”
3. “Card 1: the model is not an always-accurate fact database.”

**Hard negatives.**

1. “Before we fill that, what does the cell actually ask for?” → `ORIENT_TASK`.
2. “Your sentence is not strong enough for the no-substitution rule.” → `EVALUATE`.

**Target-layer guidance.** `regulation_target` **must** be `NOT_APPLICABLE`.

**Network note.** `TASK_WORK` is **not** an SRL category. It may later anchor how regulation sits inside task activity. It **will** be a primary network node.

---

### 5.7 `NO_SRL_EVIDENCE`

**Definition.** Escape code: no defensible regulatory evidence **and** no substantive task work.

**Include when**: greetings, bare acknowledgements, off-task social talk, pure interface coordination (“you click submit”), empty pings.

**Exclude when** any of the five SRL codes or `TASK_WORK` is defensible. If uncertain between this and an SRL code, prefer `NO_SRL_EVIDENCE` (fail-closed). If uncertain between this and `TASK_WORK`, use `TASK_WORK` only when task content is actually present.

**Nearest competitors.** Short `MONITOR`/`EVALUATE`; thin `PLAN`; `TASK_WORK`.

**Synthetic positives.**

1. “Hi.”
2. “Ok.”
3. “You click it.”

**Hard negatives.**

1. “Ok — but is the ethics row still empty?” → `MONITOR`.
2. “Ok, you write the first column and I take ethics.” → `PLAN` if it organizes the work strategy.

**Target-layer guidance.** `regulation_target` **must** be `NOT_APPLICABLE`.

**Network note.** This code stays in the corpus for measurement completeness. It **will not** be a primary network node.

---

## 6. Regulation-target layer

Orthogonal field. It does **not** replace the PRIMARY SRL comparison.

Allowed values: `SELF` | `PEER` | `GROUP_TASK` | `AI_TOOL` | `AMBIGUOUS` | `NOT_APPLICABLE`

Rules:

- If `primary_srl_code` is one of the five SRL codes → target **cannot** be `NOT_APPLICABLE`. Use `AMBIGUOUS` when the object of regulation is unclear.
- If `primary_srl_code` is `TASK_WORK` or `NO_SRL_EVIDENCE` → target **must** be `NOT_APPLICABLE`.

This layer supports interpretation (who/what is being regulated). It is not a socially shared regulation (SSRL) codebook and must not be used to turn the study into an SSRL paper.

---

## 7. Precedence rules

Apply in order:

1. If no readable evidence of regulation **and** no task substance → `NO_SRL_EVIDENCE`.
2. If the turn’s point is an expressed **change** of plan/strategy/action → `ADAPT`.
3. Else if the turn judges a product/process against a recoverable standard → `EVALUATE`.
4. Else if the turn checks state, progress, comprehension, completeness, or on-track uncertainty → `MONITOR`.
5. Else if the turn specifies future organization/strategy/sequence → `PLAN`.
6. Else if the turn interprets what the task/constraint/requirement is → `ORIENT_TASK`.
7. Else if the turn produces or instrumentally requests task content → `TASK_WORK`.
8. Else → `NO_SRL_EVIDENCE`.

Regulatory evidence outranks `TASK_WORK`.  
Do not guess. Fail closed toward `NO_SRL_EVIDENCE` when an SRL code is not supported by the visible text plus the two preceding turns.

---

## 8. Difficult boundaries (locked)

### ORIENT_TASK vs PLAN

- `ORIENT_TASK` = what the task/constraint/requirement **is**.
- `PLAN` = what action/order/strategy **should be taken**.

### PLAN vs TASK_WORK

- Planning must specify future organization, strategy, or sequence.
- Simply requesting or producing task content is `TASK_WORK`.

### MONITOR vs EVALUATE

- `MONITOR` = checking state, progress, comprehension, completeness, uncertainty.
- `EVALUATE` = judging a product/process against an explicit or contextually recoverable standard.

### EVALUATE vs TASK_WORK

A normative content statement is not automatically evaluation. There must be evidence of judgment or comparison.

### EVALUATE vs ADAPT

- Judgment only = `EVALUATE`.
- Judgment plus an **expressed** change in plan/strategy/action = `ADAPT`.

### ADAPT

Require observable evidence of CHANGE in **this** turn. Do not infer adaptation because the learner performs another action later.

### Instrumental help-seeking

“Give me the answer / write this / what should I put here?” is not automatically SRL. Unless the utterance itself includes observable task-definition, planning, monitoring, evaluation, or adaptation evidence, code `TASK_WORK`.

### Pure coordination

“You click submit / I’ll type / you go first”:

- `PLAN` only when it regulates learning/task strategy in a substantively meaningful way;
- otherwise `NO_SRL_EVIDENCE`, or `TASK_WORK` if substantive task work is present.

### Short acknowledgements

“ok / yes / fine / mm / sure”: do not infer evaluation or monitoring without explicit contextual evidence in the target turn (the prior turn alone is not enough if the target is only an ack).

---

## 9. Non-examples (do not code as SRL)

- Greeting the group or an agent.
- Bare “ok / mm / sure / fine”.
- “I submitted.” with no check or judgment.
- Pasting or restating a knowledge card as the cell answer.
- Asking an agent to generate the cell.
- Teaching or explaining content to a peer or agent **without** a regulatory operation.
- Correcting a typo with no standard or monitoring object.
- Off-task jokes.

---

## 10. Masking rules

Coders must **not** be shown:

- condition labels C2/C3;
- room names;
- pre/post scores or any outcome;
- old LBT, human-move, generative-depth, or AI-affordance labels;
- this study’s hypotheses.

Coders **may** see agent functional identity (`AGENT_ASSIST`, `AGENT_PEER`) because it is part of the interaction being coded.

Call the protocol: **condition-label masked and outcome-masked coding**.  
Do **not** call it condition-blind.

---

## 11. Adjudication rules

- Two primary coders work independently.
- A third person adjudicates **disagreements only**, using this codebook and the same context window.
- Agreed cells are not rewritten.
- Adjudication assigns `primary_srl_code` and, if needed, `regulation_target`.
- `secondary_srl_code` is diagnostic; disagreement on secondary does not by itself fail the reliability gate.
- If the codebook’s category definitions change after the pilot, the existing 100 labels are **not** automatically valid under the new codebook.

---

## 12. Reliability gate

Computed on **pre-adjudication PRIMARY** labels only.

PASS only if all of:

- raw agreement ≥ .80
- Cohen’s kappa ≥ .75
- Krippendorff’s alpha (nominal) ≥ .75

Do not merge or drop rare categories to pass.  
If `ADAPT` or another theoretically central code is too rare to diagnose, flag `RARE_CATEGORY_REQUIRES_TARGETED_VALIDATION` — that is neither automatic failure nor automatic success.

Do not compute condition-specific reliability.

See `protocols/PILOT_FAIL_CLOSED.md`.

---

## 13. Network-use note (design freeze, not a result)

Primary network **candidate nodes**:

- `ORIENT_TASK`
- `PLAN`
- `MONITOR`
- `EVALUATE`
- `ADAPT`
- `TASK_WORK`

**Excluded as a network node:** `NO_SRL_EVIDENCE`

`TASK_WORK` is not an SRL category but may later anchor the embedding of regulation in substantive task activity.  
`NO_SRL_EVIDENCE` is coded for measurement completeness and is excluded from later network nodes.

Window size, edge normalization, inferential tests, and software are **not** frozen in this version.

---

## 14. Coder fields

| Field | Allowed values |
| --- | --- |
| `pilot_id` | supplied |
| `primary_srl_code` | the seven codes above |
| `regulation_target` | `SELF` `PEER` `GROUP_TASK` `AI_TOOL` `AMBIGUOUS` `NOT_APPLICABLE` |
| `multi_function` | `0` or `1` |
| `secondary_srl_code` | blank unless `multi_function=1`; then one of the five SRL codes only |
| `coder_confidence` | `HIGH` `MEDIUM` `LOW` |
| `coder_note` | optional short memo |

Do not add categories during pilot coding without PI approval.

---

## 15. Version

`SRL_CODEBOOK_v0_1` — created for the 100-item reliability pilot and the separate 20-item training discussion. No labels were assigned by this document’s authors.
