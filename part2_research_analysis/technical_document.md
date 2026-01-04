
# Part 2: Research Analysis & Problem Solving

**Candidate Name: Likitha Kukunarapu**

---

## 1. Introduction

Modern conversational AI systems are powerful but still unreliable in real-world usage. In production settings, issues such as hallucinated facts, inconsistent answers across turns, bias, and prompt sensitivity can significantly reduce user trust and pose safety risks.

In this document, I analyze these failure modes from a practical machine learning perspective. Rather than proposing idealized solutions, I focus on **approaches that are feasible under real-world constraints**, such as limited compute budgets, latency requirements, and imperfect data. I also prioritize problems based on their **impact on user safety and system reliability**, which mirrors how these issues would be handled in an applied ML engineering role.

---

## 2. Problem Analysis

### 2.1 Inconsistent Responses Across Conversation Turns

**What happens**
The model contradicts earlier answers or changes its stance during the same conversation.

**Why this happens**

* Transformer models do not maintain an explicit belief state; they rely entirely on token-level context.
* The training objective (next-token prediction) optimizes local fluency, not long-term consistency.
* Long conversations may exceed the effective context window, weakening attention to earlier facts.
* Sampling-based decoding introduces randomness that can amplify inconsistency.

**How I would measure it**

* Ask logically equivalent follow-up questions and compute contradiction rates using a Natural Language Inference (NLI) model.
* Track factual statements across turns and measure belief stability.
* Human evaluation on multi-turn coherence for complex conversations.

---

### 2.2 Hallucination (Fabricated or Incorrect Facts)

**What happens**
The model produces confident but incorrect or unverifiable information.

**Why this happens**

* The model is trained to generate plausible text, not to verify truth.
* Knowledge is stored implicitly in parameters, which leads to generalization errors.
* Reward models often favor confidence and fluency over uncertainty.
* The model lacks access to up-to-date or domain-specific information.

**How I would measure it**

* Evaluate on factual QA datasets with known ground truth.
* Measure hallucination rate (unsupported factual claims per 1,000 tokens).
* Human evaluation for open-ended factual correctness.
* Attribution checks: whether answers can be supported by verifiable sources.

---

### 2.3 Demographic Bias

**What happens**
Outputs differ unfairly based on demographic attributes in prompts.

**Why this happens**

* Biases present in large-scale training corpora.
* Historical stereotypes embedded in language.
* Limited counterfactual or fairness-focused supervision.
* Reward models not explicitly optimized for fairness.

**How I would measure it**

* Counterfactual testing (swap demographic attributes, keep intent constant).
* Group-wise outcome disparity metrics.
* Benchmarking using bias and toxicity evaluation datasets.

---

### 2.4 Prompt Sensitivity

**What happens**
Small changes in wording lead to drastically different outputs.

**Why this happens**

* Attention mechanisms are highly sensitive to token ordering.
* The model overfits to surface-level prompt patterns.
* Lack of robustness training on paraphrased inputs.

**How I would measure it**

* Generate paraphrased versions of prompts and measure output variance.
* Embedding-level similarity between outputs.
* Stability metrics across semantically equivalent prompts.

---

## 3. Prioritization of Issues

Given limited time and compute, I would prioritize:

1. **Hallucination** – This directly impacts safety, trust, and correctness, especially in high-stakes domains.
2. **Inconsistent Responses** – This degrades user experience and undermines confidence in the system.

Bias and prompt sensitivity are critical issues, but I would address them after establishing basic factual reliability and conversational consistency.

---

## 4. Proposed Solutions

### 4.1 Reducing Hallucination with Retrieval-Augmented Generation (RAG)

**Technical approach**

* Introduce a retrieval layer that fetches relevant documents from a curated knowledge base.
* Condition generation on retrieved context instead of relying solely on parametric memory.
* Encourage uncertainty-aware responses when evidence is insufficient.
* Fine-tune on grounded question-answering datasets where answers must be supported by retrieved text.

**Data & compute requirements**

* Curated document corpus (internal knowledge base or filtered public data).
* Grounded QA training data.
* Moderate compute for embedding generation and fine-tuning.

**Estimated timeline**

* Retrieval system setup: ~2 weeks
* Model integration and fine-tuning: ~3 weeks
* Evaluation and iteration: ~2 weeks

**Success metrics**

* Reduction in hallucination rate.
* Increase in factual accuracy scores.
* Human evaluation of trustworthiness.
* Latency impact within acceptable bounds.

**Risks & limitations**

* Retrieval errors can introduce new failure modes.
* Increased system complexity and inference latency.
* Coverage limited by the quality of the knowledge base.

---

### 4.2 Improving Consistency via Belief Tracking

**Technical approach**

* Maintain a lightweight belief memory that stores extracted factual claims.
* Compare new responses against stored beliefs using NLI-based contradiction detection.
* Penalize contradictions during decoding or post-generation filtering.
* Optionally fine-tune on datasets annotated for conversational consistency.

**Data & compute requirements**

* Multi-turn dialogue data with consistency annotations.
* Moderate fine-tuning cost.

**Success metrics**

* Reduction in contradiction rate.
* Improved multi-turn coherence scores.
* Human evaluation of conversational stability.

**Risks & limitations**

* Incorrect beliefs may persist if not corrected.
* Added engineering complexity.

---

## 5. Experimental Design (Hallucination Reduction)

### Hypothesis

Integrating retrieval-augmented generation significantly reduces hallucination without degrading response quality.

### Experimental setup

* **Control**: Base conversational model.
* **Treatment**: Same model with retrieval-augmented generation.

Both models are evaluated on the same factual and semi-open-ended prompts.

### Data & sample size

* ~1,000 prompts across multiple domains.
* Balanced for difficulty and topic.
* Sample size chosen to detect ≥10% hallucination reduction with high confidence.

### Statistical analysis

* Paired statistical tests comparing hallucination rates.
* Bootstrap confidence intervals for factual accuracy.
* Inter-annotator agreement for human evaluations.

### Expected outcomes

* **Positive**: Hallucination drops with minimal latency increase → deploy broadly.
* **Mixed**: Accuracy improves but latency increases → optimize retrieval.
* **Negative**: No improvement → refine retrieval quality or supervision signal.

---

## 6. Broader Implications

### Impact on model capabilities

* Improved trust and factual reliability.
* Slight increase in latency and infrastructure cost.
* More cautious responses in uncertain scenarios.

### Safety vs. performance trade-offs

* Grounding can reduce creative freedom in open-ended tasks.
* Explicit uncertainty handling may feel less fluent.
* Trade-off between speed and correctness must be carefully managed.

### User communication

* Transparently communicate when answers are grounded in external sources.
* Provide citations or indicators of uncertainty.
* Clearly explain limitations of the system.

---

## 7. Assumptions & Constraints

* The system is a transformer-based conversational model trained with supervised fine-tuning and reinforcement learning from human feedback.
* Inference latency and compute cost are constrained.
* Solutions prioritize deployability over theoretical optimality.

---

## 8. References

* Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
* Lin et al., *TruthfulQA*
* Bai et al., *Constitutional AI*
* Dziri et al., *Faithfulness in Dialogue Systems*

---


