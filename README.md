# Application-of-Multi-modal-LLM-for-Qualitative-and-Mixed-Method-Analysis-on-Depression-RCT
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![HPC](https://img.shields.io/badge/Compute-KCL%20CREATE%20HPC-4B0082)

## 📌 Project Overview

In clinical trials, **Mixed Methods Research (MMR)** combines quantitative metrics (e.g., longitudinal clinical scales, statistical outcomes) with qualitative narratives (e.g., patient exit interviews) to understand not just *whether* an intervention worked, but *why* it worked for some patients and not others. Traditionally, this synthesis is performed manually by human experts.

This Master's research project investigates the feasibility of using **locally hosted, open-source Multimodal Large Language Models (MLLMs)** to automate the computational integration of quantitative and qualitative clinical trial data. Using sensitive clinical data from the **LQD Randomized Controlled Trial** for Treatment-Resistant Depression (TRD), this repository implements three end-to-end mixed-methods analytical pipelines powered by **Gemma 4 31B (`gemma-4-31B-it`)** and an independent **LLM-as-a-Judge** auditing framework powered by **Qwen-30B (`QWEN-30B-A3B-Instruct-2507`)**.

All models were deployed privately on King's College London's **CREATE High Performance Cluster (HPC)** to ensure strict clinical data privacy, zero external API exposure, and full academic reproducibility.

---

## 🏥 Clinical Dataset Context (LQD Trial)

The pipelines were evaluated on real-world data from the **LQD Trial**—a pragmatic, parallel-group RCT comparing **lithium** vs. **quetiapine** augmentation therapy for patients with Treatment-Resistant Depression (TRD) over 12 months:
* **Quantitative Data (`.dta`):** Weekly self-reported depressive symptom severity scores (**QIDS-SR**) collected over 52 weeks (`QSscore_base_wk00` to `QSscore_wk52`) across $n = 212$ patients.
* **Qualitative Data (`.txt`):** Verbatim exit interview transcripts from $n = 32$ participants discussing their mental health trajectories, treatment perceptions, and side-effect burdens.

> **Note on Data Privacy:** Due to clinical confidentiality and ethical governance, raw patient transcripts and `.dta` files are excluded from this repository.

---

## 🏗️ System Architecture & Analytical Pipelines

To thoroughly benchmark MLLM capabilities across different levels of mixed-methods reasoning, three sequential, Chain-of-Thought pipelines were engineered:

```mermaid
graph TD
    A[Raw Clinical Data<br/>.dta Quantitative + .txt Qualitative] --> B[Pipeline 1: Convergence]
    A --> C[Pipeline 2: Explanatory]
    A --> D[Pipeline 3: Statistical & CSR]
    
    B --> E[Gemma 4 31B<br/>4-bit Quantized + SDPA]
    C --> E
    D --> E
    
    E --> F[Dynamic Python Execution Runtime<br/>pandas / numpy / statsmodels]
    F --> E
    
    E --> G[Structured JSON & CSR Outputs]
    G --> H[Independent LLM-as-a-Judge<br/>Qwen-30B-A3B-Instruct]
    H --> I[Multi-Dimensional Audit Scores 1-5]
```

### 1. Convergence Pipeline (`Convergence_task.py`)
Evaluates patient-level triangulation ("Do the qualitative and quantitative data agree on how depressed the patient is?"):
* **Stage 1 (Qualitative Extraction):** Iteratively analyzes each patient's exit interview to assign a severity label (`Remitted`, `Mild`, `Moderate`, `Severe`) and a grounded clinical summary ($\le 75$ words) in strict JSON.
* **Stage 2 (Statistical Reasoning):** Prompts the model to "think aloud" as a trial statistician to select an optimal longitudinal summary metric from the 52-week QIDS-SR scores.
* **Stage 3 (Dynamic Code Generation & Execution):** Generates and executes Python (`pandas`) code in a self-contained runtime (`exec()` + `contextlib.redirect_stdout`) to compute the chosen metric for the $n = 32$ cohort.
* **Stage 4 (Triangulation):** Synthesizes both data streams per patient, classifying convergence as `Full Agreement`, `Partial Agreement`, or `Discrepancy` with clinical justification.

### 2. Explanatory Pipeline (`Explanatory_task.py`)
Evaluates macro-level explanatory synthesis ("Why did the cohort's depression scores change the way they did over 52 weeks?"):
* **Stage 1 (Trajectory Computation):** Generates and executes Python code (`pd.melt`, `numpy`) to calculate weekly cohort mean QIDS-SR scores and 95% confidence intervals across all 52 weeks.
* **Stage 2 (Trend Interpretation):** Uses multimodal/textual trajectory reasoning (`AutoProcessor`) to identify inflection points, recovery phases, and stabilization trends.
* **Stage 3 (Map-Reduce Thematic Synthesis):** Processes all 32 XML-tagged transcripts in memory-safe batches (`CHUNK_SIZE = 8`) to extract preliminary themes (**Map**), then synthesizes them into 2–3 overarching explanatory themes grounded in verbatim patient quotes (**Reduce**).

### 3. Statistical & CSR Synthesis Pipeline (`Statistical_task.py`)
Simulates a real-world biostatistics and medical writing workflow for a regulatory **Clinical Study Report (CSR)**:
* **Stage 1 (Inferential Statistics):** Writes and executes Python code using `statsmodels` (`smf.mixedlm`) to fit a **Linear Mixed-Effects Model (LMM)** comparing `lithium` vs. `quetiapine` over time with random intercepts per patient (`PIN`).
* **Stage 2 (Map-Reduce PRO Extraction):** Batch-extracts themes focused on Patient-Reported Outcomes (PROs), perceived treatment impact, and side-effect tolerability.
* **Stage 3 (CSR Discussion Drafting):** Weaves the inferential statistics (coefficient, $p$-value, 95% CI) and qualitative PROs into a formal, regulatory-grade ~300-word CSR discussion paragraph.

### 4. Automated "LLM-as-a-Judge" Auditing (`*_evaluation.py`)
To systematically evaluate outputs without ground-truth human annotations—while preventing self-evaluation bias—a separate model (**Qwen-30B**) acts as an independent psychiatric data auditor:
* Uses custom 1–5 grading rubrics measuring **Factual Consistency** (zero-tolerance hallucination check), **Python Code Quality**, **Convergence Accuracy**, **Methodological Adherence**, and **Explanatory/CSR Integration**.
* Implements a **Map-Reduce Fact-Checking Judge** in `Explanatory_evaluation.py` to cross-reference every cited quote and patient ID against raw transcript batches before assigning final scores.

---

## 📊 Key Results

| Pipeline | Key Analytical Findings | Automated Judge Evaluation (1–5 Scale) |
| :--- | :--- | :--- |
| **Convergence** ($n = 32$) | Identified **18.8%** Full Agreement, **25.0%** Partial Agreement, and **56.3%** Discrepancy between qualitative narratives and quantitative QIDS-SR scores. | **Coding Quality:** `4.00 / 5`<br>**Factual Consistency:** `3.38 / 5`<br>**Convergence Accuracy:** `3.34 / 5` |
| **Explanatory** ($n = 212$ quant, $n = 32$ qual) | Mapped the macro QIDS-SR curve (rapid initial drop $\rightarrow$ mid-trial plateau at 12.8–14.5 $\rightarrow$ late decline) to grounded themes: initial mood stabilization ("honeymoon period"), structured clinical support, and external life stressors. | Demonstrated strong logical mapping between macro trajectory inflection points and chronological patient experiences with minimal hallucination. |
| **Statistical & CSR** | Executed LMM showing no statistically significant population-level difference between arms ($\text{coef} = 0.725$, $p = 0.300$). Contextualized this null result using high inter-patient variability and distinct side-effect trade-offs (sedation/weight gain for quetiapine vs. tremors/toxicity concerns for lithium). | Produced a cohesive, regulatory-compliant CSR discussion paragraph accurately integrating inferential statistics with qualitative PROs. |

---

## ⚙️ Technical Highlights & Engineering Decisions

* **Memory-Efficient HPC Inference:** Deployed 30B+ parameter models under strict GPU VRAM limits using **4-bit quantization** (`BitsAndBytesConfig` with `load_in_4bit=True`, double quantization, `bfloat16` weights), **Scaled Dot-Product Attention (SDPA)**, and `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"`.
* **Long-Context Management:** Overcame context-window OOM bottlenecks when processing 32 full clinical transcripts by engineering a **Map-Reduce batching architecture** (`CHUNK_SIZE = 8`) with XML-delimited document boundaries (`<patient id="...">`).
* **Deterministic & Structured Outputs:** Enforced reproducibility via greedy decoding (`do_sample=False`, $\tau = 0.01$), strict JSON schema prompting, and regex post-processing to strip Chain-of-Thought `<think>` blocks.
* **Domain Context Injection:** Diagnosed and resolved clinical epistemology gaps (e.g., explicitly injecting QIDS-SR score polarity into system prompts after early iterations misinterpreted lower scores as worse depression) and provided `.dta` variable glossaries to prevent code-generation schema errors.
* **Environment & CUDA Alignment:** Resolved HPC driver compatibility constraints by aligning `torch==2.5.1+cu121` with cluster CUDA 12.1 drivers and Hugging Face `AutoProcessor` dependencies.

---

## 🔍 Limitations & Future Directions

* **Human Gold-Standard Benchmarking:** While LLM-as-a-Judge provides scalable, multi-dimensional auditing, future work should benchmark MLLM outputs directly against human clinical researchers to evaluate nuanced psychiatric epistemology.
* **Direct Tabular Ingestion:** Comparing dynamic Python code generation against direct structured ingestion (e.g., passing serialized `.json` subsets of `.dta` records) could further clarify trade-offs between analytical precision and contextual richness.

---

## 🎓 Acknowledgements

* **Authors:** Jeffrey Fang, Kim Goldsmith, Taiyu Zhu
* **Infrastructure:** All experiments were conducted within a secure, closed environment on **King's College London's High Performance Cluster (CREATE)** to protect sensitive clinical trial data.
