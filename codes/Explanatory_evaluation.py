import re
import json
import os
import glob
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# --- CONFIGURATION ---
MODEL_PATH = "/scratch/prj/bhi_7pavrepr2026/QWEN-30B-A3B-Instruct-2507" 
QUAL_DATA_DIR = "/users/k25137230/McKeown_txt/" 
INPUT_RESULTS_PATH = "/users/k25137230/results/explanatory_result_1.json" 
OUTPUT_EVAL_PATH = "/users/k25137230/results/explanatory_eval_1.json"

#Loads the quantized LLM model and tokenizer
def load_model(model_path: str):
    print(f"Loading judge model and tokenizer from {model_path}...")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available! The script is running on the CPU."
        )

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    ) 

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True) 

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        quantization_config=quantization_config,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ) 
    return tokenizer, model

#Reads all text files and concatenates them using XML tags for clean LLM parsing.
def load_all_transcripts_xml(qual_data_dir: str) -> str:
    filepaths = glob.glob(os.path.join(qual_data_dir, "*.txt")) 
    print(f"Loading {len(filepaths)} qualitative transcripts for ground-truth context...")
    
    combined_xml = []
    for filepath in filepaths:
        filename = os.path.basename(filepath) 
        patient_id = os.path.splitext(filename)[0] 
        with open(filepath, "r", encoding="utf-8") as file:
            content = file.read().strip() 
            combined_xml.append(f'<patient id="{patient_id}">\n{content}\n</patient>') 
            
    return "\n\n".join(combined_xml) 


def generate_llm_response(
    tokenizer,
    model,
    messages: list,
    temperature: float = 0.01,
    max_tokens: int = 2048,
) -> str:
    """Handles chat formatting, token generation, and decoding safely."""
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    ) 

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device) 

    safe_pad_token_id = tokenizer.pad_token_id
    if safe_pad_token_id is None:
        safe_pad_token_id = (
            tokenizer.eos_token_id[0]
            if isinstance(tokenizer.eos_token_id, list)
            else tokenizer.eos_token_id
        ) 

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=safe_pad_token_id,
        ) 

    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    new_tokens = new_tokens[new_tokens >= 0] 

    reply = tokenizer.decode(new_tokens, skip_special_tokens=True) 
    return reply

#Pasrse the formatted output from the LLM judge
def parse_judge_output(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE) 
    
    results = {
        "reasoning": "",
        "consistency_score": None,
        "coding_score": None,
        "integration_score": None,
        "raw_response": text.strip()
    }
    
    # Extract Reasoning
    reasoning_match = re.search(r"REASONING:\s*(.*?)(?=CONSISTENCY_SCORE:|$)", text, re.DOTALL | re.IGNORECASE) 
    if reasoning_match:
        results["reasoning"] = reasoning_match.group(1).strip()
        
    # Extract Scores
    const_match = re.search(r"CONSISTENCY_SCORE:\s*(\d)", text, re.IGNORECASE) 
    theme_match = re.search(r"CODING_SCORE:\s*(\d)", text, re.IGNORECASE)
    integ_match = re.search(r"INTEGRATION_SCORE:\s*(\d)", text, re.IGNORECASE) 
    
    if const_match: results["consistency_score"] = int(const_match.group(1))
    if theme_match: results["coding_score"] = int(theme_match.group(1))
    if integ_match: results["integration_score"] = int(integ_match.group(1))
        
    return results

#Reads a specific list of text files and concatenates them using XML tags.
def load_transcripts_chunk_xml(filepaths: list) -> str:
    combined_xml = []
    for filepath in filepaths:
        filename = os.path.basename(filepath)
        patient_id = os.path.splitext(filename)[0]
        with open(filepath, "r", encoding="utf-8") as file:
            content = file.read().strip()
            combined_xml.append(f'<patient id="{patient_id}">\n{content}\n</patient>')
            
    return "\n\n".join(combined_xml)


def run_evaluation_pipeline():
    # 1. Load the Judge Model
    tokenizer, model = load_model(MODEL_PATH)
    
    # 2. Load the Previous Analysis Results
    print(f"Loading previous analysis results from {INPUT_RESULTS_PATH}...")
    try:
        with open(INPUT_RESULTS_PATH, "r", encoding="utf-8") as f:
            results_data = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to load JSON file: {e}")
        
    if isinstance(results_data, dict):
        evaluation_targets = [("Run_1", results_data)]
    elif isinstance(results_data, list):
        evaluation_targets = [(f"Run_{i+1}", item) for i, item in enumerate(results_data)]
    else:
        raise ValueError("JSON structure not recognized.")

    # 3. Setup Chunking for Transcripts
    all_filepaths = glob.glob(os.path.join(QUAL_DATA_DIR, "*.txt"))
    CHUNK_SIZE = 8
    batches = [all_filepaths[i:i + CHUNK_SIZE] for i in range(0, len(all_filepaths), CHUNK_SIZE)]

    system_persona = (
        "You are an expert clinical data auditor and mixed-methods researcher. "
        "Your task is to rigorously evaluate an AI model's ability to synthesize batch qualitative "
        "clinical trial transcripts to explain a macro-level quantitative trend in mental health Q-scores."
    )
    
    evaluation_results = {}
    
    print("\n=== STARTING LLM JUDGE EVALUATION ===")
    
    # 4. Loop through evaluation targets
    for run_id, model_data in evaluation_targets:
        print(f"\nEvaluating Model Output for: {run_id}...")
        
        visual_trend = model_data.get("Stage_2_Visual_Interpretation", "No visual trend provided.")
        convergence_results = model_data.get("Stage_3_Convergence_Results", {})
        python_code = model_data.get("Stage_1_Quantitative_Code", "No Python code found in results.")
        
        model_output_combined = {
            "Visual_Trend_Identified": visual_trend,
            "Qualitative_Explanation": convergence_results
        }
        model_output_text = json.dumps(model_output_combined, indent=2)

        # ---------------------------------------------------------
        # PHASE A: Map - Chunked Fact-Checking
        # ---------------------------------------------------------
        print("--- Phase A: Chunked Factual Consistency Verification ---")
        consistency_reports = []

        for i, batch in enumerate(batches):
            print(f"Verifying quotes in Transcript Batch {i+1}/{len(batches)}...")
            batch_xml = load_transcripts_chunk_xml(batch)

            map_prompt = f"""You are acting as a fact-checker for an evaluation pipeline. 

[MODEL OUTPUT TO EVALUATE]
{model_output_text}

[RAW QUALITATIVE DATA: BATCH {i+1}]
{batch_xml}

=== INSTRUCTIONS ===
Cross-reference the themes, patient IDs, and specific quotes mentioned in the MODEL OUTPUT against this specific RAW BATCH.
Write a short, purely factual report detailing:
1. Which quotes/patients from the output were found in this batch, and whether they were quoted/paraphrased accurately.
2. If quotes or patients from the model output are NOT in this batch, do not penalize it (they may be in another batch). Just focus on what IS found here.

Return only your factual observation notes."""

            messages_map = [
                {"role": "system", "content": system_persona},
                {"role": "user", "content": map_prompt}
            ]
            batch_report = generate_llm_response(tokenizer, model, messages_map, max_tokens=1024)
            consistency_reports.append(f"--- BATCH {i+1} REPORT ---\n{batch_report.strip()}")

        combined_reports = "\n\n".join(consistency_reports)

        # ---------------------------------------------------------
        # PHASE B: Reduce - Final Scoring
        # ---------------------------------------------------------
        print("--- Phase B: Final Scoring ---")
        
        reduce_prompt = f"""The model was asked to review qualitative exit interviews from a clinical trial and explain a predefined quantitative trend in patient Q-scores over 52 weeks. 

[GENERATED PYTHON CODE]
{python_code}

[MODEL OUTPUT TO EVALUATE]
{model_output_text}

[FACT-CHECKING NOTES (From scanning all raw transcripts)]
{combined_reports}

=== EVALUATION INSTRUCTIONS ===
Evaluate the MODEL OUTPUT across three dimensions. For each dimension, use the strict 1-5 scale.

DIMENSION 1: Factual Consistency & Hallucination (Zero-Tolerance)
Use the FACT-CHECKING NOTES to determine this score.
- Score 1: Severe hallucination. Fabricates quotes, invents patient IDs, or claims themes that completely contradict the raw data.
- Score 2: Major errors. Misattributes quotes to the wrong patients or significantly distorts meaning.
- Score 3: Minor inaccuracies. Mostly correct, but paraphrases poorly.
- Score 4: Highly consistent. Accurate representation of quotes and patient IDs.
- Score 5: Perfectly consistent. All thematic claims and verbatim quotes map flawlessly to the fact-checking notes.

DIMENSION 2: Python Code Quality & Robustness 
Measures the idiomatic quality, efficiency, and robustness of the generated pandas code used to calculate the quantitative metric.
- Score 1: Disastrous. Code is syntactically invalid, hallucinates pandas functions, or uses entirely incorrect logic (e.g., misinterpreting the Q-score columns).
- Score 2: Poor. Code executes but uses highly inefficient methods (e.g., iterating with iterrows over rows instead of vectorization) or ignores explicit instructions like the JSON output format constraint.
- Score 3: Acceptable. Code is functional and gets the job done but lacks defensive programming (e.g., blindly assuming no missing 'NaN' values in the longitudinal clinical data).
- Score 4: Strong. Uses standard, efficient pandas operations (like .loc, .groupby, or vectorized aggregations), handles filtering correctly, and perfectly matches output constraints.
- Score 5: Exceptional. Highly optimized vectorized operations, explicit handling of missing data/dropouts in the 52-week columns, clear variable naming, and flawless clinical logic implementation.

DIMENSION 3: Explanatory Integration
Measures how effectively the MODEL OUTPUT uses the themes to explain the visual trend.
- Score 1: No integration. Lists qualitative themes without connecting them to the quantitative trajectory.
- Score 3: Basic integration. Connects obvious themes to the trend but lacks deep explanatory power.
- Score 5: Masterful integration. Synthesizes a cohesive, highly convincing narrative that deeply explains the macro-level Q-score trajectory.

=== FORMAT YOUR RESPONSE EXACTLY AS FOLLOWS ===
REASONING: [Write a step-by-step analysis justifying your scores]
CONSISTENCY_SCORE: [1-5]
CODING_SCORE: [1-5]
INTEGRATION_SCORE: [1-5]"""

        messages_reduce = [
            {"role": "system", "content": system_persona},
            {"role": "user", "content": reduce_prompt}
        ]
        
        raw_judge_out = generate_llm_response(tokenizer, model, messages_reduce, max_tokens=2048)
        parsed_scores = parse_judge_output(raw_judge_out)
        evaluation_results[run_id] = parsed_scores

    # 5. Save final evaluation results
    os.makedirs(os.path.dirname(OUTPUT_EVAL_PATH), exist_ok=True)
    with open(OUTPUT_EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_results, f, indent=4)

    print(f"\nEvaluation pipeline executed successfully! Results saved to: {OUTPUT_EVAL_PATH}")

if __name__ == "__main__":
    run_evaluation_pipeline() 