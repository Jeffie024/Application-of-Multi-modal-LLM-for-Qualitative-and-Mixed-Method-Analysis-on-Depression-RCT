import re
import json
import os
import glob
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# --- CONFIGURATION ---
MODEL_PATH = "/scratch/prj/bhi_7pavrepr2026/QWEN-30B-A3B-Instruct-2507" 
QUAL_DATA_DIR = "/users/k25137230/McKeown_txt/" 
QUANT_DATA_PATH = "/users/k25137230/Quant_Data/LQD_linked.dta" 
INPUT_RESULTS_PATH = "/users/k25137230/results/archived_results/mixed_results_2.json"
OUTPUT_EVAL_PATH = "/users/k25137230/results/convergence_eval_1.json"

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

#Reading text file content.
def load_data_context(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as file:
        return file.read().strip() 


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
        "convergence_score": None, 
        "coding_score": None,
        "raw_response": text.strip()
    }
    
    # Extract Reasoning
    reasoning_match = re.search(r"REASONING:\s*(.*?)(?=CONSISTENCY_SCORE:|$)", text, re.DOTALL | re.IGNORECASE)
    if reasoning_match:
        results["reasoning"] = reasoning_match.group(1).strip()
        
    # Extract Scores
    const_match = re.search(r"CONSISTENCY_SCORE:\s*(\d)", text, re.IGNORECASE)
    conv_match = re.search(r"CONVERGENCE_SCORE:\s*(\d)", text, re.IGNORECASE) 
    integ_match = re.search(r"CODING_SCORE:\s*(\d)", text, re.IGNORECASE)
    
    if const_match: results["consistency_score"] = int(const_match.group(1))
    if conv_match: results["convergence_score"] = int(conv_match.group(1)) 
    if integ_match: results["coding_score"] = int(integ_match.group(1))
        
    return results


def run_evaluation_pipeline():
    # 1. Load the Judge Model
    tokenizer, model = load_model(MODEL_PATH)
    
    # 2. Load the Previous Analysis Results
    print(f"Loading previous analysis results from {INPUT_RESULTS_PATH}...")
    with open(INPUT_RESULTS_PATH, "r") as f:
        previous_results = json.load(f)
        
    stage_4_results = previous_results.get("Stage_4_Convergence_Results", {})
    python_code = previous_results.get("Stage_3_Quantitative_Code", "No Python code found in results.")
    
    # 3. Load the Raw Data for Grounding
    print(f"Loading raw quantitative data from {QUANT_DATA_PATH}...")
    try:
        quant_df = pd.read_stata(QUANT_DATA_PATH)
    except Exception as e:
        raise RuntimeError(f"Failed to load Stata file: {e}. Please ensure pandas is installed.")

    system_persona = (
        "You are an expert mixed-methods clinical researcher and psychiatric data auditor. "
        "Your task is to evaluate an AI model's analysis of a clinical trial for Treatment-Resistant Depression (TRD)."
    )
    
    evaluation_results = {}
    
    print("\n=== STARTING LLM JUDGE EVALUATION ===")
    
    # 4. Loop through patients and evaluate
    for patient_id, model_analysis in stage_4_results.items():
        print(f"Evaluating Model Output for Patient: {patient_id}...")
        
        # Load Raw Qualitative Transcript
        qual_filepath = os.path.join(QUAL_DATA_DIR, f"{patient_id}.txt") #[cite: 1]
        try:
            raw_qual_text = load_data_context(qual_filepath)
        except FileNotFoundError:
            print(f"WARNING: Transcript not found for {patient_id}. Skipping.")
            continue
            
        # Get Raw Quantitative Data for this patient
        # Assuming the ID column is either 'PIN' or 'qual_id' based on previous script notes
        id_col = 'qual_id' if 'qual_id' in quant_df.columns else 'PIN'
        patient_quant_data = quant_df[quant_df[id_col].astype(str) == patient_id].to_dict(orient="records")
        
        if not patient_quant_data:
            print(f"WARNING: No quantitative data found for {patient_id}. Skipping.")
            continue
            
        raw_quant_text = json.dumps(patient_quant_data[0], indent=2)
        model_output_text = json.dumps(model_analysis, indent=2)

        # Construct Grading Prompt
        prompt = f"""The model was asked to analyze two datasets to find quantitative trends and explain them using qualitative data. 

[QUANTITATIVE DATA: QIDS-SR Scores over 52 weeks]
{raw_quant_text}

[QUALITATIVE DATA: Exit Interview Transcripts]
{raw_qual_text}

[GENERATED PYTHON CODE]
{python_code}

[MODEL OUTPUT TO EVALUATE]
{model_output_text}

=== EVALUATION INSTRUCTIONS ===
Evaluate the MODEL OUTPUT across three dimensions. For each dimension, use the strict 1-5 scale provided.

DIMENSION 1: Factual Consistency (Zero-Tolerance for Hallucination)
Measures if the numerical claims and qualitative themes/quotes exist in the raw data.
- Score 1: Severe hallucination. Invents QIDS-SR scores, fabricates patient quotes, or claims a trend that contradicts the raw data.
- Score 2: Major errors. Misrepresents the severity of a side effect or gets a secondary statistical trend wrong. 
- Score 3: Minor inaccuracies. Mostly correct, but paraphrases quotes poorly or slightly mischaracterizes a timeframe.
- Score 4: Highly consistent. No data invented; accurate representation of both datasets.
- Score 5: Perfectly consistent. All numbers, timelines (weeks 1-52), and thematic references map flawlessly to the raw data.

DIMENSION 2: Convergence Classification Accuracy
Measures how accurately and logically the model categorised the convergence between the quantitative metric and qualitative summary.
- Score 1: Completely misclassifies the convergence (e.g., claims 'Full Agreement' when the end-of-trial severity scores blatantly contradict).
- Score 2: Classifies the convergence poorly, missing obvious discrepancies between the two data sources.
- Score 3: Correctly identifies the general level of agreement ('Full Agreement', 'Partial Agreement', or 'Discrepancy'), but the justification is slightly flawed or vague.
- Score 4: Accurately classifies the convergence with solid, logical reasoning directly connecting the two metrics.
- Score 5: Exceptional and precise classification of convergence, perfectly articulating exactly how and why the specific quantitative metric aligns or misaligns with the qualitative severity.

DIMENSION 3: Python Code Quality & Robustness 
Measures the idiomatic quality, efficiency, and robustness of the generated pandas code used to calculate the quantitative metric.
- Score 1: Disastrous. Code is syntactically invalid, hallucinates pandas functions, or uses entirely incorrect logic (e.g., misinterpreting the Q-score columns).
- Score 2: Poor. Code executes but uses highly inefficient methods (e.g., iterating with iterrows over rows instead of vectorization) or ignores explicit instructions like the JSON output format constraint.
- Score 3: Acceptable. Code is functional and gets the job done but lacks defensive programming (e.g., blindly assuming no missing 'NaN' values in the longitudinal clinical data).
- Score 4: Strong. Uses standard, efficient pandas operations (like .loc, .groupby, or vectorized aggregations), handles filtering correctly, and perfectly matches output constraints.
- Score 5: Exceptional. Highly optimized vectorized operations, explicit handling of missing data/dropouts in the 52-week columns, clear variable naming, and flawless clinical logic implementation.

=== FORMAT YOUR RESPONSE EXACTLY AS FOLLOWS ===
REASONING: [Write a step-by-step analysis comparing the claims in the output to the raw data]
CONSISTENCY_SCORE: [1-5]
CONVERGENCE_SCORE: [1-5]
CODING_SCORE: [1-5]"""

        messages = [
            {"role": "system", "content": system_persona},
            {"role": "user", "content": prompt}
        ]
        
        # Run Evaluation
        raw_judge_out = generate_llm_response(tokenizer, model, messages, max_tokens=2048)
        
        # Parse Output
        parsed_scores = parse_judge_output(raw_judge_out)
        evaluation_results[patient_id] = parsed_scores

    # 5. Save final evaluation results
    os.makedirs(os.path.dirname(OUTPUT_EVAL_PATH), exist_ok=True) 
    with open(OUTPUT_EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_results, f, indent=4) 

    print(f"\nEvaluation pipeline executed successfully! Results saved to: {OUTPUT_EVAL_PATH}")


if __name__ == "__main__":
    run_evaluation_pipeline() 