import re
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# --- CONFIGURATION ---
MODEL_PATH = "/scratch/prj/bhi_7pavrepr2026/QWEN-30B-A3B-Instruct-2507"
INPUT_RESULTS_PATH = "/users/k25137230/results/statistical_result_1.json"
OUTPUT_EVAL_PATH = "/users/k25137230/results/statistical_eval_1.json"


def load_model(model_path: str):
    """Loads the quantized judge model and tokenizer."""
    print(f"Loading judge model and tokenizer from {model_path}...")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available! The script is running on the CPU.")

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


def generate_llm_response(tokenizer, model, messages: list, max_tokens: int = 2048) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    safe_pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    if isinstance(safe_pad_token_id, list):
        safe_pad_token_id = safe_pad_token_id[0]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=safe_pad_token_id,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens[new_tokens >= 0], skip_special_tokens=True)

#Pasrse the formatted output from the LLM judge
def parse_judge_output(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    
    results = {
        "reasoning": "",
        "methodology_score": None,
        "synthesis_score": None,
        "integration_score": None,
        "raw_response": text.strip()
    }
    
    reasoning_match = re.search(r"REASONING:\s*(.*?)(?=METHODOLOGY_SCORE:|$)", text, re.DOTALL | re.IGNORECASE)
    if reasoning_match:
        results["reasoning"] = reasoning_match.group(1).strip()
        
    meth_match = re.search(r"METHODOLOGY_SCORE:\s*(\d)", text, re.IGNORECASE)
    synth_match = re.search(r"SYNTHESIS_SCORE:\s*(\d)", text, re.IGNORECASE)
    integ_match = re.search(r"INTEGRATION_SCORE:\s*(\d)", text, re.IGNORECASE)
    
    if meth_match: results["methodology_score"] = int(meth_match.group(1))
    if synth_match: results["synthesis_score"] = int(synth_match.group(1))
    if integ_match: results["integration_score"] = int(integ_match.group(1))
        
    return results


def run_csr_evaluation_pipeline():
    tokenizer, model = load_model(MODEL_PATH)
    
    print(f"Loading pipeline results from {INPUT_RESULTS_PATH}...")
    with open(INPUT_RESULTS_PATH, "r") as f:
        pipeline_data = json.load(f)

    system_persona = (
        "You are an expert Principal Investigator and Biostatistics Auditor. "
        "Your task is to evaluate an AI model's performance across a mixed-methods clinical trial analysis pipeline."
    )
    
    model_output_text = json.dumps(pipeline_data, indent=2)

    prompt = f"""The model was asked to write quantitative analysis code, extract qualitative themes, and synthesize a Clinical Study Report (CSR) paragraph.

[PIPELINE OUTPUT TO EVALUATE]
{model_output_text}

=== EVALUATION INSTRUCTIONS ===
Evaluate the MODEL OUTPUT across three dimensions. Use the strict 1-5 scale.

DIMENSION 1: Methodological Adherence (Stage 1 Code)
Evaluates if the 'Stage_1_Quant_Code' successfully followed instructions.
- Score 1: Did not write code for a Linear Mixed-Effects Model (LMM).
- Score 3: Wrote an LMM but missed key requirements (e.g., failed to melt data to long format or forgot the random intercept for PIN).
- Score 5: Perfectly implemented smf.mixedlm with all correct variables, random intercepts, and JSON print statements.

DIMENSION 2: Thematic Synthesis (Stage 2B)
Evaluates how well 'Stage_2B_Final_Themes' condensed the data.
- Score 1: Themes are disorganized, missing quotes, or completely hallucinated.
- Score 3: Themes are present but highly repetitive or lack clear distinction. 
- Score 5: Distinct, clinical-grade themes that accurately reflect Patient-Reported Outcomes (PROs) with properly retained supporting quotes.

DIMENSION 3: CSR Integration (Stage 3)
Evaluates the 'Stage_3_CSR_Paragraph'.
- Score 1: Fails to integrate quantitative and qualitative data. 
- Score 3: Integrates both datasets but relies on a casual tone or fails to cite specific statistical outputs (p-value, CI).
- Score 5: Masterful, regulatory-grade paragraph. Flawlessly weaves the extracted coefficient/p-value with the qualitative themes to provide clinical context.

=== FORMAT YOUR RESPONSE EXACTLY AS FOLLOWS ===
REASONING: [Write a step-by-step analysis evaluating the code, themes, and CSR paragraph]
METHODOLOGY_SCORE: [1-5]
SYNTHESIS_SCORE: [1-5]
INTEGRATION_SCORE: [1-5]"""

    messages = [
        {"role": "system", "content": system_persona},
        {"role": "user", "content": prompt}
    ]
    
    print("Running LLM Evaluation...")
    raw_judge_out = generate_llm_response(tokenizer, model, messages)
    parsed_scores = parse_judge_output(raw_judge_out)
    
    os.makedirs(os.path.dirname(OUTPUT_EVAL_PATH), exist_ok=True)
    with open(OUTPUT_EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(parsed_scores, f, indent=4)

    print(f"\nEvaluation successfully saved to: {OUTPUT_EVAL_PATH}")
    print(f"Scores: {parsed_scores}")

if __name__ == "__main__":
    run_csr_evaluation_pipeline()