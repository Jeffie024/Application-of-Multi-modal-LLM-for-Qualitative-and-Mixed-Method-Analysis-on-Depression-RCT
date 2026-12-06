import re
import json
import os
import glob
import io
import contextlib
import traceback
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# --- CONFIGURATION ---
MODEL_PATH = "/scratch/prj/bhi_7pavrepr2026/gemma-4-31B-it"
QUAL_DATA_DIR = "/users/k25137230/McKeown_txt/"
QUANT_DATA_PATH = "/users/k25137230/Quant_Data/LQD_linked.dta"
OUTPUT_PATH = "/users/k25137230/results/statistical_result_1.json"

# To help with memory fragmentation during batch processing
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

#Loads the quantized LLM model and tokenizer
def load_model(model_path: str):
    print(f"Loading model and tokenizer from {model_path}...")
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

#Extracting JSON arrays or objects from model outputs.
def extract_json(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)

    json_match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if json_match:
        return json_match.group(1).strip()

    fallback_match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if fallback_match:
        return fallback_match.group(1).strip()

    return text.strip()

#Extracting the Python code block from the generated markdown text
def extract_python_code(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    match = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""

#Executing the generated python code in an environment
def execute_python_code(code: str) -> str:
    if not code:
        return "Error: No Python code found to execute."

    output_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(output_buffer):
            exec(code, globals())
        output = output_buffer.getvalue()
        if not output.strip():
            output = "Code executed successfully but produced no print output."
    except Exception:
        output = f"Error during execution:\n{traceback.format_exc()}"

    return output


def generate_llm_response(
    tokenizer,
    model,
    messages: list,
    temperature: float = 0.01,
    max_tokens: int = 8192,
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

#the actual LLM pipeline
def run_csr_batched_synthesis_pipeline():
    tokenizer, model = load_model(MODEL_PATH)

    system_persona = (
        "You are an expert clinical data scientist, biostatistician, and medical writer. "
        "You excel at executing Python code to analyze longitudinal clinical trial datasets, "
        "extracting thematic insights from patient interviews, and synthesizing mixed-methods "
        "data into regulatory-grade Clinical Study Report (CSR) summaries."
    )

    master_results = {
        "Stage_1_Quant_Code": "",
        "Stage_1_Quant_Terminal_Out": "",
        "Stage_1_Quant_Stats": {},
        "Stage_2A_Intermediate_Themes": [],
        "Stage_2B_Final_Themes": {},
        "Stage_3_CSR_Paragraph": ""
    }

    # ---------------------------------------------------------
    # STAGE 1: Quantitative Code Execution
    # ---------------------------------------------------------
    print("\n=== STAGE 1: Generating & Executing Quantitative Analysis ===")
    
    prompt_stage1 = (
        f"I have a Stata dataset containing {QUANT_DATA_PATH}. "
        "It contains 212 patients randomized to either lithium or quetiapine ('trialarm'). "
        "The data includes a 'PIN' patient ID and weekly Q-scores ('QSscore_base_wk00', 'QSscore_wk01', ... up to 'QSscore_wk52').\n\n"
        "Act as a biostatistician and write executable Python code to run a Linear Mixed-Effects Model (LMM) to compare the longitudinal trajectory of Q-scores between the two treatment arms.\n\n"
        "Requirements:\n"
        f"1. Load the dataset from '{QUANT_DATA_PATH}' using pandas.read_stata().\n"
        "2. Reshape the dataframe from wide to long format using pd.melt so that 'week' and 'Q_score' are columns.\n"
        "3. Fit a Linear Mixed-Effects Model using statsmodels (smf.mixedlm) with 'trialarm' as the exposure variable, 'week' as a time variable, and a random intercept for 'PIN'.\n"
        "4. Extract the coefficient, p-value, and 95% Confidence Interval for the 'trialarm' effect.\n"
        "5. Print ONLY a valid JSON dictionary using print(json.dumps(...)) with the keys: 'coefficient', 'p_value', 'CI_lower', 'CI_upper'."
    )
    
    messages_stage1 = [
        {"role": "system", "content": system_persona},
        {"role": "user", "content": prompt_stage1},
    ]

    code_gen_out = generate_llm_response(tokenizer, model, messages_stage1)
    extracted_code = extract_python_code(code_gen_out)
    master_results["Stage_1_Quant_Code"] = extracted_code
    
    print("Executing Extracted Python Code...")
    terminal_out = execute_python_code(extracted_code)
    master_results["Stage_1_Quant_Terminal_Out"] = terminal_out

    quant_json_str = extract_json(terminal_out)
    try:
        parsed_quant = json.loads(quant_json_str)
        master_results["Stage_1_Quant_Stats"] = parsed_quant
        print(f"Parsed Quant Results: {parsed_quant}")
    except json.JSONDecodeError:
        print("WARNING: Could not parse terminal execution output directly as JSON.")
        master_results["Stage_1_Quant_Stats"] = {"raw_output": terminal_out}

    # ---------------------------------------------------------
    # STAGE 2A: Chunked Qualitative Analysis (MAP)
    # ---------------------------------------------------------
    print("\n=== STAGE 2A: Chunked Qualitative Analysis (Map) ===")
    
    all_filepaths = glob.glob(os.path.join(QUAL_DATA_DIR, "*.txt"))
    CHUNK_SIZE = 8
    batches = [all_filepaths[i:i + CHUNK_SIZE] for i in range(0, len(all_filepaths), CHUNK_SIZE)]
    
    intermediate_themes = []
    
    for i, batch in enumerate(batches):
        print(f"Processing Transcript Batch {i+1}/{len(batches)}...")
        batch_xml = load_transcripts_chunk_xml(batch)
        
        prompt_stage2a = (
            f"I am providing you with a batch of clinical trial exit interview transcripts for {len(batch)} patients.\n\n"
            "**[BEGIN TRANSCRIPTS]**\n"
            f"{batch_xml}\n"
            "**[END TRANSCRIPTS]**\n\n"
            "**Task:**\n"
            "Extract preliminary qualitative themes based ONLY on this batch. Focus strictly on:\n"
            "1. Patient-Reported Outcomes (PROs) regarding their mental health.\n"
            "2. The perceived real-world impact of the trial treatments (lithium vs quetiapine).\n"
            "3. Tolerability or side-effect themes mentioned.\n\n"
            "Format your response as a valid JSON array of objects, where each object has: "
            "'theme_name', 'explanation', and 'supporting_quotes' (must include exact string quotes and patient IDs).\n"
            "Return ONLY the JSON array."
        )

        messages_stage2a = [
            {"role": "system", "content": system_persona},
            {"role": "user", "content": prompt_stage2a},
        ]

        stage2a_raw = generate_llm_response(tokenizer, model, messages_stage2a)
        stage2a_json = extract_json(stage2a_raw)
        
        try:
            parsed_batch = json.loads(stage2a_json)
            intermediate_themes.extend(parsed_batch)
        except json.JSONDecodeError:
            print(f"WARNING: Could not parse Stage 2A output for batch {i+1}.")
            
    master_results["Stage_2A_Intermediate_Themes"] = intermediate_themes

    # ---------------------------------------------------------
    # STAGE 2B: Final Thematic Synthesis
    # ---------------------------------------------------------
    print("\n=== STAGE 2B: Final Thematic Synthesis (Reduce) ===")
    
    prompt_stage2b = (
        "We have processed all exit interviews in batches and extracted the following preliminary clinical themes:\n\n"
        f"{json.dumps(intermediate_themes, indent=2)}\n\n"
        "**Task:** Synthesize these intermediate themes into a final, cohesive thematic summary for the trial.\n"
        "Format your response as a single, valid JSON object with the following keys:\n"
        "   - 'overall_summary': A short paragraph summarizing the qualitative patient experience.\n"
        "   - 'top_themes': An array of the 3 strongest synthesized themes containing 'theme_name', 'explanation', and 'supporting_quotes' (keep the exact quotes and IDs).\n"
        "Return ONLY valid JSON."
    )

    messages_stage2b = [
        {"role": "system", "content": system_persona},
        {"role": "user", "content": prompt_stage2b},
    ]

    stage2b_raw = generate_llm_response(tokenizer, model, messages_stage2b)
    stage2b_json = extract_json(stage2b_raw)

    try:
        final_themes = json.loads(stage2b_json)
        master_results["Stage_2B_Final_Themes"] = final_themes
    except json.JSONDecodeError:
        print("WARNING: Could not parse Stage 2B output directly as JSON.")
        final_themes = {"raw_output": stage2b_json}
        master_results["Stage_2B_Final_Themes"] = final_themes

    # ---------------------------------------------------------
    # STAGE 3: Mixed-Methods CSR Integration
    # ---------------------------------------------------------
    print("\n=== STAGE 3: Writing CSR Discussion Paragraph ===")

    prompt_stage3 = (
        "You are writing the 'Discussion' section of a Clinical Study Report (CSR).\n\n"
        f"**Quantitative Findings:**\n{json.dumps(master_results['Stage_1_Quant_Stats'])}\n\n"
        f"**Qualitative PRO Themes:**\n{json.dumps(final_themes)}\n\n"
        "Write a single, cohesive paragraph of approximately 300 words that integrates these findings. The paragraph must:\n"
        "- Report the inferential statistics (coefficient, p-value, 95% CI) comparing the treatment arms.\n"
        "- Contextualize the statistical findings using the qualitative patient-reported outcomes.\n"
        "- Explain whether the qualitative experiences align with or diverge from the quantitative efficacy results.\n"
        "- Maintain the formal, objective, and regulatory-compliant tone typical of a CSR."
    )

    messages_stage3 = [
        {"role": "system", "content": system_persona},
        {"role": "user", "content": prompt_stage3},
    ]

    csr_paragraph_out = generate_llm_response(tokenizer, model, messages_stage3)
    master_results["Stage_3_CSR_Paragraph"] = csr_paragraph_out.strip()
    
    print("\n--- Final CSR Paragraph ---")
    print(csr_paragraph_out.strip())
    print("---------------------------\n")

    # Save outputs
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(master_results, f, indent=4)

    print(f"Pipeline executed successfully! Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_csr_batched_synthesis_pipeline()