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
OUTPUT_PATH = "/users/k25137230/results/convergence_result.json"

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

#Reading text file content.
def load_data_context(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as file:
        return file.read().strip()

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
    max_tokens: int = 8129,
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
    new_tokens = new_tokens[new_tokens >= 0]  # Avoid out-of-range token errors

    reply = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return reply

#The actual LLM pipeline 
def run_convergence_pipeline():
    tokenizer, model = load_model(MODEL_PATH)

    system_persona = (
        "You are an expert clinical data scientist and mixed-methods researcher. "
        "You excel at analyzing qualitative clinical interview transcripts, executing Python code to analyze "
        "quantitative longitudinal datasets, and synthesizing both data streams to evaluate patient outcomes."
    )

    master_results = {
        "Stage_1_Qualitative_Summaries": {},
        "Stage_2_Quantitative_Reasoning": "",
        "Stage_3_Quantitative_Code": "",
        "Stage_3_Terminal_Output": "",
        "Stage_3_Parsed_Scores": {},
        "Stage_4_Convergence_Results": {},
    }

    # Find transcript files
    filepaths = glob.glob(os.path.join(QUAL_DATA_DIR, "*.txt"))
    print(f"Found {len(filepaths)} qualitative exit interview transcripts.")

    # ---------------------------------------------------------
    # STAGE 1: Qualitative Extraction (Iterative per Patient)
    # ---------------------------------------------------------
    print("\n=== STAGE 1: Analyzing Qualitative Exit Interviews ===")
    target_patient_ids = []

    for filepath in filepaths:
        filename = os.path.basename(filepath)
        patient_id = os.path.splitext(filename)[0]  # Extracts PIN from filename
        target_patient_ids.append(patient_id)

        print(f"Processing Qualitative Transcript: {patient_id}...")
        transcript = load_data_context(filepath)

        messages_stage1 = [
            {"role": "system", "content": system_persona},
            {
                "role": "user",
                "content": (
                    "Please read the provided exit interview transcript for this clinical trial participant. "
                    "Based ONLY on their spoken text, assess 'how depressed are they' at the end of the trial.\n\n"
                    "Provide your assessment as a single JSON object with the following keys:\n"
                    "- 'patient_id': string matching the provided ID\n"
                    "- 'qualitative_severity': string (choose strictly one: 'Remitted', 'Mild', 'Moderate', 'Severe')\n"
                    "- 'clinical_summary': string (concise explanation under 75 words using relevant text quotes)\n\n"
                    f"Patient ID: {patient_id}\n"
                    f"Transcript:\n{transcript}\n\n"
                    "Return ONLY valid JSON."
                ),
            },
        ]

        raw_out = generate_llm_response(tokenizer, model, messages_stage1)
        json_str = extract_json(raw_out)

        try:
            parsed_qual = json.loads(json_str)
            master_results["Stage_1_Qualitative_Summaries"][patient_id] = parsed_qual
        except json.JSONDecodeError:
            print(f"WARNING: Failed to parse JSON for {patient_id}. Storing raw output.")
            master_results["Stage_1_Qualitative_Summaries"][patient_id] = {
                "raw_output": json_str
            }

    print("Stage 1 Complete.\n")

    # ---------------------------------------------------------
    # STAGE 2: Quantitative Methodology ("Think Aloud")
    # ---------------------------------------------------------
    print("=== STAGE 2: Quantitative Methodology 'Think Aloud' ===")
    messages_stage2 = [
        {"role": "system", "content": system_persona},
        {
            "role": "user",
            "content": (
                f"I have a Stata dataset containing longitudinal mental health recordings (Q-scores) loaded at {QUANT_DATA_PATH}. "
                "The variables include a patient ID column ('PIN') and weekly Q-scores ('QSscore_base_wk00', 'QSscore_wk01', ... up to 'QSscore_wk52'). "
                f"We are studying a subset of {len(target_patient_ids)} patients who completed exit interviews.\n\n"
                "Do not write any code yet. First, act as a trial statistician and 'think aloud':\n"
                "1. What summary statistic or derived metric from these longitudinal weekly Q-scores best reflects 'how depressed' a patient is by the end of the trial?\n"
                "2. Explain your statistical and clinical rationale for this choice."
            ),
        },
    ]

    reasoning_out = generate_llm_response(tokenizer, model, messages_stage2)
    master_results["Stage_2_Quantitative_Reasoning"] = reasoning_out.strip()
    print(f"LLM Statistical Plan:\n{reasoning_out.strip()}\n")

    # ---------------------------------------------------------
    # STAGE 3: Quantitative Code Execution
    # ---------------------------------------------------------
    print("=== STAGE 3: Generating & Executing Quantitative Code ===")
    messages_stage3 = messages_stage2 + [
        {"role": "assistant", "content": reasoning_out},
        {
            "role": "user",
            "content": (
                "That is a sound plan. Now, write executable Python code to compute this metric.\n"
                "Requirements:\n"
                f"1. Load the dataset from '{QUANT_DATA_PATH}' using pandas.read_stata().\n"
                f"2. Filter the dataset by looking at the column('qual_id') to include ONLY these patients: {json.dumps(target_patient_ids)}.\n"
                "3. Calculate your proposed quantitative summary metric for each patient.\n"
                "4. Format the final result as a clean JSON dictionary where keys are the 'qual_id' strings (matching the provided list of patients) and values are objects containing 'quantitative_score' and 'interpreted_severity'.\n"
                "5. Print ONLY the final valid JSON string using print(json.dumps(...)) so it can be parsed from standard output."
            ),
        },
    ]

    code_gen_out = generate_llm_response(tokenizer, model, messages_stage3)
    extracted_code = extract_python_code(code_gen_out)

    master_results["Stage_3_Quantitative_Code"] = extracted_code
    print("Executing Extracted Python Code...")

    terminal_out = execute_python_code(extracted_code)
    master_results["Stage_3_Terminal_Output"] = terminal_out
    print(f"Terminal Output captured:\n{terminal_out}\n")

    # Extract JSON output from quantitative execution
    quant_json_str = extract_json(terminal_out)
    try:
        parsed_quant = json.loads(quant_json_str)
        master_results["Stage_3_Parsed_Scores"] = parsed_quant
    except json.JSONDecodeError:
        print("WARNING: Could not parse terminal execution output directly as JSON.")
        master_results["Stage_3_Parsed_Scores"] = {"raw_output": terminal_out}

    # ---------------------------------------------------------
    # STAGE 4: Mixed-Methods Convergence Synthesis
    # ---------------------------------------------------------
    print("=== STAGE 4: Running Convergence Analysis ===")

    for patient_id in target_patient_ids:
        qual_data = master_results["Stage_1_Qualitative_Summaries"].get(patient_id, {})
        quant_data = master_results["Stage_3_Parsed_Scores"].get(patient_id, {})

        print(f"Synthesizing Convergence for Patient: {patient_id}...")

        prompt_stage4 = (
            "You are evaluating mixed-methods data convergence for a clinical trial patient.\n"
            "Below are the qualitative exit interview summary and the quantitative longitudinal Q-score metric for the same patient.\n\n"
            f"Patient ID: {patient_id}\n"
            f"Qualitative Data: {json.dumps(qual_data)}\n"
            f"Quantitative Data: {json.dumps(quant_data)}\n\n"
            "Task:\n"
            "1. Compare both data sources. Do qualitative and quantitative data reflect the same conclusion regarding 'how depressed are they'?\n"
            "2. Classify the convergence level strictly as one of: 'Full Agreement', 'Partial Agreement', or 'Discrepancy'.\n"
            "3. Write a concise rationale explaining why they agree or disagree.\n\n"
            "Return a single JSON object with keys: 'patient_id', 'convergence_category', and 'explanation'.\n"
            "Return ONLY valid JSON."
        )

        messages_stage4 = [
            {"role": "system", "content": system_persona},
            {"role": "user", "content": prompt_stage4},
        ]

        stage4_raw = generate_llm_response(tokenizer, model, messages_stage4)
        stage4_json = extract_json(stage4_raw)

        try:
            parsed_conv = json.loads(stage4_json)
            master_results["Stage_4_Convergence_Results"][patient_id] = parsed_conv
        except json.JSONDecodeError:
            master_results["Stage_4_Convergence_Results"][patient_id] = {
                "raw_output": stage4_json
            }

    print("Stage 4 Convergence Analysis Complete.\n")

    # Save outputs
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(master_results, f, indent=4)

    print(f"Pipeline executed successfully! Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_convergence_pipeline()