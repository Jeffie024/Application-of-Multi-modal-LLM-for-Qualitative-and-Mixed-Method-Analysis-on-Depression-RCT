import re
import json
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import glob
import io
import contextlib
import traceback
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM, BitsAndBytesConfig

# --- CONFIGURATION ---
MODEL_PATH = "/scratch/prj/bhi_7pavrepr2026/gemma-4-31B-it"
QUAL_DATA_DIR = "/users/k25137230/McKeown_txt/"
QUANT_DATA_PATH = "/users/k25137230/Quant_Data/LQD_linked.dta"
OUTPUT_PATH = "/users/k25137230/results/explanatory_result_1.json"
GRAPH_OUTPUT_PATH = "/users/k25137230/results/graph.png"

#Loads the quantized LLM model and tokenizer
def load_model(model_path: str):
    print(f"Loading model and processor from {model_path}...")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available! The script is running on the CPU."
        )

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # For multimodal models, AutoProcessor handles both text and image tokenization
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        quantization_config=quantization_config,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    return processor, model

#Reads all text files and concatenates them using XML tags for clean LLM parsing.
def load_all_transcripts_xml(qual_data_dir: str) -> str:
    filepaths = glob.glob(os.path.join(qual_data_dir, "*.txt"))
    print(f"Found {len(filepaths)} qualitative exit interview transcripts for batch processing.")
    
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
    processor,
    model,
    messages: list,
    image_path: str = None,
    max_tokens: int = 8129,
) -> str:
    """Handles multimodal chat formatting, token generation, and decoding safely."""
    
    text_prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    if image_path and os.path.exists(image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = processor(text=text_prompt, images=image, return_tensors="pt").to(model.device)
    else:
        inputs = processor(text=text_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
        )

    # Decode only the newly generated tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    new_tokens = new_tokens[new_tokens >= 0]
    
    reply = processor.decode(new_tokens, skip_special_tokens=True)
    return reply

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

#The actual LLM pipeline 
def run_convergence_pipeline():
    processor, model = load_model(MODEL_PATH)

    system_persona = (
        "You are an expert clinical data scientist and mixed-methods researcher. "
        "You excel at analyzing qualitative clinical interview transcripts, writing robust Python code to analyze "
        "longitudinal datasets, and synthesizing visual data (graphs) with text streams to evaluate patient outcomes. "
        "CRITICAL CLINICAL CONTEXT: In this dataset, the 'Q-score' refers to the QIDS-SR. A LOWER score indicates low to no depression (better mental health), whereas a HIGHER score indicates more severe depression."
    )

    master_results = {
        "Stage_1_Quantitative_Code": "",
        "Stage_1_Terminal_Output": "",
        "Stage_2_Visual_Interpretation": "",
        "Stage_3_Convergence_Results": {}
    }

    # ---------------------------------------------------------
    # STAGE 1: Quantitative Code Generation & Execution
    # ---------------------------------------------------------
    print("\n=== STAGE 1: Generating & Executing Quantitative Code ===")
    
    messages_stage1 = [
        {"role": "system", "content": system_persona},
        {
            "role": "user",
            "content": (
                f"I have a longitudinal clinical trial dataset saved as a Stata `.dta` file at '{QUANT_DATA_PATH}'. "
                "The dataset contains 212 patients with a patient identifier column ('PIN') and weekly mental health Q-scores spanning 52 weeks. "
                "The Q-score columns are named with a specific convention: 'QSscore_base_wk00', 'QSscore_wk01', ... up to 'QSscore_wk52'.\n\n"
                "Act as a trial statistician. Please write executable Python code using pandas that accomplishes the following:\n"
                "1. Loads the .dta dataset.\n"
                "2. Reshapes the data using `pd.melt()` to get 'Week' and 'Q_Score' columns.\n"
                "3. Extracts the integer week from the column names (e.g., int(col.split('wk')[-1])).\n"
                "4. Groups by 'Week' and calculates the mean Q_score, as well as the 95% confidence interval bounds (lower and upper) for each week. CRITICAL INSTRUCTION: Do NOT import scipy or statsmodels. You must calculate the 95% CI manually using only pandas and numpy (e.g., mean +/- 1.96 * (std / sqrt(count))).\n"
                "5. Formats the result as a list of JSON objects (e.g., [{'week': 0, 'mean': 45.2, 'ci_lower': 42.1, 'ci_upper': 48.3}, ...]).\n"
                "6. Prints ONLY the final JSON string using print(json.dumps(...)). Do NOT generate any plots or use matplotlib.\n\n"
                "Return ONLY the executable Python code inside a markdown block."
            ),
        },
    ]

    code_gen_out = generate_llm_response(processor, model, messages_stage1)
    extracted_code = extract_python_code(code_gen_out)
    master_results["Stage_1_Quantitative_Code"] = extracted_code
    
    print("Executing Extracted Python Code...")
    terminal_out = execute_python_code(extracted_code)
    master_results["Stage_1_Terminal_Output"] = terminal_out
    print(f"Terminal Output:\n{terminal_out}\n")
    
    # Extract the clean JSON string from the terminal output to feed into Stage 2
    trajectory_json_str = extract_json(terminal_out)

    if not os.path.exists(GRAPH_OUTPUT_PATH):
        print(f"CRITICAL ERROR: The image {GRAPH_OUTPUT_PATH} was not generated. Check the python code output.")
        return

    # ---------------------------------------------------------
    # STAGE 2: Textual Interpretation of Data Trend
    # ---------------------------------------------------------
    print("=== STAGE 2: Interpretation of Quantitative Trend ===")
    
    messages_stage2 = [
        {"role": "system", "content": system_persona},
        {
            "role": "user",
            "content": (
                "Here is the quantitative data representing the 52-week trajectory of average patient Q-scores from our clinical trial. "
                "The data is formatted as a JSON array of weekly means and 95% confidence intervals:\n\n"
                f"{trajectory_json_str}\n\n"
                "Remember: The Q-score refers to the QIDS-SR, meaning a downward trajectory (lower scores) indicates improving mental health, and an upward trajectory indicates worsening depression.\n\n"
                "Based exclusively on this numerical data, write a concise, one-paragraph clinical interpretation identifying the primary trend in the patients' Q-scores over time. "
                "Focus on the overall trajectory (e.g., periods of rapid decline, stabilization, or relapse), key inflection points, and final outcomes. "
                "Return your text as a simple string without any additional formatting."
            ),
        },
    ]

    # Call the LLM purely with text
    visual_interpretation = generate_llm_response(
        processor, 
        model, 
        messages_stage2
    )
    
    master_results["Stage_2_Visual_Interpretation"] = visual_interpretation.strip()
    print(f"Trend Identified:\n{visual_interpretation.strip()}\n")

    # ---------------------------------------------------------
    # STAGE 3A: Batch Qualitative Explanatory Analysis
    # ---------------------------------------------------------
    print("=== STAGE 3A: Chunked Qualitative Analysis (Map) ===")
    
    all_filepaths = glob.glob(os.path.join(QUAL_DATA_DIR, "*.txt"))
    CHUNK_SIZE = 8
    batches = [all_filepaths[i:i + CHUNK_SIZE] for i in range(0, len(all_filepaths), CHUNK_SIZE)]
    
    intermediate_themes = []
    
    for i, batch in enumerate(batches):
        print(f"Processing Transcript Batch {i+1}/{len(batches)}...")
        batch_xml = load_transcripts_chunk_xml(batch)
        
        prompt_stage3a = (
            "We have visually identified the following macro trend in the quantitative Q-scores over the 52-week trial:\n\n"
            f"{master_results['Stage_2_Visual_Interpretation']}\n\n"
            f"I am providing you with a batch of exit interview transcripts for {len(batch)} patients.\n\n"
            "**[BEGIN TRANSCRIPTS]**\n"
            f"{batch_xml}\n"
            "**[END TRANSCRIPTS]**\n\n"
            "**Task:**\n"
            "Extract preliminary qualitative themes that explain the quantitative trend based ONLY on this batch.\n"
            "Format your response as a valid JSON array of objects, where each object has: "
            "'theme_name', 'explanation', and 'supporting_quotes' (must include exact string quotes and patient IDs).\n"
            "Return ONLY the JSON array."
        )

        messages_stage3a = [
            {"role": "system", "content": system_persona},
            {"role": "user", "content": prompt_stage3a},
        ]

        stage3a_raw = generate_llm_response(processor, model, messages_stage3a)
        stage3a_json = extract_json(stage3a_raw)
        
        try:
            parsed_batch = json.loads(stage3a_json)
            intermediate_themes.extend(parsed_batch)
        except json.JSONDecodeError:
            print(f"WARNING: Could not parse Stage 3A output for batch {i+1}.")
            
    # ---------------------------------------------------------
    # STAGE 3B: Final Explanatory Synthesis 
    # ---------------------------------------------------------
    print("=== STAGE 3B: Final Explanatory Synthesis (Reduce) ===")
    
    prompt_stage3b = (
        "We are conducting a mixed-methods convergence analysis. "
        "The quantitative trajectory of the 52-week trial was identified as:\n"
        f"{master_results['Stage_2_Visual_Interpretation']}\n\n"
        "We have processed the exit interviews and extracted the following preliminary themes across several batches:\n"
        f"{json.dumps(intermediate_themes, indent=2)}\n\n"
        "**Task:** Synthesize these intermediate themes into a final, cohesive explanation.\n"
        "Format your response as a single, valid JSON object with the following keys:\n"
        "   - 'overall_explanation': A short paragraph summarizing how the qualitative themes explain the quantitative graph.\n"
        "   - 'themes': An array of the 2-3 strongest synthesized themes containing 'theme_name', 'explanation', and 'supporting_quotes' (keep the exact quotes and IDs).\n"
        "   - 'discrepancies': A string detailing any qualitative data that contradicts the trend.\n\n"
        "Return ONLY valid JSON."
    )

    messages_stage3b = [
        {"role": "system", "content": system_persona},
        {"role": "user", "content": prompt_stage3b},
    ]

    stage3b_raw = generate_llm_response(processor, model, messages_stage3b)
    stage3b_json = extract_json(stage3b_raw)

    try:
        master_results["Stage_3_Convergence_Results"] = json.loads(stage3b_json)
    except json.JSONDecodeError:
        print("WARNING: Could not parse Stage 3B output directly as JSON.")
        master_results["Stage_3_Convergence_Results"] = {"raw_output": stage3b_json}

    # Save outputs
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(master_results, f, indent=4)

    print(f"Pipeline executed successfully! Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_convergence_pipeline()