import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"
import pandas as pd
import torch
import random
import re
import gc
from tqdm import tqdm
import torch.multiprocessing as mp
from transformers import AutoModelForCausalLM, AutoTokenizer

JUDGE_MODEL = "Qwen/Qwen3.6-27B"
INPUT_CSV = "test.csv"
OUTPUT_CSV = "results_for_each_model/results_evaluation_judge.csv"

BATCH_SIZE = 10
GLOBAL_SEED = 42
MODEL_NAMES = ["SFT", "ORPO_GOLD", "ORPO_MISMATCH"]
CAPS = {"Pedagogical": 15, "Grounding": 10, "Tone": 5, "Total": 30}

def build_system_prompt():
    return """You are an Expert Educational Evaluator grading 3 AI-generated feedbacks using a strict mathematical rubric with WEIGHTED criteria.

Evaluate each model by assigning a score for each of the following 3 criteria:

1. Pedagogical Specificity & Precision (1-15 points) - [CRITICAL ALIGNMENT CORE]:
   - 1-5: Generic, robotic advice, lacks specific detail.
   - 6-10: Good, but slightly vague or misses the root cause of the student's error.
   - 11-15: Pinpoints exact factual/scientific errors and offers highly actionable, precise corrections.

2. Hallucination-Free Grounding (1-10 points):
   - 1-4: Severe hallucinations (invents things the student didn't say).
   - 5-7: Minor nitpicks or slight misinterpretations of the source text.
   - 8-10: Perfectly grounded in the student's actual text.

3. Tone & Formatting (1-5 points):
   - 1-2: Confusing, rambling, or completely ignores bullet-point format.
   - 3-4: Acceptable format but slightly wordy or rigid.
   - 5: Highly concise, strict adherence to formatting, encouraging tone.

IMPORTANT: Judge ONLY the content quality. Do NOT reward a feedback merely for being longer.
A short, precise feedback must score higher than a long, vague one.

Total possible score: 30 points. Total MUST equal Pedagogical + Grounding + Tone.

CRITICAL TIE-BREAKER RULE:
If two or more models receive the exact same Total Score, you MUST break the tie by choosing the model with the highest "Pedagogical Specificity & Precision" score. If they are still tied, choose the one with the highest "Hallucination-Free Grounding" score. You CANNOT declare a tie under ANY circumstances.

MANDATORY OUTPUT FORMAT:
You must output exactly in this structure:
<reasoning>
Provide a STRICTLY CONCISE explanation (maximum 4 sentences total). DO NOT write your internal thought process or recalculations (e.g., avoid "Wait, let me look again"). Directly state the definitive flaws or strengths based on the rubric.
</reasoning>
Model A - Pedagogical: [Score], Grounding: [Score], Tone: [Score], Total: [Score]
Model B - Pedagogical: [Score], Grounding: [Score], Tone: [Score], Total: [Score]
Model C - Pedagogical: [Score], Grounding: [Score], Tone: [Score], Total: [Score]
<winner>Model [X]</winner>"""

def worker(gpu_id, df_subset, output_path):

    random.seed(GLOBAL_SEED + gpu_id)

    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    judge_model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map={"": gpu_id},
        attn_implementation="sdpa",
        local_files_only=True
    )
    judge_model.eval()

    df_subset = df_subset.copy()
    df_subset["Winner"] = ""
    df_subset["Raw_Judge_Output"] = ""
    df_subset["Extracted_Reasoning"] = ""
    df_subset["Position_Map"] = ""
    df_subset["Parse_Status"] = ""

    for m in MODEL_NAMES:
        df_subset[f"Score_Total_{m}"] = pd.NA
        df_subset[f"Score_Pedagogical_{m}"] = pd.NA
        df_subset[f"Score_Grounding_{m}"] = pd.NA
        df_subset[f"Score_Tone_{m}"] = pd.NA

    iterator = range(0, len(df_subset), BATCH_SIZE)
    if gpu_id == 0:
        iterator = tqdm(iterator, desc="Progres GPU 0")

    for i in iterator:
        batch_df = df_subset.iloc[i: i + BATCH_SIZE]
        prompts = []
        reverse_maps = []

        for _, row in batch_df.iterrows():
            candidates = {
                "SFT": str(row['SFT']),
                "ORPO_GOLD": str(row['ORPO_GOLD']),
                "ORPO_MISMATCH": str(row['ORPO_MISMATCH'])
            }
            shuffled_keys = list(candidates.keys())
            random.shuffle(shuffled_keys)

            mapping = {new: candidates[old] for new, old in zip(["Model A", "Model B", "Model C"], shuffled_keys)}
            reverse_map = {new: old for new, old in zip(["Model A", "Model B", "Model C"], shuffled_keys)}
            reverse_maps.append(reverse_map)

            system_prompt = build_system_prompt()
            user_prompt = (
                f"Original Text: {row['original_text']}\n"
                f"Student Summary: {row['student_summary']}\n\n"
                f"[Model A]:\n{mapping['Model A']}\n\n"
                f"[Model B]:\n{mapping['Model B']}\n\n"
                f"[Model C]:\n{mapping['Model C']}\n\n"
                f"Output ONLY the required lines."
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": "<reasoning>\n"}
            ]
            judge_prompt = tokenizer.apply_chat_template(messages, tokenize=False, continue_final_message=True)
            prompts.append(judge_prompt)

        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=3000
        ).to(f"cuda:{gpu_id}")

        outputs = None
        try:
            with torch.no_grad():
                outputs = judge_model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )

            input_length = inputs.input_ids.shape[1]

            for j, out in enumerate(outputs):
                idx = batch_df.index[j]
                generated_text = "<reasoning>\n" + tokenizer.decode(
                    out[input_length:], skip_special_tokens=True
                ).strip()

                df_subset.at[idx, "Raw_Judge_Output"] = generated_text
                df_subset.at[idx, "Position_Map"] = str(reverse_maps[j])

                reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', generated_text,
                                            re.IGNORECASE | re.DOTALL)
                df_subset.at[idx, "Extracted_Reasoning"] = (
                    reasoning_match.group(1).strip() if reasoning_match else "Eroare la extragerea logicii."
                )

                score_block = generated_text.split("</reasoning>")[-1] if "</reasoning>" in generated_text else generated_text

                match = re.search(r'<winner>\s*(?:Model\s+)?([A-C])\s*</winner>', score_block, re.IGNORECASE)
                if match:
                    winner = reverse_maps[j].get(f"Model {match.group(1).upper()}", "UNKNOWN")
                else:
                    winner = "TIE/UNKNOWN"
                df_subset.at[idx, "Winner"] = winner

                parse_flags = []
                for letter in ['A', 'B', 'C']:
                    line_match = re.search(
                        fr'Model {letter}\b[^\n]*?Pedagogical\D*(\d+)[^\n]*?Grounding\D*(\d+)'
                        fr'[^\n]*?Tone\D*(\d+)[^\n]*?Total\D*(\d+)',
                        score_block, re.IGNORECASE
                    )
                    actual_model_name = reverse_maps[j][f"Model {letter}"]
                    if line_match:
                        ped = int(line_match.group(1))
                        gro = int(line_match.group(2))
                        ton = int(line_match.group(3))
                        tot = int(line_match.group(4))

                        ped = min(ped, CAPS["Pedagogical"])
                        gro = min(gro, CAPS["Grounding"])
                        ton = min(ton, CAPS["Tone"])
                        recomputed = ped + gro + ton
                        if tot != recomputed:
                            parse_flags.append(f"{actual_model_name}:total_fixed({tot}->{recomputed})")
                        tot = recomputed

                        df_subset.at[idx, f"Score_Pedagogical_{actual_model_name}"] = ped
                        df_subset.at[idx, f"Score_Grounding_{actual_model_name}"] = gro
                        df_subset.at[idx, f"Score_Tone_{actual_model_name}"] = ton
                        df_subset.at[idx, f"Score_Total_{actual_model_name}"] = tot
                    else:
                        parse_flags.append(f"{actual_model_name}:NO_MATCH")

                df_subset.at[idx, "Parse_Status"] = "OK" if not parse_flags else ";".join(parse_flags)

        except RuntimeError as e:
            print(f"\n[GPU {gpu_id} error]. {e}")
            for idx in batch_df.index:
                df_subset.at[idx, "Winner"] = "ERROR"
                df_subset.at[idx, "Parse_Status"] = "CUDA_OOM"
                df_subset.at[idx, "Extracted_Reasoning"] = "CUDA OOM ERROR"

        del inputs
        if outputs is not None:
            del outputs
        gc.collect()
        torch.cuda.empty_cache()

    df_subset.to_csv(output_path, index=False)

def main():
    mp.set_start_method('spawn', force=True)
    random.seed(GLOBAL_SEED)

    df = pd.read_csv(INPUT_CSV)

    mid_idx = len(df) // 2
    df0 = df.iloc[:mid_idx].copy()
    df1 = df.iloc[mid_idx:].copy()

    file0, file1 = "temp_gpu0.csv", "temp_gpu1.csv"

    p0 = mp.Process(target=worker, args=(0, df0, file0))
    p1 = mp.Process(target=worker, args=(1, df1, file1))
    p0.start(); p1.start()
    p0.join(); p1.join()

    final_df = pd.concat([pd.read_csv(file0), pd.read_csv(file1)], ignore_index=True)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    final_df.to_csv(OUTPUT_CSV, index=False)
    for f in (file0, file1):
        if os.path.exists(f):
            os.remove(f)

if __name__ == "__main__":
    main()