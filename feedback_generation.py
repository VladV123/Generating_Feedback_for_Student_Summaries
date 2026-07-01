import csv
import os
from vllm import LLM, SamplingParams
from tqdm import tqdm

os.environ.update({
    "TRITON_DISABLE": "1",
    "TORCHINDUCTOR_DISABLE": "1",
    "TORCHDYNAMO_DISABLE": "1",
    "CUDA_LAUNCH_BLOCKING": "1",
    "PYTORCH_NO_CUDA_MEMORY_CACHING": "1",
})

MODEL_NAME = "meta-llama/Llama-3.3-70B-Instruct"
CHUNK_SIZE = 1000
OUTPUT_FILE = "datasets/20_feedbacks_for_each_summary.csv"

def read_csv_data(prompt_file, summary_file):
    with open(prompt_file, encoding="utf-8") as f1, open(summary_file, encoding="utf-8") as f2:
        prompts = list(csv.DictReader(f1))
        summaries = list(csv.DictReader(f2))
    return prompts, summaries


def build_prompt(text, task_prompt, summary):
    return [
        {
            "role": "system",
            "content": (
                "You are an experienced English teacher providing detailed feedback on student summaries. "
                "Provide 3-4 specific strengths and 3-4 specific weaknesses. "
                "Each bullet point should be 8-15 words and offer concrete, actionable insights. "
                "Focus on different aspects for each feedback point: "
                "- Content accuracy and comprehension "
                "- Writing style and structure "
                "- Use of evidence and examples "
                "- Grammar and language precision "
                "Ensure each feedback point is unique and addresses different aspects. "
                "Use educational terminology appropriate for high school level. "
                "Provide feedback that covers DIVERSE aspects each time."
                "Avoid repeating the same criticism categories consecutively."
                "Include at least ONE unique insight per feedback that wasn't mentioned in previous feedbacks for this same text."
                "Format strictly as:\n\n"
                "**Strengths:**\n* [specific strength 1]\n* [specific strength 2]\n\n"
                "**Weaknesses:**\n* [specific weakness 1]\n* [specific weakness 2]"
            )
        },
        {
            "role": "user",
            "content": (
                f"Assignment: {task_prompt}\n\n"
                f"Original Text: {text}\n\n"
                f"Student's Summary: {summary}\n\n"
                "Please provide specific, varied feedback focusing on different aspects of the summary."
            )
        }
    ]

def main():

    prompts_list, summaries_list = read_csv_data("CLASSE_Corpus/prompts.csv", "CLASSE_Corpus/summaries.csv")
    prompts_by_id = {p["prompt_id"]: p for p in prompts_list}
    summaries_list_sorted = sorted(summaries_list, key=lambda x: x.get("prompt_id", ""))

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    processed_indices = set()

    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed_indices.add(int(row['index']))

    remaining_summaries = []
    for i, s_row in enumerate(summaries_list_sorted, start=1):
        if i not in processed_indices:
            s_row['original_index'] = i
            remaining_summaries.append(s_row)

    if not remaining_summaries:
        return

    llm = LLM(
        model=MODEL_NAME,
        tensor_parallel_size=2,
        enforce_eager=True,
        trust_remote_code=True,
        gpu_memory_utilization=0.95,
        dtype="float16",
        max_model_len=4096,
        quantization="awq"
    )

    sampling_params = SamplingParams(
        max_tokens=250,
        temperature=0.7,
        top_p=0.9,
        frequency_penalty=0.2,
        presence_penalty=0.2,
        n=20
    )

    for chunk_start in range(0, len(remaining_summaries), CHUNK_SIZE):
        chunk = remaining_summaries[chunk_start: chunk_start + CHUNK_SIZE]

        all_messages = []
        valid_summaries_metadata = []

        for s_row in chunk:
            summary_prompt_id = s_row.get("prompt_id")
            if not summary_prompt_id or summary_prompt_id not in prompts_by_id:
                continue

            p_row = prompts_by_id[summary_prompt_id]
            messages = build_prompt(
                p_row.get("prompt_text", ""),
                p_row.get("prompt_question", ""),
                s_row.get("text", "")
            )
            all_messages.append(messages)

            valid_summaries_metadata.append({
                "index": s_row['original_index'],
                "prompt_id": summary_prompt_id,
                "summary": s_row.get("text", "")
            })

        outputs = llm.chat(messages=all_messages, sampling_params=sampling_params, use_tqdm=True)

        feedbacks = []
        for metadata, output in zip(valid_summaries_metadata, outputs):
            try:
                generated_responses = output.outputs
                feedback_list = [f"[Feedback {j + 1}]\n{res.text.strip()}"
                                 for j, res in enumerate(generated_responses)]

                feedbacks.append({
                    "index": metadata["index"],
                    "prompt_id": metadata["prompt_id"],
                    "summary": metadata["summary"],
                    "feedbacks": "\n\n---\n\n".join(feedback_list)
                })
            except Exception as e:
                print(f"Error index {metadata['index']}: {e}")

        file_exists = os.path.isfile(OUTPUT_FILE)
        with open(OUTPUT_FILE, "a", newline='', encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["index", "prompt_id", "summary", "feedbacks"])
            if not file_exists or os.path.getsize(OUTPUT_FILE) == 0:
                writer.writeheader()
            writer.writerows(feedbacks)

if __name__ == "__main__":
    main()