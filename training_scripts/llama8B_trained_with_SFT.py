import pandas as pd
import re
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct" 
PROMPTS_FILE = "CLASSE_Corpus/prompts.csv"
FEEDBACK_FILE = "datasets/20_feedbacks_for_each_summary.csv"
OUTPUT_DIR = "models/llama-8b-finetuned-feedback"

def format_prompt(example):
    system_prompt = (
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
    
    user_prompt = (
        f"Assignment: {example['task_prompt']}\n\n"
        f"Original Text: {example['original_text']}\n\n"
        f"Student's Summary: {example['student_summary']}\n\n"
        "Please provide specific, varied feedback focusing on different aspects of the summary."
    )

    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>
{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{example['feedback']}<|eot_id|>"""
    
    return {"text": prompt}

def main():
    prompts_df = pd.read_csv(PROMPTS_FILE)
    feedbacks_df = pd.read_csv(FEEDBACK_FILE)

    df_merged = pd.merge(feedbacks_df, prompts_df, on="prompt_id")

    training_data = []
    
    for _, row in df_merged.iterrows():
        feedbacks_list = re.split(r"\[Feedback \d+\]|---", str(row["feedbacks"]))
        feedbacks_list = [fb.strip() for fb in feedbacks_list if len(fb.strip()) > 20]
        
        for fb in feedbacks_list:
            fb_clean = fb.replace("[Feedback", "").strip()
            if fb_clean.startswith("]"):
                fb_clean = fb_clean[1:].strip()
                
            training_data.append({
                "task_prompt": row["prompt_question"],
                "original_text": row["prompt_text"],
                "student_summary": row["summary"],
                "feedback": fb_clean
            })
            
    train_df = pd.DataFrame(training_data)

    if len(train_df) > 15000:
        train_df = train_df.sample(n=15000, random_state=42)

    dataset = Dataset.from_pandas(train_df)
    dataset = dataset.map(format_prompt)
    dataset = dataset.train_test_split(test_size=0.05)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        logging_steps=10,
        max_steps=1000,
        save_steps=200,
        eval_strategy="steps",
        eval_steps=100,
        bf16=True,
        optim="adamw_torch",
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        peft_config=lora_config,
        processing_class=tokenizer,
        args=training_args
    )

    trainer.train()
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()