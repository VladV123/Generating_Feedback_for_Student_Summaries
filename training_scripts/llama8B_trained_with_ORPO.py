import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel
from trl.experimental.orpo import ORPOConfig, ORPOTrainer

BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
SFT_ADAPTER_DIR = "models/llama-8b-finetuned-feedback"
# DATASET_FILE = "dataset_orpo_cleaned_GOLD.csv"
DATASET_FILE = "dataset_orpo_GOLD_with_Mismatch.csv"
# OUTPUT_DIR = "models/llama-8b-orpo-feedback-GOLD"
OUTPUT_DIR = "models/llama-8b-orpo-feedback-mismatch"

def main():
    df = pd.read_csv(DATASET_FILE)

    dataset = Dataset.from_pandas(df)
    dataset = dataset.train_test_split(test_size=0.1)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    model = PeftModel.from_pretrained(base_model, SFT_ADAPTER_DIR)
    model = model.merge_and_unload()

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.06,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    orpo_config = ORPOConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-5,
        logging_steps=10,
        num_train_epochs=2,
        save_strategy="epoch",
        eval_strategy="steps",
        eval_steps=100,
        bf16=True,
        gradient_checkpointing=True,
        optim="adamw_torch",
        beta=0.25,
    )

    trainer = ORPOTrainer(
        model=model,
        args=orpo_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        peft_config=lora_config,
        processing_class=tokenizer
    )

    trainer.train()
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()