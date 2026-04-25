import re
import ast
import torch
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset, Dataset
from huggingface_hub import login
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

#1. training

def train():
    data = load_dataset(
        "HuggingFaceTB/Countdown-Task-GOLD",
        "verified_Qwen3-4B-Instruct-2507"
    )

    student_model, student_tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/gemma-3-1b-it",
        max_seq_length=1024,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        student_model,
        r=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=64,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    def to_text(msg):
        return {
            "text": student_tokenizer.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=False
            )
        }

    dataset_prompts = [to_text(x) for x in data["train"]["messages"]]
    dataset2 = Dataset.from_list(dataset_prompts)

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset2,
        tokenizer=student_tokenizer,
        dataset_text_field="text",
        max_seq_length=1024,
        args=SFTConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=10,
            logging_steps=1,
            output_dir="outputs",
            optim="adamw_8bit",
            num_train_epochs=1,
        ),
    )
    trainer.train()

    model.save_pretrained("/kaggle/working/outputs/final_model")
    student_tokenizer.save_pretrained("/kaggle/working/outputs/final_model")

    model.push_to_hub("das152/gemma-3-1b-countdown")
    student_tokenizer.push_to_hub("das152/gemma-3-1b-countdown")


def extract_equation(text):
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return matches[-1].strip() if matches else None


def verify(nums, target, equation):
    try:
        expr = equation.split("=")[0].strip()
        result = eval(expr)
        if abs(result - target) > 1e-6:
            return False

        used = [int(float(n)) for n in re.findall(r"\d+", expr)]
        try:
            pool = list(ast.literal_eval(nums))
        except Exception:
            pool = list(nums)

        for n in used:
            if n in pool:
                pool.remove(n)
            else:
                return False
        return True
    except Exception:
        return False


def get_difficulty(nums, target):
    try:
        values = ast.literal_eval(nums)
    except Exception:
        values = nums

    n = len(values)
    if n <= 4 and target <= 100:
        return "easy"
    elif n == 5 and target <= 500:
        return "medium"
    else:
        return "hard"


def build_prompt(nums, target):
    try:
        nums_list = ast.literal_eval(nums)
    except Exception:
        nums_list = nums

    return (
        f"Using the numbers {nums_list}, create an equation that equals {target}. "
        "You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. "
        "Show your work in <think> </think> tags. "
        "And return the final equation and answer in <answer> </answer> tags, "
        "for example <answer> (1 + 2) / 3 = 1 </answer>."
    )


def solve_batch(model, tokenizer, nums, target, n_samples, batch_size=4):
    prompt = build_prompt(nums, target)
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        formatted, return_tensors="pt", truncation=True, max_length=600
    ).to("cuda")

    best_guess = None
    remaining = n_samples

    while remaining > 0:
        cur = min(batch_size, remaining)
        remaining -= cur

        input_ids = inputs["input_ids"].repeat(cur, 1)
        attention_mask = inputs["attention_mask"].repeat(cur, 1)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=512,
                temperature=0.7,
                do_sample=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

        for text in tokenizer.batch_decode(outputs, skip_special_tokens=True):
            eq = extract_equation(text)
            if eq:
                if best_guess is None:
                    best_guess = eq
                if verify(nums, target, eq):
                    return eq, True

    return best_guess or "", False



# 2. inference

def inference():
    test_df = pd.read_csv("./test_public.csv")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="das152/gemma-3-1b-countdown",
        max_seq_length=1024,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.for_inference(model)

    difficulty_map = {"easy": 3, "medium": 5, "hard": 10}
    results = []

    print("Starting inference")
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Solving"):
        difficulty = get_difficulty(row["nums"], row["target"])
        n_samples = difficulty_map[difficulty]

        equation, is_correct = solve_batch(
            model, tokenizer,
            row["nums"], row["target"],
            n_samples=n_samples,
            batch_size=8,
        )

        results.append({
            "id": row["id"],
            "equation": equation,
            "difficulty": difficulty,
            "is_correct": is_correct,
        })

    out_df = pd.DataFrame(results)
    out_df[["id", "equation"]].to_csv("predictions.csv", index=False)
    print(f"Accuracy: {out_df['is_correct'].mean():.2%}")




if __name__ == "__main__":
    train()
    inference()