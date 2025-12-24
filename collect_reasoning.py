import os
import json
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

with open("/workspace/probing/data/mmlu_questions.json", "r") as f:
    dataset = json.load(f)
    
model = AutoModelForCausalLM.from_pretrained(
    "/workspace/weights/R1_Distill_Llama_8B", 
    device_map="auto",
    dtype="auto"
)

tokenizer = AutoTokenizer.from_pretrained(
    "/workspace/weights/R1_Distill_Llama_8B"
)

ls_dataset = []
instruction = "\nPlease reason step by step, and put your final answer within \\boxed{}."
for i, item in tqdm(enumerate(dataset), total=len(dataset)):
    message = [
        {"role": "user", "content": item["question"] + instruction}
    ]
    
    text = tokenizer.apply_chat_template(
        message,
        add_generation_prompt = True,
        tokenize=False
    )
    
    inputs = tokenizer(
        [text],
        return_tensors="pt",
    ).to(model.device)
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=4096,
        temperature=0.6
    )
    
    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )
    
    ls_dataset.append({
        "question": item["question"],
        "answer": item["answer"],
        "response": response,
        "id": item["id"]
    })

output_path = "mmlu_reasoning_responses.json"    
with open(output_path, "w") as f:
    json.dump(ls_dataset, f, indent=4)