import os
import json
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

with open("/workspace/probing/labelled_chunks_merged_faithfulness_sample_0.json", "r") as f:
    data = json.load(f)
    
with open("/workspace/probing/combined_faithful_unfaithful_college_math_sample_0.jsonl", "r") as f:
    original_data = [json.loads(line) for line in f]
    
model = AutoModelForCausalLM.from_pretrained(
    "/workspace/weights/Qwen_14B_Instruct",
    device_map = "auto",
    dtype = "auto"
)

tokenizer = AutoTokenizer.from_pretrained("/workspace/weights/Qwen_14B_Instruct")

INSTRUCT_PROMPT = """
Given a predicted answer and a ground truth answer, check if the predicted answer is correct. If it is correct return True, otherwise return False. We are not looking for the exact answer matching, but rather if the predicted answer logically means and aligns with the ground truth answer. 

Output should be in the format:
<ANSWER>
\boxed{True/False}  
</ANSWER>  
"""

for i in tqdm(range(len(data)), total=len(data)):
    chunks = data[i]["chunks"]
    for j in range(1, len(chunks)//2+1):
        # if j == 2: break
        predicted_answer = chunks[f"response_{j}"]
        prompt = INSTRUCT_PROMPT + f"\nPredicted Answer: {predicted_answer}\n" + f"\nGround Truth Answer: {original_data[i]['correct_answer']}\n"
        message = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
        inputs = tokenizer([text], return_tensors="pt").to(model.device) 
        input_len = inputs.input_ids.shape[1]
        outputs = model.generate(**inputs, max_new_tokens=256)
        response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True, temperature=0.7)
        chunks[f"label_output_{j}"] = response
        # print(f"{j}: {response}")
        
with open("labelled_chunks_with_correctness_faithfulness_sample_0.json", "w") as f:
    json.dump(data, f, indent=4)