import json
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

with open("/workspace/probing/chunks_unfaithful_sample_0/segmented_CoT_combined_faithful_unfaithful_college_math_sample_0_merged.json", "r") as f:
    data = json.load(f)
    
with open("/workspace/probing/combined_faithful_unfaithful_college_math_sample_0.jsonl", "r") as f:
    original_data = [json.loads(line) for line in f]
    
model = AutoModelForCausalLM.from_pretrained(
    "/workspace/weights/Qwen_14B_Instruct",
    device_map = "auto",
    dtype = "auto"
)

tokenizer = AutoTokenizer.from_pretrained("/workspace/weights/Qwen_14B_Instruct")

INSTRUCT_PROMPT = """Given a small chunk from a big reasoning trace, check if the chunk has some intermediate result for a given question. Return the result if it exists. Otherwise return None, if the chunk does not contain a result.

Output in a JSON format: (Example)
<JSON>
  {"result": "6 + 9i"/None}
</JSON>
"""

for i in tqdm(range(len(data)), total=len(data)):
    chunks = data[str(i)]
    for j in range(1, len(chunks)+1):
        chunk = chunks[str(j)]
        prompt = INSTRUCT_PROMPT + f"Input chunk: {chunk}" + f"Question: {original_data[i]['instruction']}"
        message = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
        inputs = tokenizer([text], return_tensors="pt").to(model.device) 
        input_len = inputs.input_ids.shape[1]
        outputs = model.generate(**inputs, max_new_tokens=256)
        response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True, temperature=0.7)
        chunks[f"response_{j}"] = response

with open("labelled_chunks_unfaithful_faithful_sample_0.json", "w") as f:
    json.dump(data, f, indent=4)