from openai import OpenAI
import time 


client = OpenAI(
    base_url= "http://127.0.0.1:8080/",
    api_key="sk-no-key-required"
)

start_time = time.time()
first_token = None
ttft = None
token_count = 0

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M",
    messages=[
        {"role":"system", "content": "you are a helpful teacher"},
        {"role":"user", "content": "explain ttft"}
    ],
    stream=True 
)

for chunk in response: 
    if chunk.choices[0].delta.content: 
        if first_token is None: 
            first_token = time.time()
        token_count += 1 
        print(chunk.choices[0].delta.content, end="", flush=True)

end_time = time.time()
ttft = first_token - start_time
generation_time = end_time - first_token
tokens_per_sec = (token_count -1) / generation_time if generation_time > 0 else 0 
total_time = end_time - start_time

print("TTFT:", ttft, "Total time:", total_time, "Tokens per sec:", tokens_per_sec)

