import asyncio
from openai import AsyncOpenAI 
import time 
import numpy as np
import csv
from collections import defaultdict
import random
import argparse


concurrency = [1,2,4,8, 16, 32, 64, 128]
start_end_times = defaultdict(dict)

OpenAIClient = AsyncOpenAI(
    base_url= "http://127.0.0.1:8000/v1",
    api_key="sk-no-key-required"
)

def long_in_prompt(req_id, n_lines=50):
    rng = random.Random(req_id)  # reproducible, but different for each request
    lines = [f"Request batch {req_id}. Server log follows."]
    for i in range(n_lines):
        lines.append(
            f"2026-10-31 14:{rng.randint(0,59):02d}:{rng.randint(0,59):02d} "
            f"req={rng.randint(1000,9999)} route=/v1/{rng.choice(['chat','embed','search'])} "
            f"status={rng.choice([200,200,200,429,500])} "
            f"latency_ms={rng.randint(40,2500)} tokens={rng.randint(20,800)}"
        )
    lines.append("Which request had the highest latency, and what was its status? Answer in one sentence.")
    return "\n".join(lines)

def short_in_prompt(req_id):
    rng = random.Random(req_id)
    topic = rng.choice([
        "how a hash map handles collisions",
        "how TCP guarantees reliable delivery",
        "how a database index speeds up queries",
        "how garbage collection works in Java",
        "how HTTPS establishes a secure connection",
    ])
    return f"Request {req_id}. Write a detailed, step-by-step explanation of {topic}."


async def callRequest(client, id, sem, curr_concurrency, model_name, special_prompt = "control"):
    async with sem: 
        try: 
            start_time = time.perf_counter()
            first_token = None
            prompt_tokens = None 
            completion_tokens = None 
            ttft = None
            token_count = 0

            response = None 

            if special_prompt == "control":
                response = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role":"system", "content": "you are a helpful teacher"},
                    {"role":"user", "content": "explain time to first token"}
                ],
                stream=True,
                max_tokens=200,
                extra_body={"ignore_eos": True}, 
                stream_options={"include_usage": True}
                )
            elif special_prompt == "short_in": 
                response = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role":"system", "content": "you are a helpful teacher"},
                    {"role":"user", "content": short_in_prompt(id)}
                ],
                stream=True,
                max_tokens=500,
                extra_body={"ignore_eos": True},
                stream_options={"include_usage": True} 
                )
            elif special_prompt == "long_in":
                response = await client.chat.completions.create(
                    model= model_name,
                    messages=[
                        {"role":"system", "content": "you are an analyst"},
                        {"role":"user", "content": long_in_prompt(id)}
                    ],
                    stream=True,
                    max_tokens=50,
                    extra_body={"ignore_eos": True}, 
                    stream_options={"include_usage": True}
                    )

            async for chunk in response: 
                if len(chunk.choices) >0 and chunk.choices[0].delta.content: 
                    if first_token is None: 
                        first_token = time.perf_counter()
                    token_count += 1 
                
                if chunk.usage is not None:
                    prompt_tokens = chunk.usage.prompt_tokens
                    completion_tokens = chunk.usage.completion_tokens 

            end_time = time.perf_counter()
            ttft = first_token - start_time
            generation_time = end_time - first_token
            tokens_per_sec = (token_count -1) / generation_time if generation_time > 0 else 0 
            total_time = end_time - start_time
            return{"id": id, "TTFT": ttft, "total_time": total_time, "tokens_per_sec": tokens_per_sec, "token_count": token_count, "concurrency": curr_concurrency, "workload": special_prompt, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
        except Exception as e: 
            print('error,', e)
            return {"error": e, "id": id}

async def main(prompt_mode, model_name): 
    total_resp = []
    async with OpenAIClient as client:
        await client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=5,
        )

        for curr_concurrency in concurrency: 
            N = max(32, 4 * curr_concurrency)
            start_end_times[curr_concurrency]["start"] = time.perf_counter()
            sem = asyncio.Semaphore(curr_concurrency)
            tasks = [callRequest(client, id, sem, curr_concurrency, model_name, special_prompt=prompt_mode) for id in range(N)]
            resp = await asyncio.gather(*tasks)
            total_resp.append(resp)
            start_end_times[curr_concurrency]["end"] = time.perf_counter()

    return total_resp

if __name__ == "__main__": 
    parser = argparse.ArgumentParser(description="model name parser")
    parser.add_argument("prompt_mode", help="input/output request mode",choices=["control", "short_in", "long_in"])
    parser.add_argument("model_name", help="Model name on vLLM")
    args = parser.parse_args()
    prompt_mode = args.prompt_mode
    model_name = args.model_name

    start_time = time.perf_counter()
    res = asyncio.run(main(prompt_mode, model_name))
    end_time = time.perf_counter()

    successes = []
    for sub_res in res: 
        success = [item for item in sub_res if "error" not in item]
        successes.append(success) 
    fieldnames = ["id", "TTFT", "total_time", "tokens_per_sec", "token_count", "concurrency", "workload", "prompt_tokens", "completion_tokens"]

    with open(f"{model_name}_{prompt_mode}.csv", mode="w",newline="", encoding="utf-8") as file: 
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for sub_row in successes:
            writer.writerows(sub_row)

    for sub_success in successes:
        ttfts = [item["TTFT"] for item in sub_success]
        e2e_times = [item["total_time"] for item in sub_success]
        output_tokens = sum(item["completion_tokens"] for item in sub_success if item.get("completion_tokens") is not None)
        total_tokens = output_tokens + sum(item["prompt_tokens"] for item in sub_success if item.get("prompt_tokens") is not None)
        ttft_p50, ttft_p95, ttft_p99 = np.percentile(ttfts, [50, 95, 99])
        e2e_p50, e2e_p95, e2e_p99 = np.percentile(e2e_times, [50,95,99])
        curr_concurrency = sub_success[0]["concurrency"]
        aggregate_output_throughput = output_tokens / (start_end_times[curr_concurrency]["end"] - start_end_times[curr_concurrency]["start"])
        total_token_throughput = total_tokens /  (start_end_times[curr_concurrency]["end"] - start_end_times[curr_concurrency]["start"])
        print("CONCURRENCY: ", curr_concurrency)
        print('TTFT p50', ttft_p50, 'p95', ttft_p95, 'p99', ttft_p99)
        print('end to end p50', e2e_p50, 'p95', e2e_p95, 'p99', e2e_p99)
        print('aggregate output throughput', aggregate_output_throughput)
        print('total throughput', total_token_throughput)