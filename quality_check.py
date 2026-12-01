from datasets import load_dataset
import asyncio
import re 
from openai import AsyncOpenAI
import csv
import argparse



gsm8k_slice = load_dataset("gsm8k", "main", split="test[:50]")

openAIClient = AsyncOpenAI(
    base_url= "http://127.0.0.1:8000/v1",
    api_key="sk-no-key-required"
)


async def callRequest(client, id, sem, question_num, model_name):
    async with sem: 
        try: 
            response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {"role":"system", "content": "you are a helpful teacher"},
                {"role":"user", "content": gsm8k_slice[question_num]["question"] 
                + "\n return the answer in the format 'answer: <number>'"}
            ],
            max_tokens=512,
            temperature=0
            )
            finish_reason = response.choices[0].finish_reason

            ans = float(gsm8k_slice[question_num]["answer"].split("####")[-1].strip().replace(",", ""))
            ANSWER_RE = re.compile(r'answer[:*\s]*\$?\s*(-?\d[\d,]*(?:\.\d+)?)', re.IGNORECASE)
            numbers = ANSWER_RE.findall(response.choices[0].message.content)
            if len(numbers) == 0: 
                return {"correct": False, "question_num": question_num, "correct_answer": ans, "model_answer": None, "raw_answer": response.choices[0].message.content, "finish_reason": finish_reason, "no_answer": True}
            resp = float(numbers[-1].replace(",", ""))
            return {"correct": resp == ans, "question_num": question_num, "correct_answer": ans, "model_answer": resp, "raw_answer": response.choices[0].message.content, "finish_reason": finish_reason, "no_answer": False}
        except Exception as e: 
            print('error,', e)
            return {"error": e, "id": id}


async def main(): 
    parser = argparse.ArgumentParser(description="model name parser")
    parser.add_argument("model_name", help="Model name on vLLM")
    args = parser.parse_args()
    model_name = args.model_name

    async with openAIClient as client:
        sem = asyncio.Semaphore(len(gsm8k_slice))
        tasks = [callRequest(client, id, sem, question_num, model_name) for question_num in range(len(gsm8k_slice))]
        resp = await asyncio.gather(*tasks)
        questions_right = sum(1 for ans in resp if ans.get("correct") is True)
        errors = sum(1 for ans in resp if ans.get("error") is not None)

    successes = [item for item in resp if "error" not in item]
    fieldnames = ["question_num", "correct", "correct_answer", "model_answer", "raw_answer", "finish_reason", "no_answer"]

    with open(f"{model_name.replace("/", "_")}_results.csv", mode="w",newline="", encoding="utf-8") as file: 
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(successes)

    print("questions correct:", questions_right)
    print("number of errors:", errors)
    print("accuracy percentage:", questions_right / len(gsm8k_slice))

if __name__ == "__main__": 
    asyncio.run(main()) 

