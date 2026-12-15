import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

print("Проверка связи с Qwen2.5 на Hugging Face...")
res = client.chat.completions.create(
    model=os.getenv("LLM_MODEL_NAME"),
    messages=[{"role": "user", "content": "Скажи коротко: Привет!"}],
    max_tokens=20,
)
print("Ответ получен:", res.choices[0].message.content)