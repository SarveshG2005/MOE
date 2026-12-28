"""
Expert backend for the Medical-Finance MoE Streamlit app.

Loads both expert models in 4-bit on a GPU and serves them over HTTP:
    GET  /health    -> {"status": "ok"}
    POST /generate  -> body {"query": str, "domain": "medical" | "finance"}
                       returns {"answer": str, "latency": float}

The Streamlit app (app.py) sends the query and the router's domain to /generate.
If this backend is offline, the app falls back to answer_cache.json.

Optional public tunnel (ngrok): set NGROK_AUTHTOKEN and NGROK_DOMAIN
(for example "your-name.ngrok-free.dev") before running. Never commit the token.

Run on a GPU machine or notebook:
    pip install -q fastapi uvicorn bitsandbytes accelerate pyngrok
    python backend/expert_backend.py
"""

import os
import time

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MEDICAL_MODEL = "EPFLiGHT/Meditron3-Gemma2-2B"
FINANCE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
MAX_NEW_TOKENS = 200
PORT = 8000
PROMPTS = {
    "medical": "You are a medical expert. Answer accurately and concisely based on established medical knowledge.",
    "finance": "You are a financial expert. Answer accurately and concisely based on established financial knowledge.",
}

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)


def load(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto")
    model.eval()
    return tokenizer, model


experts = {"medical": load(MEDICAL_MODEL), "finance": load(FINANCE_MODEL)}


def generate(domain, query):
    tokenizer, model = experts[domain]
    if domain == "medical":
        # Gemma2 has no system role: merge the system prompt into the user message
        messages = [{"role": "user", "content": f"{PROMPTS[domain]}\n\n{query}"}]
    else:
        messages = [
            {"role": "system", "content": PROMPTS[domain]},
            {"role": "user", "content": query},
        ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


api = FastAPI()


class Req(BaseModel):
    query: str
    domain: str


@api.get("/health")
def health():
    return {"status": "ok"}


@api.post("/generate")
def gen(r: Req):
    if r.domain not in experts:
        return {"error": "unknown domain"}
    start = time.time()
    answer = generate(r.domain, r.query)
    return {"answer": answer, "latency": round(time.time() - start, 2)}


def start_tunnel():
    token = os.environ.get("NGROK_AUTHTOKEN")
    domain = os.environ.get("NGROK_DOMAIN")
    if not (token and domain):
        print("No NGROK_AUTHTOKEN / NGROK_DOMAIN set: serving on localhost only.")
        return
    from pyngrok import ngrok

    ngrok.set_auth_token(token)
    tunnel = ngrok.connect(PORT, url=f"https://{domain}")
    print("BACKEND URL:", tunnel.public_url)


if __name__ == "__main__":
    start_tunnel()
    uvicorn.run(api, host="0.0.0.0", port=PORT, log_level="warning")
