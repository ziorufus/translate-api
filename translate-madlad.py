import os
from typing import Optional
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from dotenv import load_dotenv

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

load_dotenv()

MODEL_ID = os.getenv("MODEL_ID", "google/madlad400-7b-mt")
BEARER_TOKEN = os.getenv("BEARER_TOKEN")

# MADLAD uses target-language tags like "<2en>", "<2it>", etc. in the input text.
# Example shown on the model card.  [oai_citation:5‡Hugging Face](https://huggingface.co/google/madlad400-10b-mt?utm_source=chatgpt.com)

app = FastAPI(title="MADLAD400 API")
bearer_scheme = HTTPBearer(auto_error=False)

class TranslateRequest(BaseModel):
    text: str = Field(..., description="Source text to translate")
    target_lang: str = Field(..., description="Target language code, e.g. 'en', 'it', 'de'")
    max_new_tokens: int = 256
    num_beams: int = 1
    temperature: float = 0.0
    # Optional: if you want to prepend your own custom prefix instead of <2xx>
    prefix: Optional[str] = None

class TranslateResponse(BaseModel):
    target_lang: str
    translation: str

# Global singletons (loaded once)
tokenizer = None
model = None
device = None


def verify_bearer_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> None:
    if not BEARER_TOKEN:
        return

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
        )

    if credentials.credentials != BEARER_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token",
        )


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

@app.on_event("startup")
def load_model():
    global tokenizer, model, device
    device = pick_device()

    # For Apple GPU, fp16 usually works well; with 64GB unified memory, you’re fine.
    # If you hit stability issues, switch torch_dtype to float32 (slower).
    dtype = torch.float16 if device.type == "mps" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, torch_dtype=dtype)
    model.to(device)
    model.eval()

    # Optional: minor speed win on CPU; harmless on MPS
    torch.set_grad_enabled(False)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "model": MODEL_ID,
        "mps_available": bool(torch.backends.mps.is_available()),
    }

@app.post("/translate", response_model=TranslateResponse)
def translate(
    req: TranslateRequest,
    _: None = Depends(verify_bearer_token),
):
    assert tokenizer is not None and model is not None

    tag = req.prefix if req.prefix is not None else f"<2{req.target_lang}>"
    prompt = f"{tag} {req.text}"

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    gen_kwargs = dict(
        max_new_tokens=req.max_new_tokens,
        num_beams=req.num_beams,
        do_sample=(req.temperature > 0.0),
        temperature=req.temperature if req.temperature > 0.0 else None,
    )
    # Remove None values (Transformers is picky sometimes)
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    out = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    return TranslateResponse(target_lang=req.target_lang, translation=out)
