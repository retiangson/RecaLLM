# Recall MAX – Local LLM + Coding + Writing + SD1.5 + Whisper

This is an **offline, self-hosted AI server** tuned for your machine:

- Intel i7 + 32 GB RAM + GTX 1060 6GB
- Multiple local LLMs for **coding + writing**
- Stable Diffusion 1.5 for image generation
- Whisper (tiny/small/medium) for speech-to-text
- FAISS vector search over uploaded documents
- Optional web search via your own proxy

No external LLM APIs are used. All models are local.

## 1. Recommended Local Models

Place these under `models/llm`:

- `models/llm/phi3/`        → Phi-3 Mini (3.8B) – general chat + writing
- `models/llm/deepseek/`    → DeepSeek Coder 1.3B – coding tasks
- `models/llm/llama3/`      → Llama 3.1 8B (optional, slower) – highest quality writing
- `models/llm/tinyllama/`   → TinyLlama 1.1B – ultra-fast fallback

You can choose the model per request with a `model` field, e.g. `phi3`, `deepseek`, `llama3`, `tinyllama`.

### Example: downloading models (run manually)

You must be online ONCE to download, then you can keep everything offline afterward.

```bash
python - << 'PY'
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

root = Path("models/llm")
root.mkdir(parents=True, exist_ok=True)

models = {
    "phi3": "microsoft/Phi-3-mini-4k-instruct",
    "deepseek": "deepseek-ai/deepseek-coder-1.3b-instruct",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    # Uncomment if you want Llama 3.1 8B (large, slower)
    # "llama3": "meta-llama/Meta-Llama-3-8B-Instruct",
}

for name, repo in models.items():
    target = root / name
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name} from {repo} -> {target}")
    tok = AutoTokenizer.from_pretrained(repo)
    tok.save_pretrained(target)
    model = AutoModelForCausalLM.from_pretrained(repo)
    model.save_pretrained(target)
PY
```

> ⚠️ Only download models you are licensed to use and that your hardware can handle.

### Embeddings

```bash
python - << 'PY'
from sentence_transformers import SentenceTransformer
from pathlib import Path

target = Path("models/embeddings")
target.mkdir(parents=True, exist_ok=True)
model_id = "sentence-transformers/all-MiniLM-L6-v2"
SentenceTransformer(model_id).save(target)
PY
```

### Stable Diffusion 1.5

```bash
python - << 'PY'
from diffusers import StableDiffusionPipeline
from pathlib import Path

target = Path("models/sd15")
target.mkdir(parents=True, exist_ok=True)
model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(model_id)
pipe.save_pretrained(target)
PY
```

### Whisper Models (tiny/small/medium)

```bash
python - << 'PY'
from faster_whisper import WhisperModel
from pathlib import Path

root = Path("models/whisper")
root.mkdir(parents=True, exist_ok=True)
models = ["tiny", "tiny.en", "small", "small.en", "medium", "medium.en"]

for name in models:
    print(f"Preparing Whisper model: {name}")
    # This will download to cache; you can later move them under models/whisper/name if desired.
    WhisperModel(name, device="cpu", compute_type="int8")
PY
```

## 2. Setup

```bash
cd recall_max_server
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` → `.env` and edit:

- `RECALL_API_KEY`
- `RECALL_LLM_DEFAULT_MODEL` (e.g. `phi3`)
- `RECALL_DEVICE` (`auto` is fine)

## 3. Run the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open:

- Swagger: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## 4. Key Endpoints

- `POST /chat`      – general chat & writing (`model` optional)
- `POST /code`      – coding, refactoring, review (`model` strongly recommended)
- `POST /math`      – step-by-step math reasoning
- `POST /research`  – structured research-style content
- `POST /generate`  – long-form content generation
- `POST /embed`     – embed texts
- `POST /upload`    – add document to FAISS index
- `POST /search`    – semantic search over docs
- `POST /image`     – Stable Diffusion 1.5 image
- `POST /video`     – simple video built from multiple images
- `POST /transcribe` – Whisper-based speech-to-text
- `POST /websearch` – calls your custom search backend
- `GET  /models`    – list available LLM models under models/llm

All endpoints are local, no external LLM calls are made.
