# MADLAD400 Translation API

This repository provides a FastAPI service in `translate-madlad.py` for translating plain text with the MADLAD400 model.

The service loads environment variables from a local `.env` file via `python-dotenv`.

## Environment Variables

Copy `.env.example` to `.env` and fill in the values you need.

```bash
cp .env.example .env
```

## Running `translate-madlad.py`

This service exposes:

- `GET /health`
- `POST /translate`

### Required packages

Install the dependencies from `requirements.txt` in your virtual environment:

```bash
pip install -r requirements.txt
```

### Relevant variables

- `MODEL_ID`: Hugging Face model id. Defaults to `google/madlad400-7b-mt`.
- `BEARER_TOKEN`: optional bearer token for protecting `POST /translate`.

If `BEARER_TOKEN` is set, requests to `/translate` must send:

```http
Authorization: Bearer <your-token>
```

### Start the server

Because the filename contains a hyphen, the simplest way to run it is with the FastAPI CLI:

```bash
fastapi run translate-madlad.py --host 0.0.0.0 --port 8000
```

### Example request

```bash
curl -X POST "http://localhost:8000/translate" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-token" \
  -d '{
    "text": "Ciao, come stai?",
    "target_lang": "en"
  }'
```

If you leave `BEARER_TOKEN` empty or unset, you can omit the `Authorization` header.
