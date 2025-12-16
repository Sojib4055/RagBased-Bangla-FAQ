# Bangla RAG Chatbot (FAQ) — FastAPI

## What this project satisfies
- 5 Bangla topics: শিক্ষা, স্বাস্থ্য, ভ্রমণ, প্রযুক্তি, খেলাধুলা
- UI routing (topic + difficulty selection)
- Metadata filtering by `topic_bn` and `difficulty_bn`
- Basic RAG retrieval from a FAQ dataset using sentence embeddings
  - Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Bangla input + Bangla output
- Fallback response if no answer is found

## Install
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
```

## Run
```bash
uvicorn app.main:app --reload
```

Open:
- http://127.0.0.1:8000

## Notes
- First run may download the embedding model (cached afterwards).
- You can adjust the threshold in `app/config.py`.
