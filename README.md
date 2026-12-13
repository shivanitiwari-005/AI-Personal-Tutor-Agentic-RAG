# 🎓 AI Personal Tutor — RAG + Agentic AI

This project is an educational AI tutor inspired by the AI Tutor & Quiz Generator project shown in the referenced video.

## Features

- Upload PDF study material
- RAG-based retrieval from uploaded PDFs
- AI tutor with beginner/intermediate/advanced explanations
- AI quiz generation
- Automatic quiz scoring
- SQLite progress tracking
- Streamlit web interface
- Modular agent/RAG architecture

## 1. Create environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

## 2. Install packages

```bash
pip install -r requirements.txt
```

## 3. Add API key

Copy `.env.example` to `.env`.

Then put your API key:

```text
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```

Never upload `.env` to GitHub.

## 4. Run

```bash
streamlit run app.py
```

The browser will open the application.

## 5. How RAG works

PDF
→ text extraction
→ chunks
→ sentence embeddings
→ FAISS vector database
→ similarity search
→ relevant chunks
→ LLM tutor response

## 6. How Agentic AI works

The application has separate AI responsibilities:

Tutor Agent
→ explains doubts

Quiz Agent
→ creates MCQs

Evaluation/Progress layer
→ checks answers and stores performance

The architecture can later be expanded into a supervisor agent that decides which specialist agent should handle each user request.

## Important

The project requires an OpenAI API key for AI generation. PDF retrieval itself runs locally using Sentence Transformers + FAISS.
