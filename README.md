# 🚀 EvalGraph-AI

**EvalGraph-AI** is a lightweight **Code Feedback API** that combines **static analysis, Retrieval-Augmented Generation (RAG), and LLM-based review** to deliver structured, explainable feedback on code.

It uses a **LangGraph-based agent pipeline** to analyze, score, and improve code with actionable insights.

---

## ✨ Features

* 📊 **Static Analysis** – Cyclomatic complexity, Halstead, Maintainability Index
* 🔍 **RAG Retrieval** – Fetches relevant coding rules using FAISS
* 🤖 **LLM Review** – Structured JSON feedback with fixes and suggestions
* 📈 **Scoring System** – Category-wise and overall evaluation
* 🧠 **Explainability** – SHAP-style feature attribution
* 🔁 **Re-evaluation** – Compare improvements between code versions
* 🧪 **Optional Learning Mode** – Generate teaching content & quizzes

---

## 🏗️ Architecture

> ⚡ Modular agent pipeline combining static analysis, RAG, and LLM reasoning
![alt text](mermaid-diagram.png)

---

## 🧠 How It Works

1. User sends code to `/feedback` API
2. LangGraph pipeline processes through multiple nodes:

   * Static analysis
   * RAG retrieval
   * LLM evaluation
   * Scoring & explainability
3. System returns structured feedback with metrics and suggestions

---

## ⚙️ Tech Stack

* **Backend:** FastAPI
* **Agents:** LangGraph
* **LLM:** OpenAI API
* **Vector Search:** FAISS
* **Analysis:** Radon, custom heuristics

---

## 📦 Setup

### 1. Create environment

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
export OPENAI_API_KEY="your_key"
export CHAT_MODEL="gpt-4o-mini"
export EMBED_MODEL="text-embedding-3-small"
```

### 3. Run API

```bash
uvicorn main:app --reload
```

---

## 🔌 API Endpoints

| Method | Endpoint         | Description         |
| ------ | ---------------- | ------------------- |
| POST   | `/feedback`      | Get code feedback   |
| POST   | `/rebuild-index` | Rebuild FAISS index |
| GET    | `/health`        | Health check        |

---

## 📥 Example Request

```json
{
  "code": "def add(a,b): return a+b",
  "language": "python",
  "top_k": 5
}
```

---

## 📤 Output Includes

* Static metrics
* Overall & category scores
* Issues with fixes
* Explainability insights

---

## ⚠️ Limitations

* LLM output may occasionally need validation
* Lambda executor is not fully sandboxed (use caution)
* FAISS requires memory for embeddings

---

## 🚀 Future Improvements

* UI dashboard for visualization
* Better sandboxing for code execution
* Multi-language support
* CI/CD integration

---

## 📜 License

MIT License
