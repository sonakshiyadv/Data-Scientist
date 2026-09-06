<div align="center">

# 📊 Agentic Data Analysis

**An autonomous AI agent that analyzes your data — no code required from you.**

Built with **LangGraph**, **LangChain**, and **Google Gemini**, this app lets you upload a CSV, ask questions in plain English, and watch an AI agent write, execute, and self-correct Python code to answer you — complete with live charts.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent_Orchestration-1C3C3C)
![LangChain](https://img.shields.io/badge/LangChain-Core-1C3C3C)
![Gemini](https://img.shields.io/badge/Google_Gemini-LLM-4285F4?logo=googlegemini&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Charts-3F4F75?logo=plotly&logoColor=white)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Demo](#-demo)
- [Tech Stack](#-tech-stack)
- [Features](#-features)
- [Architecture](#-architecture)
- [High-Level Design](#-high-level-design-hld)
- [Low-Level Design](#-low-level-design-lld)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Environment Variables](#-environment-variables)
- [Deployment](#-deployment)
- [Key Concepts](#-key-concepts)
- [Debug & Observability](#-debug--observability)

---

## 🧠 Overview

This is an autonomous AI agent built in **LangGraph** that performs data analysis on any dataset you give it. Instead of hardcoded analysis functions, the agent has access to a single powerful tool — a Python code executor — and decides *for itself* what code to write, run, and fix, in a self-correcting **ReAct loop**.

Ask something like *"Which merchant categories have the highest spend?"* and the agent will write the pandas code, run it, generate a chart if relevant, and explain the result back to you — all in the same chat.

---

## 🎬 Demo

<div align="center">
<img width="1200" alt="Agentic Data Analysis Dashboard" src="https://github.com/user-attachments/assets/ab4286c4-7931-4b31-866d-bcda1ce05723" />
</div>

---

## 🚀 Tech Stack

<details open>
<summary><strong>🤖 AI / Agent Layer</strong></summary>

- **LangGraph** — stateful agent orchestration
- **LangChain Core** — message handling, prompt templates
- **Google Gemini** (`gemini-2.5-flash-lite`, with automatic model fallback)
- **ReAct-style** tool-calling agent loop
- Custom retry & rate-limit backoff logic

</details>

<details>
<summary><strong>🔧 Backend</strong></summary>

- Python 3
- Pandas — data loading & manipulation
- Plotly — chart generation
- scikit-learn — available for agent-generated analysis
- python-dotenv — environment configuration
- Pickle — chart persistence between turns

</details>

<details>
<summary><strong>💻 Frontend</strong></summary>

- Streamlit — multi-tab UI, chat interface, file uploader
- Streamlit session state — chat & execution persistence

</details>

---

## ✨ Features

<details open>
<summary><strong>👤 User Features</strong></summary>

- Upload one or more CSV datasets
- Preview datasets and edit dataset descriptions
- Ask questions about data in plain English via chat
- Agent autonomously writes & executes Python code to answer
- Auto-generated Plotly visualizations rendered inline
- Multi-turn conversation with memory of previously computed variables
- Friendly error messages for invalid/missing API keys and rate limits

</details>

<details>
<summary><strong>🛠️ Agent / Debug Features</strong></summary>

- Full LangGraph agent ↔ tool execution loop (ReAct pattern)
- Self-correcting code execution — errors are fed back to the LLM for retry
- Automatic model fallback across multiple Gemini models on quota errors
- Debug tab exposing every agent thought, generated code, and output
- Data dictionary system for persistent dataset metadata (coverage, features, usage)

</details>

---

## 🏗️ Architecture

```
Streamlit UI  →  PythonChatbot (orchestrator)  →  LangGraph (Agent ↔ Tools loop)  →  Gemini API / Python Sandbox  →  File Storage
```

The agent loop is the heart of the system: the **Agent node** calls Gemini, and if the response includes a tool call, control passes to the **Tools node**, which executes the generated Python code and feeds the result (or error) back — looping until the agent produces a final answer.

---

## 📐 High-Level Design (HLD)

<details>
<summary><strong>Click to expand HLD</strong></summary>

**Problem it solves:** Users have CSV data and want insights without writing code — the system lets them ask questions in plain English and get back answers, computed values, and charts.

**Key design decisions:**

| Decision | Reasoning |
|---|---|
| LangGraph over a manual loop | Explicit state schema + conditional routing, easy to extend |
| One generic code-execution tool instead of many narrow tools | Unlimited analytical flexibility — no tool-surface to maintain |
| Model fallback chain (flash-lite → flash → …) | Graceful degradation under free-tier Gemini rate limits |
| Global persistent variable store | Enables multi-turn analytical continuity |
| Errors returned to the LLM as tool output | Enables self-correction — this is what makes it "agentic" |

**End-to-end request flow:**
1. User uploads CSVs + asks a question
2. `PythonChatbot` builds state and invokes the graph
3. **Agent node** calls Gemini (with retry/fallback) → decides: answer, or call the code tool
4. **Tools node** executes the code, captures output/charts, returns results
5. Loop continues (max 8 iterations) until the agent gives a final text answer
6. UI renders the conversation + inline charts

</details>

---

## 🔬 Low-Level Design (LLD)

<details>
<summary><strong>Click to expand LLD</strong></summary>

**1. State schema (`AgentState`)** — a `TypedDict` where fields use `Annotated[X, operator.add]` as a reducer pattern: `messages`, `intermediate_outputs`, `output_image_paths`, and `input_data` accumulate across turns; `current_variables` overwrites each time since it's just the latest snapshot.

**2. The graph** — two nodes, one conditional edge:
```
START → agent → (tool_calls present?) → tools → agent → ... → END
```
`recursion_limit: 8` bounds the loop to prevent runaway agent behavior.

**3. Agent node** — injects a "here's your available data" message before every LLM call, then invokes Gemini through a retry wrapper: parses rate-limit errors for a suggested wait time and backs off; falls back to the next model in the list on deprecated/unavailable models.

**4. Tool node (`complete_python_task`)** — the core of the agentic behavior:
- Lazily loads selected CSVs into DataFrames
- Builds an `exec()` namespace merging prior persisted variables with this turn's data
- Redirects `stdout` so `print()` output becomes part of the LLM's next-turn context
- Executes the LLM-generated code directly
- Diffs the chart output folder before/after to detect only newly created charts
- Catches exceptions and returns them **as the tool's output** — this is the self-correction mechanism

**5. Orchestrator (`PythonChatbot`)** — builds input state from chat history + new message, invokes the graph, and updates chat history / image tracking with the result.

</details>

---

## 📦 Project Structure

```
agentic-data-analysis/
├── Pages/
│   ├── graph/
│   │   ├── state.py          # LangGraph shared state schema
│   │   ├── nodes.py          # Agent node, model invocation, routing logic
│   │   └── tools.py          # Python sandbox / code execution tool
│   ├── prompts/
│   │   └── main_prompt.md    # System prompt for the agent
│   ├── backend.py            # PythonChatbot orchestrator
│   ├── data_models.py        # InputData dataclass
│   └── python_visualisation_agent.py  # Streamlit UI (tabs, chat, charts)
├── uploads/                   # User-uploaded CSV files
├── images/
│   └── plotly_figures/pickle/ # Pickled chart objects
├── data_dictionary.json       # Dataset metadata store
├── .env                       # Environment variables (not committed)
├── app.py                     # Streamlit entry point
├── requirements.txt
└── README.md
```

---

## ⚙️ Getting Started

**1. Clone the repository**

**2. Get a dataset**

Use the sample Kaggle fraud/transactions dataset:
👉 [Fraud Detection Transactions Dataset](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets/data)

Or upload your own CSV(s) once the app is running.

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Set your API key**

Create a `.env` file in the project root:
```
GOOGLE_API_KEY=your_google_gemini_api_key
```

**5. Run the app**
```bash
streamlit run app.py --server.maxUploadSize 2000
```

The dashboard will open at `http://localhost:8501` 🎉

---

## 🔐 Environment Variables

| Variable | Description |
|---|---|
| `GOOGLE_API_KEY` | API key for Google Gemini |
| `GEMINI_MODEL` | *(Optional)* preferred Gemini model to try first |

---

## 🌐 Deployment

- **Recommended:** [Streamlit Community Cloud](https://share.streamlit.io) — connect your GitHub repo, set the main file to `app.py`, and add `GOOGLE_API_KEY` under **Advanced Settings → Secrets**
- **Note:** uploaded files and generated charts are stored on local/ephemeral disk — they reset on redeploy unless moved to persistent cloud storage
- **Alternatives:** Render, Railway, or Hugging Face Spaces for longer-running or persistent deployments

---

## 🧩 Key Concepts

- **LangGraph state machine** — a two-node graph (agent ↔ tools) with conditional routing, bounded by a recursion limit
- **ReAct agent pattern** — the LLM reasons, calls a Python execution tool, observes the result, and repeats until it can answer
- **Self-correcting execution** — exceptions from generated code are returned to the LLM as tool output, letting it fix its own mistakes
- **Model fallback chain** — automatically switches between Gemini models and backs off on rate-limit errors
- **Stateful code execution** — a persistent variable namespace lets the agent reference data from earlier turns
- **Chart diffing** — newly generated Plotly figures are detected by diffing the output folder before and after each execution

---

## 📈 Debug & Observability

<details>
<summary><strong>What the Debug tab shows</strong></summary>

For every agent step, the Debug tab exposes:
- The agent's internal **thought** (reasoning, in Markdown)
- The exact **Python code** it generated
- The **captured output or error** from execution

This gives full transparency into how the agent reasons through a task — useful for both development and for demonstrating agentic behavior to others.

</details>

---

<div align="center">

Made with 🧠 + ☕ using LangGraph & Gemini

</div>
