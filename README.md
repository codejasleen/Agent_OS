# AgentOS

AgentOS is a Python agent harness with a React dashboard. Give it a task in plain language, watch it plan and run tools, and inspect the decisions and results in an execution trace. If an action requires approval, the dashboard lets you review it before the run continues.

## What you can do

- **Follow a task from plan to result.** The dashboard shows the plan, tool activity, approval requests, and final output as a task runs.
- **Work with documents.** Upload reference material and retrieve relevant excerpts during a task using keyword and vector search.
- **Inspect how the agent works.** Follow structured events and tool results, see where a run failed, and compare behavior with the included offline evaluation suite.

## How it works

```mermaid
flowchart LR
    A[Task] --> B[Plan]
    B --> C[Select a tool]
    C --> D{Permission check}
    D -->|Approval required| E[Pause for review]
    D -->|Allowed| F[Run tool]
    E -->|Approved| F
    F --> G[Observe and evaluate]
    G -->|Continue or replan| C
    G -->|Finish| H[Result and trace]
```

LangGraph manages the execution loop. The harness tracks state, checks tool permissions, and applies step and retry limits. Older observations are trimmed to keep the model context manageable. Planner, executor, and judge roles can share a model or use separate model settings. PostgreSQL stores task data and checkpoints, and pgvector supports document retrieval.

## Run locally

You'll need Python 3.11+, Node.js and npm, a PostgreSQL database with pgvector, and credentials for a supported model provider. The example below uses Docker for PostgreSQL. You can use an existing database by setting `DATABASE_URL` in `.env`.

### 1. Set up the backend

```sh
git clone https://github.com/codejasleen/Agent_OS.git
cd Agent_OS
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then install the package:

```sh
python -m pip install -e .
```

Copy [`.env.example`](.env.example) to `.env`. Set `LLM_PROVIDER` to `anthropic`, `openai`, or `gemini`, set `LLM_MODEL` to a model available to your account, and fill in the matching API key. For document retrieval, configure the corresponding embedding provider and key. `EMBEDDING_PROVIDER=hash` is also available for local experiments without an embedding API key.

Start PostgreSQL with the development credentials from the sample configuration:

```sh
docker run -d --name agentos-db -p 127.0.0.1:5432:5432 -e POSTGRES_USER=agentos -e POSTGRES_PASSWORD=agentos -e POSTGRES_DB=agentos pgvector/pgvector:pg16
```

If you plan to use the browser tools, install Chromium with `python -m playwright install chromium`. Then start the API:

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Start the dashboard

From the repository root, in a second terminal:

```sh
cd frontend
npm ci
npm run dev
```

Open [the dashboard](http://localhost:5173) or [the API docs](http://127.0.0.1:8000/docs). For a first run, try a small workspace task such as “Create a Markdown checklist for reviewing a pull request,” then inspect the plan, trace, and result.

## Tests and evaluation

From the repository root, install the development dependencies and run the Python tests:

```sh
python -m pip install -e ".[dev]"
python -m pytest
```

Run the included evaluation suite with scripted tool responses:

```sh
agentos-eval --mode offline --suite evaluation/suites/core.json
```

Offline evaluation replaces live tools with fixtures and runs without a database. It still uses the configured model provider, so keep your model credentials configured. Reports are written as Markdown, HTML, and JSON under `evaluation/reports/`.

## Repository layout

| Path | What you'll find |
| --- | --- |
| [`app/agent/`](app/agent/) | Task planning, execution graph, state, and policies |
| [`app/api/`](app/api/) | FastAPI endpoints for tasks, documents, and evaluation |
| [`app/tools/`](app/tools/) | Tool definitions and registry |
| [`app/models/`](app/models/) and [`app/rag/`](app/rag/) | Model adapters, embeddings, and document retrieval |
| [`frontend/`](frontend/) | React dashboard |
| [`evaluation/`](evaluation/) and [`tests/`](tests/) | Evaluation cases and automated tests |

## Further reading

[Building an Agentic AI System](https://medium.com/@jsleeno7/building-an-agentic-ai-system-c7525d628ba6) describes the ideas behind the project, including tool execution, feedback, context management, and what it takes to verify an agent's work.
