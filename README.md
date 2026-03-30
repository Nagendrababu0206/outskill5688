# CrewAI Starter

This is a minimal CrewAI setup you can use as a starting point.

## Recommended Python

Use Python 3.11 or 3.12 in a virtual environment. The local machine here is on 3.13, which may cause package compatibility issues for some CrewAI dependencies.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Then add your API key in `.env`.

## Run

```powershell
python main.py
```

## What’s Included

- One researcher agent
- One writer agent
- Two linked tasks
- YAML-based agent and task configuration

Update the agent goals, backstories, and task descriptions in `config/` to fit your actual workflow.

