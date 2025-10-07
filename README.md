Project: AI Development Workflow Assignment

Overview

This repository contains deliverables for the AI Development Workflow assignment:

- Report answering all questions: `report/Report.md` (export to PDF for submission)
- Runnable Python script: `src/main.py` (end-to-end synthetic case study)
- Jupyter notebook: `notebooks/CaseStudy.ipynb`
- Workflow diagram (Mermaid): `diagram/workflow.mmd`

Quick Start

1) Create virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
. .venv\Scripts\Activate.ps1
```

2) Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3) Run the end-to-end script:

```powershell
python src/main.py
```

Outputs are saved in `outputs/` (confusion matrix image and metrics log).

4) Open the notebook (optional):

```powershell
jupyter notebook notebooks/CaseStudy.ipynb
```

5) Export the report to PDF:

Open `report/Report.md` and export using your editor (or use a Markdown-to-PDF tool such as `pandoc`).

Repository Structure

```
diagram/
  workflow.mmd
notebooks/
  CaseStudy.ipynb
outputs/
report/
  Report.md
src/
  main.py
requirements.txt
README.md
```

Notes

- The dataset used is synthetic and generated within the code to avoid PHI.
- All steps align with CRISP-DM and address ethics, compliance, and monitoring.


