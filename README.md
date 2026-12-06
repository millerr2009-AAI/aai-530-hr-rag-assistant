# HR RAG Assistant

**AAI-530 — LLM Engineering | Team Final Project (Group 8)**

Repository: [https://github.com/millerr2009-AAI/aai-530-hr-rag-assistant](https://github.com/millerr2009-AAI/aai-530-hr-rag-assistant)

## Project Overview

The HR RAG Assistant is a Python-based retrieval-augmented generation (RAG) prototype that helps employees find answers to onboarding and HR policy questions. Rather than relying solely on a language model's general knowledge, the application retrieves relevant passages from a fictional HR knowledge base and uses them to generate source-supported answers. The project compares a small local model (Qwen2.5-1.5B-Instruct, run through Hugging Face) with a hosted model (Google Gemini), using the same retriever, prompt and ten development questions.

## Current State of the Repository

- **Retrieval** is implemented in `src/hr_assistant/retrieval.py` and wired into the command-line application on `main`.
- **Answer generation on `main`** uses a stub generator. The command-line application prints a note saying so when it runs.
- **The evaluated Gemini and Qwen generation code** (`generation.py`, its tests and a model setup notebook) was developed by Christian Lopez on the branch [`christian/generation`](https://github.com/millerr2009-AAI/aai-530-hr-rag-assistant/tree/christian/generation) and is not merged into `main`.
- **Re-running the final notebook** requires `generation.py` from the `christian/generation` branch, because the notebook imports it. The saved outputs and score files can be reviewed without it.
- **The evaluation results** are saved in the final notebook and score files listed below. They are a record of one completed run, not something the `main` branch regenerates.

## Architecture and Workflow

1. Accept an employee question through the application interface.
2. Load and segment HR documents while preserving document identifiers and section titles.
3. Rank relevant passages using TF-IDF retrieval and return up to four passages by default.
4. Pass the question and retrieved evidence to a language model.
5. Generate a structured JSON answer with citations and an insufficient-information indicator.
6. Display the answer and supporting evidence, or handle missing evidence without inventing a policy.

On `main`, step 4 is performed by the stub generator. In the evaluated pipeline, it was performed by Gemini or Qwen.

## Knowledge Base

The seven fictional documents cover first-week onboarding, required paperwork, benefits enrollment, employee training, equipment and account requests, HR policies, and general HR guidance. The corpus is intended for academic testing, not actual HR decisions.

## Repository Structure

| Path | Purpose |
|---|---|
| `data/hr_documents/` | Fictional HR source documents |
| `src/hr_assistant/` | Retrieval, integration and application code |
| `src/hr_assistant/contracts.py` | Shared component data contracts |
| `src/hr_assistant/retrieval.py` | TF-IDF retrieval |
| `src/hr_assistant/pipeline.py` | Pipeline connecting retrieval and generation |
| `src/hr_assistant/cli.py` | Command-line interface |
| `src/hr_assistant/stubs.py` | Stub components for isolated testing and demonstrations |
| `evaluation/` | Evaluation questions, scoring guidance and helper scripts |
| `tests/` | Automated tests |
| `HR_RAG_All_Components_Both.ipynb` | Final notebook with saved evaluation outputs |
| `human_scores.csv` | Blind human scores for all 20 answers |
| `score_by_question.csv` | Scores by question and model |
| `score_summary.csv` | Summary scores by model |
| `Feature2_HR_Document_Search_and_Retrieval_Fixed.ipynb` | Retrieval development and testing notebook |
| `INTERFACE.md` | Component interface documentation |
| `requirements.txt` | Python dependencies for `main` |
| `.env.example` | Example environment configuration |
| `.gitignore` | Local and sensitive file exclusion rules |
| `README.md` | Project documentation and review instructions |

## Required Tools

- Python 3.10 or newer and pip
- Git (optional if downloading the repository as a ZIP)
- scikit-learn for TF-IDF retrieval
- requests and python-dotenv for integration and configuration
- pytest for automated testing
- Jupyter Notebook or JupyterLab (optional, to open the notebooks)

Running the Gemini and Qwen generation requires more than `main` provides: the generation code on the `christian/generation` branch, its `torch`, `transformers` and `accelerate` dependencies for local Qwen, and a Google Gemini API key. The saved results can be reviewed without any of these.

## Installation and Setup

Clone the repository or download its ZIP from GitHub and extract it.

```bash
git clone [https://github.com/millerr2009-AAI/aai-530-hr-rag-assistant.git](https://github.com/millerr2009-AAI/aai-530-hr-rag-assistant.git)
cd aai-530-hr-rag-assistant
python -m venv .venv
```

Activate the virtual environment and configure the source path.

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD/src"
```

**macOS / Linux**

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

## Running the Application

Run the following commands from the repository root with the environment activated.

```bash
python -m hr_assistant.cli --help
python -m hr_assistant.cli -q "How do I enroll in benefits?"
python -m hr_assistant.cli
```

Without `--demo`, the application uses the real retriever and prints a note that answers come from the stub generator, because the generation component is not on `main`. To run the fully stubbed demonstration:

```bash
python -m hr_assistant.cli --demo -q "How do I enroll in benefits?"
```

Neither mode produces language-model answers or measures live model performance. The model results are in the saved evaluation outputs described below.

## Prompt Design and Responsible AI

The evaluated generators were instructed to rely only on retrieved HR excerpts, state when information is absent, avoid inventing contacts or deadlines, distinguish examples from official policy, direct personal or legal questions to the responsible team, and cite sources inline. The model returned structured JSON with `answer_text`, `insufficient_info` and `used_excerpt_indices`. The prompt text is documented in the project report and in `generation.py` on the `christian/generation` branch.

## Sample Inputs and Expected Behavior

| Example question | Expected behavior |
|---|---|
| How do I submit my new-hire paperwork? | Retrieve paperwork instructions and cite relevant evidence. |
| How do I enroll in benefits? | Explain the documented enrollment process and cite the source. |
| What is my personal salary? | Acknowledge that individual employee records are unavailable. |
| What is the capital of France? | Avoid answering unrelated questions as HR policy. |

These examples describe intended behavior of the full pipeline, not recorded outputs of the `main` branch.

## Testing and Evaluation

Run the automated tests:

```bash
python -m pytest tests/ -q
```

The project compared Gemini and Qwen on ten development questions covering ordinary HR requests, ambiguous questions, missing evidence and out-of-scope requests. One human reviewer scored all 20 answers (10 per model) in random order with model names hidden, using a 0-2 scale on four criteria: correctness, completeness, citations and information handling. Retrieval evidence coverage was tracked separately to distinguish retrieval errors from generation errors.

### Final Results

| Metric | Gemini | Qwen |
|---|---:|---:|
| Overall mean score (0-2) | 1.98 | 0.88 |
| Citation score (0-2) | 1.9 | 0.4 |
| Average time per answer (seconds) | 7.2 | 27.5 |

These results come from one run of ten development questions scored by one reviewer. They describe this test set and setup only, are not held-out tests, and do not generalize. Gemini (`gemini-3.8-flash`, as printed by the notebook) ran through a hosted API and Qwen2.5-1.5B-Instruct ran locally, so the timing comparison reflects different hosting as well as different models.

Retrieval behavior for the reported evaluation was confirmed by the retrieval owner to be unaffected by later updates to `src/hr_assistant/retrieval.py`.

### Where to Find the Results

- `HR_RAG_All_Components_Both.ipynb`: the final notebook with saved outputs. It asks for the Gemini API key through a hidden prompt, so the key is never stored in the notebook.
- `human_scores.csv`, `score_by_question.csv`, `score_summary.csv`: the blind human scores and summaries.
- `evaluation/`: test questions and scoring guidance.
- `Feature2_HR_Document_Search_and_Retrieval_Fixed.ipynb`: document processing, passage ranking and retrieval tests.
- `data/hr_documents/`: the original documents, for checking citations.

## Known Limitations

- The `main` branch does not include the generation component, so it cannot reproduce the Gemini and Qwen answers or re-run the final notebook.
- The small fictional corpus does not represent all real-world HR policies.
- TF-IDF relies on lexical overlap and may miss relevant evidence when questions use different terminology.
- Retrieved passages may be incomplete or irrelevant; grounding reduces but does not eliminate hallucinations.
- Only ten development questions and one human reviewer were used, so reviewer agreement was not measured.
- Model responses and latency vary by provider, model version and hardware.
- The prototype does not access personal employee records and is not a production HR system or legal advice service.

## Security and Privacy

Never commit API keys, passwords, tokens, real employee records or local `.env` files. Use `.env.example` as a configuration template only. Keep virtual environments and generated local artifacts out of version control. The included knowledge base is fictional. Do not submit confidential employee information to either model.

## Instructor Review Guide

1. Open the repository and select the `main` branch.
2. Review this README, `INTERFACE.md` and the fictional documents.
3. Inspect the retrieval code, the pipeline and the command-line interface.
4. Install the dependencies and run the automated tests.
5. Run the stub demonstration to see the application flow.
6. Open `HR_RAG_All_Components_Both.ipynb` and the three score CSV files to review the saved evaluation results. Re-running the notebook requires the generation code on the `christian/generation` branch.
7. Review the generation code on the `christian/generation` branch.
8. Compare citations against the original documents in `data/hr_documents/`.

## Team Contributions

| Team member | Primary responsibility |
|---|---|
| Arslan Isaac | Document processing, chunking and retrieval |
| Christian Lopez | Model configuration, prompting and answer generation |
| Muhammad Faisal Jaffer | Corpus and shared interface contracts, application interface, integration, error handling and documentation |
| Russell Miller | Evaluation questions, scoring and results analysis |

Developed collaboratively as the AAI-530 final project for academic demonstration and evaluation.
