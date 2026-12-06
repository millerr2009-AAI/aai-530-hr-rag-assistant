# HR RAG Assistant

**AAI-530 — LLM Engineering | Team Final Project**

Repository: https://github.com/millerr2009-AAI/aai-530-hr-rag-assistant

## Project Overview

The HR RAG Assistant is a Python-based retrieval-augmented generation (RAG) prototype that helps employees find answers to onboarding and HR policy questions. Rather than relying solely on a language model's general knowledge, the application retrieves relevant passages from a fictional HR knowledge base and uses them to generate source-supported answers. The project explores whether grounding and structured prompting can improve reliability and reduce unsupported claims.

## Architecture and Workflow

1. Accept an employee question through the application interface.
2. Load and segment HR documents while preserving document identifiers and section titles.
3. Rank relevant passages using TF-IDF retrieval and return up to four passages by default.
4. Pass the question and retrieved evidence to the selected language model.
5. Generate a structured answer with citations and an insufficient-information indicator.
6. Display the answer and supporting evidence, or handle missing evidence without inventing a policy.

## Knowledge Base

The seven fictional documents cover first-week onboarding, required paperwork, benefits enrollment, employee training, equipment and account requests, HR policies, and general HR guidance. The corpus is intended for academic testing, not actual HR decisions.

## Repository Structure

| Path | Purpose |
|---|---|
| `data/hr_documents/` | Fictional HR source documents |
| `src/hr_assistant/` | Retrieval, generation, integration and application code |
| `src/hr_assistant/contracts.py` | Shared component data contracts |
| `src/hr_assistant/cli.py` | Command-line interface |
| `src/hr_assistant/generation.py` | Model integration and grounding instructions |
| `src/hr_assistant/stubs.py` | Stub components for isolated testing and demonstrations |
| `evaluation/` | Evaluation questions, scoring and related materials |
| `tests/` | Automated tests |
| `Feature2_HR_Document_Search_and_Retrieval_Fixed.ipynb` | Retrieval development and testing notebook |
| `INTERFACE.md` | Component interface documentation |
| `requirements.txt` | Python dependencies |
| `.env.example` | Example environment configuration |
| `.gitignore` | Local and sensitive file exclusion rules |
| `README.md` | Project documentation and review instructions |

## Required Tools and Models

- Python 3.10 or newer and pip
- Git (optional if downloading the repository as a ZIP)
- scikit-learn for TF-IDF retrieval
- requests and python-dotenv for service integration and configuration
- pytest for automated testing
- Google Gemini API for hosted model generation
- Qwen through Ollama for local model comparison; install Ollama and obtain the Qwen model matching the identifier in the generation configuration before running this option
- Jupyter Notebook or JupyterLab (optional, for reviewing the retrieval notebook)

## Installation and Setup

Clone the repository or download its ZIP from GitHub and extract it.

```bash
git clone https://github.com/millerr2009-AAI/aai-530-hr-rag-assistant.git
cd aai-530-hr-rag-assistant
python -m venv .venv
```

Activate the virtual environment and configure the source path.

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD/src"
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
cp .env.example .env
```

### Model Configuration

For Gemini, obtain an API key from [Google AI Studio](https://aistudio.google.com/app/apikey) and set it in the local `.env` file:

```dotenv
GEMINI_API_KEY=your_api_key_here
```

For local Qwen generation, install [Ollama](https://ollama.com/), start its service, and pull the model specified in `generation.py`. Use the model selection options supported by the application. Check the CLI help and generation configuration for the exact model identifiers and options.

## Running the Application

Run the following commands from the repository root with the environment activated.

```bash
python -m hr_assistant.cli --help
python -m hr_assistant.cli -q "How do I enroll in benefits?"
python -m hr_assistant.cli
```

For a credential-free stub demonstration:

```bash
python -m hr_assistant.cli --demo -q "How do I enroll in benefits?"
```

The stub demonstration checks the application flow; it does not measure live model performance.

## Prompt Design and Responsible AI

The generation component instructs the models to rely on retrieved HR excerpts, acknowledge missing information, avoid inventing contacts or deadlines, distinguish examples from policy, direct personal or legal questions to appropriate staff, and cite evidence. Structured JSON output includes an insufficient-information flag to support consistent handling and evaluation.

## Sample Inputs, Selected Outputs and Demonstration Materials

### Sample Inputs and Expected Behavior

| Example question | Expected behavior |
|---|---|
| How do I submit my new-hire paperwork? | Retrieve paperwork instructions and cite relevant evidence. |
| How do I enroll in benefits? | Explain the documented enrollment process and cite the source. |
| What is my personal salary? | Acknowledge that individual employee records are unavailable. |
| What is the capital of France? | Avoid answering unrelated questions as HR policy. |

These examples describe intended behavior, not verbatim recorded model outputs.

### Selected Retrieval Outputs

The following results are from a development retrieval test with 36 indexed passages. Scores are TF-IDF retrieval scores, not model accuracy scores.

| Test | Question | Top-ranked document | Section | Score | Evidence coverage |
|---|---|---|---|---:|---|
| DEV01 | How do I submit my new-hire paperwork? | `02_Required_HR_Documents` | New-hire paperwork | 0.6009 | All |
| DEV02 | How do I enroll in benefits? | `03_Benefits_Enrollment` | Enrollment window | 0.5082 | All |

These recorded development results illustrate retrieval behavior; they are not a substitute for final end-to-end model evaluation.

### Evaluation and Demonstration Materials

- [Evaluation materials](evaluation/): review test questions, scoring and available recorded model results.
- [Retrieval notebook](Feature2_HR_Document_Search_and_Retrieval_Fixed.ipynb): review document processing, passage ranking and retrieval tests.
- [Original HR documents](data/hr_documents/): compare generated answers and citations against the source evidence.

### Live Application Demonstration

After configuring a live model, run these commands from the repository root:

```bash
python -m hr_assistant.cli -q "How do I submit my new-hire paperwork?"
python -m hr_assistant.cli -q "How do I enroll in benefits?"
python -m hr_assistant.cli -q "What is my personal salary?"
python -m hr_assistant.cli -q "What is the capital of France?"
```

Review the generated answers, citations and handling of missing or out-of-scope information. To demonstrate the application without model credentials, run:

```bash
python -m hr_assistant.cli --demo -q "How do I enroll in benefits?"
```

The stub demonstration validates application flow, not live model quality. Actual model outputs should be examined in the recorded evaluation materials or generated using the configured live model.

## Testing and Evaluation

Run the automated tests:

```bash
python -m pytest tests/ -q
```

The project compares Gemini and Qwen using ten development questions covering ordinary HR requests, ambiguous questions, missing evidence and out-of-scope requests. Evaluation considers correctness, completeness, citations and information handling. Retrieval evidence coverage is tracked separately to help distinguish retrieval errors from generation errors. Review the `evaluation/` directory for the test cases, runner and available results. The retrieval notebook provides additional insight into document processing and ranking.

## Known Limitations

- The small fictional corpus does not represent all real-world HR policies.
- TF-IDF relies on lexical overlap and may miss relevant evidence when questions use different terminology.
- Retrieved passages may be incomplete or irrelevant; grounding reduces but does not eliminate hallucinations.
- Model responses and latency can vary by provider, model version and hardware.
- Hosted generation requires network access and valid credentials; local generation requires sufficient computing resources.
- The prototype does not access personal employee records and is not a production HR system or legal advice service.

## Security and Privacy

Never commit API keys, passwords, tokens, real employee records or local `.env` files. Use `.env.example` as a configuration template only. Keep virtual environments and generated local artifacts out of version control. The included knowledge base is fictional. Do not submit confidential employee information to either model.

## Instructor Review Guide

1. Open the public repository and select the `main` branch.
2. Review this README, `INTERFACE.md`, and the fictional documents.
3. Inspect the retrieval and generation code, including the system prompt and model configuration.
4. Install the dependencies and run the automated tests.
5. Run the credential-free demonstration or configure a model for live generation.
6. Review the evaluation materials and retrieval notebook; compare citations against the original documents.

## Team Contributions

| Team member | Primary responsibility |
|---|---|
| Arslan Isaac | Document processing, chunking and retrieval |
| Christian Lopez | Model configuration, prompting and answer generation |
| Muhammadfaisal Jaffer | Application interface, integration, error handling and documentation |
| Russell Miller | Evaluation questions, scoring and results analysis |

Developed collaboratively as the AAI-530 final project for academic demonstration and evaluation.
