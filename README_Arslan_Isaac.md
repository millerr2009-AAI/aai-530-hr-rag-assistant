Feature 2 – HR Document Search and Retrieval

Contributor: Arslan Isaac
Course: AAI-530 – Large Language Model Engineering
University: University of San Diego
Project: HR Onboarding Assistant | Group 8 | December 2026

1. Purpose

My contribution was developing Feature 2, the HR Document Search and
Retrieval component. It searches company HR documents and provides
relevant supporting evidence to the language model, helping ground
answers in company information rather than general model knowledge.

2. Individual Contributions

-   Load seven HR TXT documents and preserve titles, IDs and section
    headings.
-   Organize the documents into 36 searchable passages.
-   Implement TF-IDF retrieval, heading matching, contextual query
    expansion and relevance ranking through OptimizedHRRetriever.
-   Return passages with source information and relevance scores.
-   Test retrieval independently before integration.
-   Improve retrieval for DEV04 and DEV05 and add regression tests.
-   Merge retrieval improvements into main through Pull Request #7.

3. Repository and Major Files

Repository: https://github.com/millerr2009-AAI/aai-530-hr-rag-assistant
Branch for instructor review: main

-   data/hr_documents/: HR TXT document collection.
-   src/hr_assistant/retrieval.py: indexing, search, query expansion and
    ranking.
-   evaluation/: evaluation scenarios and retrieval regression tests.
-   tests/: project testing resources.
-   INTERFACE.md: shared component interface requirements.
-   requirements.txt: Python dependencies.

4. Required Tools and Technologies

Python, Git, GitHub, Jupyter Notebook, scikit-learn, NumPy and SciPy.
TF-IDF is the retrieval method. Independent retrieval does not require
an LLM, external API or API key.

5. Setup Instructions

    git clone https://github.com/millerr2009-AAI/aai-530-hr-rag-assistant.git
    cd aai-530-hr-rag-assistant
    git checkout main
    git pull origin main
    python -m pip install -r requirements.txt

6. Retrieval Workflow

1.  Load the HR TXT documents.
2.  Preserve document titles, IDs and section headings.
3.  Create searchable passages and build the TF-IDF index.
4.  Receive an employee question and apply contextual query expansion.
5.  Rank passages by relevance.
6.  Return up to four passages with source information.
7.  Pass the retrieved evidence to the team’s answer-generation
    component.

Required interface:
retrieve(question: str, k: int = 4) -> list[Passage].

7. Independent Retrieval Testing

The recorded implementation indexed 36 passages from seven documents.

Question: How many PTO days do new employees get?

  Rank   Retrieved section                              Relevance score
  ------ -------------------------------------------- -----------------
  1      Required HR Documents – New-hire paperwork              0.2009
  2      First-Week Onboarding – Days 4–5                        0.1834
  3      Days 2–3                                                0.1827
  4      Employment eligibility                                  0.0561

Four related passages were returned, but none specified the PTO
allowance. This demonstrates the importance of recognizing information
gaps.

8. Retrieval Improvements and Results

Initial evaluation identified opportunities to improve retrieval for
DEV04 and DEV05. Contextual query expansion was improved and regression
tests were added.

  -----------------------------------------------------------------------
  Test case         Scenario          Initial evidence  Improved evidence
  ----------------- ----------------- ----------------- -----------------
  DEV04             LMS access issue  Incomplete        Complete
                    and training                        
                    deadline                            

  DEV05             Benefits          Incomplete        Complete
                    enrollment                          
                    deadline                            
  -----------------------------------------------------------------------

Both cases achieved complete evidence coverage after improvements and
retesting. The changes were merged into main through Pull Request #7.
Complete evidence coverage measures retrieval success, not answer
correctness.

9. Language Model Integration

The shared retrieval component supplies evidence to
Qwen2.5-1.5B-Instruct and Google Gemini through the Gemini API. My
contribution focuses on retrieval, not model generation. Neither model
nor an API key is needed for independent retrieval testing.

10. Known Limitations

-   TF-IDF primarily relies on keyword matching.
-   The corpus contains only seven documents.
-   Some questions cannot be answered from available documents.
-   The four-passage limit may exclude useful evidence.
-   Complete evidence does not guarantee correct generation.
-   The retrieval component does not access live employee records.

11. AI-Assisted Development

Claude was used to understand the concepts.

12. Future Improvements

Implement semantic and hybrid search, expand the HR corpus, improve
ranking and query expansion, add regression tests, improve
insufficient-information detection and strengthen source validation.

13. Instructor Review Instructions

1.  Open the repository on main.
2.  Review src/hr_assistant/retrieval.py and OptimizedHRRetriever.
3.  Inspect the TXT documents in data/hr_documents/.
4.  Review retrieval regression tests under evaluation/ and the pull request
    #7.
5.  Open the team’s integrated notebook,
    HR_RAG_All_Components_Both.ipynb, supplied with the project, and run
    its initial setup and retrieval stages.
6.  Confirm the recorded corpus produces 36 searchable passages.
7.  Submit an employee question and inspect ranked passages, source
    information, and scores.
8.  Review DEV04 and DEV05 evidence coverage.

A Gemini API key is not required for independent retrieval testing.
Setup commands have not been independently rerun against the current
repository for this README.

14. Conclusion

Feature 2 established the document retrieval foundation for the HR
Onboarding Assistant. The implementation organizes HR documents into
searchable passages, preserves source information, ranks evidence and
supports integration with the team’s language models. Improvements for
DEV04 and DEV05 demonstrate the value of evaluation and continuous
refinement.
