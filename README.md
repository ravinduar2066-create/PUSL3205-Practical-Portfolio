# PUSL 3205 — Large Language Models and Generative AI

## Practical Portfolio | Lab Sheets 01–06

This repository documents the practical activities, methodologies, theoretical answers, experimental observations and learning outcomes of six laboratory sessions. The portfolio progresses from traditional natural language processing to Transformer training, parameter-efficient fine-tuning, retrieval-augmented generation and tool-using AI agents.

> **Evidence note:** Recorded observations are distinguished from proposed configurations, illustrative outputs and expected results. Unavailable experimental scores and screenshots are not fabricated.

## Contents

- [Lab 01 — Sentiment Analysis](#lab-01--sentiment-analysis)
- [Lab 02 — AI in Everyday Challenges](#lab-02--ai-in-everyday-challenges)
- [Lab 03 — Tiny Transformer](#lab-03--tiny-transformer)
- [Lab 04 — LoRA and QLoRA](#lab-04--lora-and-qlora)
- [Lab 05 — RAG Architecture](#lab-05--rag-architecture)
- [Lab 06 — Tool-Using AI Agents](#lab-06--tool-using-ai-agents)
- [Setup and repository organization](#setup-and-repository-organization)
- [Conclusion](#conclusion)
- [References](#references)

## Lab 01 — Sentiment Analysis

### Objective
Apply basic NLP and traditional machine learning to classify reviews as positive or negative.

### Dataset and methodology
The [UCI Sentiment Labelled Sentences dataset](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences) contains 3,000 labelled sentences: 1,000 each from Amazon, IMDb and Yelp. Labels are 0 (negative) and 1 (positive), with 1,500 records in each class.

1. Load the three datasets using Pandas.
2. Convert text to lowercase, remove punctuation and unnecessary characters, normalize whitespace and create a clean-text column.
3. Explore positive and negative examples and calculate word frequencies.
4. Use a proposed stratified 80:20 train/test split (2,400/600 records).
5. Fit Bag of Words and TF-IDF vectorizers on training data only.
6. Train Logistic Regression and/or a Support Vector Machine.
7. Evaluate on unseen test data and predict sentiment for new sentences.

| Original text | Clean text | Expected label |
|---|---|---|
| This product is AMAZING! | this product is amazing | Positive |
| Very bad service!!! | very bad service | Negative |
| I enjoyed this movie. | i enjoyed this movie | Positive |

Bag of Words represents word counts, whereas TF-IDF weights terms by their importance relative to the corpus. Neither representation inherently captures full contextual meaning. Logistic Regression learns a linear classification model; SVM seeks a separating decision boundary.

### Evaluation

| Metric | Formula |
|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1-score | 2 × Precision × Recall / (Precision + Recall) |

Actual classifier scores and confusion matrices should be taken from the executed notebook. Example predictions above are expected labels, not measured outputs.

### Challenges and learning outcomes
An initial load produced 2,748 records. Inspection of the IMDb file identified 1,000 valid labelled records, helping diagnose the parsing issue. Other challenges included missing packages, encoding errors and incorrect file paths. This lab develops skills in data validation, preprocessing, feature extraction and supervised evaluation.

## Lab 02 — AI in Everyday Challenges

### Objective
Use an LLM as a product-development partner to solve everyday university student problems through creative ideation and prompt engineering.

| Group | Challenge | Proposed product |
|---|---|---|
| 1 | Forgetful student | SmartPack AI |
| 2 | Distracted student | FocusMate AI |
| 3 | Food waster | FoodSave AI |
| 4 | Dehydrated student | HydroMate AI |
| 5 | Busy student | CampusPlanner AI |
| 6 | Plastic problem | EcoCampus AI |
| 7 | Overloaded student | CarrySmart AI |
| 8 | Budget-challenged student | StudentBudget AI |

### Selected concept: Group 3 — FoodSave AI
FoodSave AI is a proposed food management and sharing application for students, hostel residents and campus cafeterias. It aims to reduce food waste and improve access to affordable meals.

**Features:** food inventory, expiry reminders, leftover recipe suggestions, food sharing, affordable meal discovery and waste tracking.

**Example prompt:** Act as an AI product designer. Design an application that helps university students reduce food waste, manage leftovers and find affordable meals.

### Illustrative interface mock-up

```text
+---------------------------------------+
| FoodSave AI                           |
| Save food. Save money.                |
|---------------------------------------|
| Inventory: Bread, Milk, Rice          |
| Expiry reminders                      |
| [AI Recipes]       [Share Food]       |
| Ask FoodSave AI...                    |
+---------------------------------------+
```

The LLM supports brainstorming, feature selection and interface planning. Food safety advice must be checked against reliable storage guidance; the application cannot independently establish whether food is safe. Personal data and food-sharing information require appropriate privacy safeguards.

## Lab 03 — Tiny Transformer

### Objective
Develop a lightweight autoregressive Transformer using the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories).

### Methodology
Explore story lengths and structure, select a small subset, tokenize text, create shifted input/target sequences, initialize the model and train using cross-entropy loss and backpropagation. AdamW is a suitable optimizer. Monitor training and validation loss, calculate perplexity, generate stories, experiment with model settings and save the weights, vocabulary and configuration. Gradio can provide an optional chat interface.

For example, input `HELL` has target `ELLO` in the sequence `HELLO`.

```mermaid
flowchart TD
 A[Input tokens] --> B[Token and positional embeddings]
 B --> C[Masked multi-head self-attention]
 C --> D[Residual connection and layer normalization]
 D --> E[Feed-forward network]
 E --> F[Residual connection and layer normalization]
 F --> G[Output projection]
 G --> H[Next-token probabilities]
```

Masked attention prevents access to future tokens. Multiple attention heads learn different relationships; residual connections and normalization support stable training.

### Recorded training results

| Epoch | Training loss | Validation loss | Perplexity |
|---:|---:|---:|---:|
| 1 | 2.3244 | 2.3343 | 10.32 |
| 2 | 2.1633 | 2.1585 | 8.66 |
| 3 | 1.9039 | 1.8928 | 6.64 |
| 4 | 1.7348 | 1.6919 | 5.43 |

Perplexity = exp(validation loss). Training loss decreased by approximately 25.4% and validation loss by 27.5% across the four recorded epochs. Later epochs are not verified.

A generation attempt beginning with `One day in a forest` produced incoherent characters and unknown tokens. Lower loss therefore did not guarantee coherent stories. Potential improvements include more training, better tokenization, tuning temperature and top-k sampling, adjusting attention heads and layers, and using dropout or learning-rate scheduling. Comparative experiments are needed to establish their effects.

## Lab 04 — LoRA and QLoRA

### Objective
Adapt a small instruction-tuned language model to a specific domain using parameter-efficient supervised fine-tuning.

### Hardware and tools
Recorded GPU: NVIDIA GeForce RTX 2050. PyTorch reported CUDA unavailable, so CPU-compatible training was considered. GPU memory was not verified. GPUs accelerate parallel matrix operations and backpropagation.

Required libraries: `transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes`, and PyTorch. Candidate models: Qwen2.5-0.5B-Instruct and SmolLM2-360M-Instruct. The smaller SmolLM2 is a proposed CPU-friendly choice.

### Proposed training dataset
The following 30 examples describe a fictional computer shop, not verified commercial policies.

| Question | Answer |
|---|---|
| What products do you sell? | Laptops, desktops and accessories. |
| Do you sell gaming laptops? | Yes. |
| Do you sell keyboards? | Wired and wireless keyboards are available. |
| Do you sell mice? | Gaming and office mice are available. |
| Can I upgrade RAM? | Yes, subject to compatibility. |
| Do you sell SSDs? | SATA and NVMe SSDs are available. |
| Do you sell monitors? | Office and gaming monitors are available. |
| Can you repair laptops? | Laptop repair is available. |
| Do you install Windows? | Licensed installation is supported. |
| Do you sell graphics cards? | Selected graphics cards are available. |
| Can I build a custom PC? | Custom assembly is available. |
| Do you sell chargers? | Compatible chargers are available. |
| Do you provide delivery? | Yes. |
| Can I pay by card? | Yes. |
| Can I pay in cash? | Yes. |
| Do products have warranties? | Coverage depends on the product. |
| Do you sell headphones? | Wired and wireless models are available. |
| Do you sell printers? | Selected models are available. |
| Can you replace laptop batteries? | Compatible batteries can be installed. |
| Do you sell USB drives? | Various capacities are available. |
| Do you sell external drives? | External storage is available. |
| Can you clean my computer? | Computer cleaning is available. |
| Do you provide technical support? | Yes. |
| Can students purchase laptops? | Yes. |
| Do you sell webcams? | Yes. |
| Do you sell routers? | Selected routers are available. |
| Can I upgrade my desktop? | Compatible components can be upgraded. |
| Do you sell cooling fans? | Yes. |
| Can you diagnose hardware problems? | Diagnostic services are available. |
| Can I request a quotation? | Quotations are available on request. |

### Fine-tuning methodology
LoRA freezes the base weights and learns low-rank adapter matrices: `W' = W + (alpha/r)BA`. QLoRA combines adapters with a quantized, typically 4-bit, frozen base model. Standard LoRA is a more straightforward proposed alternative when CUDA is unavailable.

Use TRL SFTTrainer with the model's chat template. Suggested initial settings: rank 8, alpha 16, dropout 0.05, batch size 1, three epochs and learning rate 0.0002. These settings are proposals, not confirmed run parameters.

| Test question | Desired adapted behavior |
|---|---|
| Do you sell SSDs? | Shop-specific availability |
| Can I upgrade my RAM? | Compatibility-based response |
| Can I request a quotation? | Direct quotation guidance |
| Can you install a new motherboard? | Relevant custom PC support (unseen) |
| Can I exchange a faulty monitor? | Avoid inventing a return policy (unseen) |

Test the original and adapted model with identical prompts and generation settings. Compare correctness, relevance and unsupported claims. Actual before/after outputs and training results remain unverified. A 30-record dataset risks overfitting and limited generalization.

## Lab 05 — RAG Architecture

### Objective
Develop a university knowledge assistant that retrieves information from PDF documents before generating answers. Support multiple PDFs and user uploads through a Streamlit interface.

### Technology stack
Python 3.12, LangChain, Ollama, Llama 3.2 3B, Qwen3 Embedding 0.6B, ChromaDB, PyMuPDF and Streamlit.

```mermaid
flowchart LR
 A[University PDFs] --> B[Load and chunk]
 B --> C[Qwen3 embeddings]
 C --> D[(ChromaDB)]
 E[User question] --> F[Query embedding]
 F --> G[Similarity retrieval]
 D --> G
 G --> H[Retrieved context]
 H --> I[Llama 3.2 3B]
 I --> J[Grounded answer]
```

The ingestion script (`ingest.py`) extracts text, creates chunks and stores embeddings. The query pipeline (`rag_pipeline.py`) retrieves relevant chunks and passes them to the model. The interface (`app.py`) supports questions and document uploads. RAG can update external knowledge without retraining model weights.

### Advanced RAG group activity

| Group | Approach | Purpose |
|---|---|---|
| 1 | Hybrid retrieval and reranking | BM25, dense retrieval and rank fusion |
| 2 | Hierarchical RAG | Section-based and parent-child retrieval |
| 3 | Corrective RAG | Evidence checks and retrieval retries |
| 4 | Knowledge Graph RAG | Entity relationships and multi-hop queries |
| 5 | Multilingual RAG | English, Sinhala and Tamil retrieval |

### Selected project: Group 5 — Multilingual University RAG
Compare direct multilingual embeddings, translation into English before retrieval, and cross-lingual retrieval against a basic RAG baseline.

| Language | Example question |
|---|---|
| English | What is Computer Science? |
| Sinhala | පරිගණක විද්‍යාව යනු කුමක්ද? |
| Tamil | கணினி அறிவியல் என்றால் என்ன? |
| English | What are the main subjects in Computer Science? |
| Sinhala | පරිගණක විද්‍යා පාඨමාලාවේ ප්‍රධාන විෂයයන් මොනවාද? |
| Tamil | கணினி அறிவியல் பாடநெறியின் முக்கிய பாடங்கள் யாவை? |

Reference answers and supporting pages should be verified against the university documents. The lab handout illustrates subjects including Programming in C, Algorithms and Data Structures and Database Management Systems.

Evaluation metrics: Recall@5, Mean Reciprocal Rank, answer correctness, faithfulness, latency and response-language accuracy. No measured multilingual comparison scores are available. Direct retrieval avoids translation overhead, whereas translation may help English-only collections but can distort academic terminology.

Challenges included missing project files, ChromaDB initialization failures and vector database generation errors. The application should abstain when evidence is insufficient.

## Lab 06 — Tool-Using AI Agents

### Objective
Build an intelligent agent that selects tools, maintains memory, retrieves university information and automates administrative workflows.

### Part A — Calculator and multiple tools
Use Ollama, LangChain, PyAutoGUI and PyGetWindow. Initialize the model, define and register tools, implement the agent execution loop, execute selected tools and return results.

| Test query | Tool | Expected result |
|---|---|---|
| Calculate 25 × 4 | Calculator | 100 |
| What is the date today? | Date/time | Current system date |
| Open Notepad and write Hello Students | Notepad | Opens and inserts text |
| Find all PDF files in D:\MSC AI | File search | Matching paths |
| Create test.txt in D:\MSC AI with Hello World | File creation | Requested file and content |
| Show my computer specifications | System information | OS, CPU and memory |

The mathematical result is correct; actual GUI execution and file operations require local verification.

### Part B — Agent memory
Short-term memory maintains recent conversation, working memory holds task information, and SQLite provides persistent long-term storage. For example, after a user says `My name is Alex`, a memory-enabled agent should retrieve `Alex` when asked for the name later. Store only appropriate user information.

### Part C — RAG-powered agent
Register calculator, memory search and university knowledge retrieval tools. The agent routes academic questions to RAG and arithmetic questions to the calculator. A recorded attempt to retrieve the Faculty of Computing email address returned that it was not found in the search results. This demonstrates appropriate abstention when evidence is unavailable.

### Part D — Google Calendar
Enable the Calendar API and configure OAuth. Provide tools for retrieving events, checking availability and creating events after user approval. Confirm dates, time zones and event details before execution. Report success only after API confirmation.

### Part E — n8n workflow automation
Run n8n locally using Docker:

```powershell
docker volume create n8n_data
docker run -d --name n8n --restart unless-stopped -p 5678:5678 -e GENERIC_TIMEZONE=Asia/Colombo -e TZ=Asia/Colombo -e N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS=true -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```

Open `http://localhost:5678/`. From the container, configure Ollama at `http://host.docker.internal:11434` where supported. Test a manual trigger and Edit Fields workflow before adding an AI Agent.

```mermaid
flowchart TD
 A[Chat trigger] --> B[AI Agent]
 B --- C[Ollama chat model]
 B --- D[Simple memory]
 B --- E[Calendar get events]
 B --- F[Calendar create event]
 B --- G[University RAG]
 B --- H[Google Sheets]
 B --- I[Google Docs]
 B --- J[Gmail]
```

The calendar workflow is based on the lab handout; the additional tools represent the proposed final exercise.

### Final exercise — Intelligent University Assistant
The proposed system receives chat requests, retrieves university information, checks calendar availability, creates approved events, reads and updates authorized student records in Google Sheets, generates documents using Google Docs and sends approved Gmail notifications.

Additional workflow concepts include weather notifications, GitHub activity monitoring, currency monitoring, multi-agent assistants and automated research monitoring. Live integration and execution results are not verified here.

Security requirements include OAuth credential protection, least-privilege permissions, input validation, user approval for consequential actions and safe handling of student records.

## Setup and repository organization

Suggested folder structure (adjust to match actual repository names):

```text
PUSL3205-Practical-Portfolio/
├── README.md
├── .gitignore
├── Lab-01-Sentiment-Analysis/
├── Lab-02-AI-Everyday-Challenges/
├── Lab-03-Tiny-Transformer/
├── Lab-04-LLM-Fine-Tuning/
├── Lab-05-RAG-Architecture/
└── Lab-06-AI-Agents/
```

Each lab folder should contain its notebook or source code, dependencies, dataset links or permitted datasets, and genuine results/screenshots.

Example Windows PowerShell setup for the RAG lab, from its project directory:

```powershell
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install langchain langchain-community langchain-ollama langchain-chroma chromadb streamlit pymupdf python-docx sentence-transformers python-dotenv
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
pip freeze > requirements.txt
python ingest.py
streamlit run app.py
```

These commands assume Python, Ollama and the corresponding project scripts are installed or present. Other labs have separate dependencies.

Suggested `.gitignore` entries:

```gitignore
rag_env/
llm_env/
venv/
.venv/
__pycache__/
.ipynb_checkpoints/
.env
credentials.json
token.json
chroma_db/
*.pth
*.safetensors
```

Keep required model configurations and instructions for reproducing excluded files. Do not publish private student records, OAuth secrets or unauthorized documents.

## Conclusion

The six practical sessions build a foundation in NLP, supervised learning, generative AI, Transformer architecture, model adaptation, document-grounded retrieval and intelligent workflow automation. Traditional ML is useful for classification, fine-tuning adapts model behavior, RAG provides external knowledge, and agents enable tool execution. Key trade-offs include computational cost, retrieval quality, hallucination risk, privacy and reliability. Future work should complete missing evaluations, improve GPU compatibility, expand datasets and verify agent integrations.

## References

- PUSL 3205 — Large Language Models and Generative AI, Lab Sheets 01–06 (module materials).
- [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences)
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Eldan and Li (2023), [TinyStories](https://arxiv.org/abs/2305.07759).
- Hu et al. (2022), [LoRA](https://arxiv.org/abs/2106.09685).
- Dettmers et al. (2023), [QLoRA](https://arxiv.org/abs/2305.14314).
- Lewis et al. (2020), [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401).
- [Hugging Face](https://huggingface.co/docs/transformers/) · [PyTorch](https://pytorch.org/docs/) · [LangChain](https://docs.langchain.com/) · [Ollama](https://docs.ollama.com/) · [ChromaDB](https://docs.trychroma.com/) · [Streamlit](https://docs.streamlit.io/) · [n8n](https://docs.n8n.io/) · [Google Calendar API](https://developers.google.com/workspace/calendar/api/)
