# BookBuddy: AI-Powered Textbook Learning Assistant

BookBuddy is a local-first educational application designed to simplify academic study using Retrieval-Augmented Generation (RAG) and locally hosted Large Language Models (LLMs). Instead of manually searching through lengthy chapters or relying on rigid keyword lookups, students can query their textbooks in natural language, receive context-grounded answers with verifiable source excerpts, and generate simplified breakdowns of complex academic prose—entirely offline and free from paid cloud API dependencies.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Key Features](#key-features)
- [Application Screenshots](#application-screenshots)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [How RAG Works in BookBuddy](#how-rag-works-in-bookbuddy)
- [Technical Implementation](#technical-implementation)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Important Notes](#important-notes)
- [Future Enhancements](#future-enhancements)
- [Learning Outcomes](#learning-outcomes)
- [Author](#author)

---

## Project Overview

BookBuddy converts static textbook files into an interactive study workspace. When a textbook is loaded, the system extracts the raw text, splits it into overlapping semantic segments, generates dense vector embeddings, and indexes them locally.

When a student asks a question, BookBuddy embeds the query into the same vector space and retrieves the most contextually relevant passages using cosine similarity. Those retrieved passages are injected into a structured prompt and passed to a local LLM running via Ollama. The model generates a direct, accurate response grounded strictly in the textbook's content. Beyond Q&A, BookBuddy includes a paragraph simplification tool, a built-in textbook reader, and organized study notes to support end-to-end exam preparation.

---

## Problem Statement

Studying from dense academic textbooks presents several recurring challenges for students:

- **Time-Consuming Navigation:** Locating specific concepts, formulas, or definitions across hundreds of pages slows down active study sessions.
- **Limitations of Keyword Search:** Standard text search (`Ctrl+F`) relies on exact string matching. If a student's question uses different phrasing or synonyms than the author, relevant sections are missed.
- **High Conceptual Density:** Textbooks frequently introduce unfamiliar terminology and multi-layered explanations that are difficult to parse on a first read.
- **Fragmented Context:** Understanding an advanced topic often requires cross-referencing foundational definitions introduced in earlier chapters.
- **Cloud API Barriers:** Many AI study tools require paid API keys, stable high-speed internet, and uploading copyrighted or personal study materials to third-party servers.

BookBuddy solves these bottlenecks by combining local semantic search with privacy-preserving, on-device language model inference.

---

## Objectives

1. **Interactive Textbook Exploration:** Build a responsive application that allows students to query academic material conversationally.
2. **Semantic Retrieval:** Implement vector-based similarity search to locate conceptually relevant passages regardless of exact wording.
3. **Context-Grounded Generation:** Ensure all AI-generated responses rely strictly on retrieved textbook passages to minimize factual hallucinations.
4. **Multi-Format Study Support:** Provide dedicated workflows for subjective Q&A, multiple-choice question (MCQ) solving, and paragraph simplification.
5. **Local-First Execution:** Utilize Ollama for local LLM inference, eliminating API costs, rate limits, and external data transmission.
6. **Practical RAG Architecture:** Demonstrate a clean, modular implementation of an end-to-end Retrieval-Augmented Generation pipeline.

---

## Key Features

### 1. Textbook Question Answering
Students can ask open-ended or targeted questions in natural language. BookBuddy retrieves the top matching passages from the indexed textbook and synthesizes a clear, focused answer.

### 2. Semantic Search and Context Retrieval
Rather than matching surface keywords, BookBuddy encodes text chunks and user queries into high-dimensional embeddings and ranks relevance using cosine similarity.

### 3. Multiple-Choice Question (MCQ) Answering
Supports evaluating MCQ prompts along with their answer choices against retrieved textbook context, identifying the correct option and explaining why it applies.

### 4. Subjective Question Answering
Generates structured, descriptive explanations suitable for exam preparation, conceptual review, and long-form study questions.

### 5. Answer with Source Attribution
Displays the exact textbook excerpts retrieved during the search step alongside the generated response, allowing students to verify claims and read surrounding context.

### 6. Paragraph Explanation
Allows students to paste dense, technical, or jargon-heavy textbook paragraphs into a dedicated module to receive plain-language, step-by-step simplifications.

### 7. Integrated Textbook Reader
Provides direct access to browse and read the uploaded textbook content within the application interface without switching between external PDF viewers.

### 8. Study Notes
Includes dedicated access to structured study notes to streamline quick revision and topic-by-topic review.

### 9. Local AI Processing via Ollama
Runs language model inference directly on the user's machine through Ollama, ensuring full offline functionality, zero recurring API costs, and complete data privacy.

---

## Application Screenshots

| Home & Textbook Reader | Question Answering with Sources | Paragraph Explanation |
| :---: | :---: | :---: |
| ![Reader](docs/screenshots/reader.png) | ![QA](docs/screenshots/qa.png) | ![Explainer](docs/screenshots/explainer.png) |

---

## Technology Stack

| Layer | Technology / Tool | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core application logic and pipeline orchestration |
| **User Interface** | Streamlit *(or Flask / React)* | Interactive web interface for Q&A, reader, and notes |
| **Local LLM Runtime** | Ollama | Local inference server for open-weight LLMs (e.g., Llama 3, Mistral, Gemma) |
| **Embedding Model** | Sentence-Transformers / Ollama Embeddings | Generating dense vector representations of text chunks |
| **Similarity Search** | NumPy / FAISS / ChromaDB | Cosine similarity computation and vector indexing |
| **Document Processing** | PyPDF / pdfplumber | Extracting and cleaning text from PDF textbooks |

---

## System Architecture

```text
+-----------------------------------------------------------------------+
|                        1. DOCUMENT INGESTION                          |
|  [Textbook PDF / Notes] ---> [Text Extraction] ---> [Text Chunking]   |
+-----------------------------------------------------------------------+
                                                           |
                                                           v
+-----------------------------------------------------------------------+
|                        2. VECTOR INDEXING                             |
|  [Text Chunks] ---> [Embedding Model] ---> [Local Vector Store/Index] |
+-----------------------------------------------------------------------+
                                                           ^
                                                           | (Cosine Similarity)
+-----------------------------------------------------------------------+
|                        3. RETRIEVAL & GENERATION                      |
|  [Student Input] ---> [Query Embedding] ---> [Top-K Source Passages]  |
|                                                          |            |
|                                                          v            |
|  [Grounded Answer + Citations] <--- [Local LLM (Ollama)] <--- [Prompt]|
+-----------------------------------------------------------------------+
```

---

## How RAG Works in BookBuddy

BookBuddy separates knowledge storage from language generation through a four-stage pipeline:

1. **Document Chunking:** Textbooks are too large to fit into a single LLM context window. BookBuddy splits extracted text into smaller, uniform segments (typically 500–1,000 characters) with a slight character overlap so sentences split across boundaries retain their context.
2. **Embedding Generation:** Each text chunk is passed through an embedding model, mapping its semantic meaning to a numerical vector. These vectors are saved locally so textbooks only need to be indexed once.
3. **Semantic Retrieval:** When a user submits a question, the query is converted into a vector using the same embedding model. BookBuddy calculates the cosine similarity between the query vector and every stored chunk vector:

$$\text{Cosine Similarity}(A, B) = \frac{A \cdot B}{\Vert{}A\Vert{} \Vert{}B\Vert{}}$$

   The chunks with the highest similarity scores are selected as the supporting context.
4. **Context-Augmented Prompting:** The retrieved passages and the user's query are assembled into a constrained prompt template instructing the Ollama model to answer using only the provided excerpts. This grounds the output in the textbook and prevents unsupported speculation.

---

## Technical Implementation

- **Chunking Strategy:** Recursive character or sentence-aware splitting ensures paragraphs remain intact while staying within optimal token limits for both the embedding model and the LLM.
- **Prompt Isolation:** System prompts explicitly separate *Question Answering*, *MCQ Evaluation*, and *Paragraph Simplification* tasks so the model formats its output appropriately for each study mode.
- **Local Ollama Integration:** Communicates with Ollama's local REST endpoint (`http://localhost:11434/api/generate` or `/api/chat`) via standard HTTP requests or the official `ollama` Python client, keeping latency predictable and avoiding external network calls.
- **Persistent Vector Caching:** Generated embeddings and chunk metadata are serialized to disk so subsequent sessions load immediately without re-processing the textbook.

---

## Project Structure

```text
BookBuddy/
├── data/
│   ├── textbooks/          # Source textbook PDFs
│   └── notes/              # Supplementary study notes
├── vector_store/           # Cached embeddings and chunk metadata
├── src/
│   ├── document_loader.py  # PDF text extraction and preprocessing
│   ├── text_splitter.py    # Overlapping chunk generation
│   ├── embedder.py         # Embedding model wrapper and vector index
│   ├── retriever.py        # Cosine similarity search and top-k ranking
│   ├── llm_service.py      # Ollama connection and prompt templates
│   └── config.py           # Model names, chunk sizes, and path settings
├── docs/
│   └── screenshots/        # UI screenshots for documentation
├── app.py                  # Main application entry point
├── requirements.txt        # Python package dependencies
└── README.md               # Project documentation
```

---

## Installation and Setup

### Prerequisites

- **Python:** Version 3.10 or higher
- **Ollama:** Installed locally from [ollama.com](https://ollama.com/)
- **System Memory:** At least 8 GB RAM (16 GB recommended for 7B–8B parameter models)

### Step 1: Clone the Repository

```bash
git clone [https://github.com/your-username/bookbuddy.git](https://github.com/your-username/bookbuddy.git)
cd bookbuddy
```

### Step 2: Set Up a Python Virtual Environment

```bash
python -m venv venv

# Activate on Linux/macOS:
source venv/bin/activate

# Activate on Windows:
venv\Scripts\activate
```

### Step 3: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download a Local Language Model via Ollama

Start Ollama and pull the model configured in your application (for example, `llama3` or `mistral`):

```bash
ollama pull llama3
```

If using an Ollama embedding model (such as `nomic-embed-text`), pull it as well:

```bash
ollama pull nomic-embed-text
```

---

## Running the Application

1. **Verify Ollama is Running:**
   Ensure the Ollama background service is active on `http://localhost:11434`. If not, start it manually:
   ```bash
   ollama serve
   ```

2. **Start BookBuddy:**
   Run the main application file:
   ```bash
   streamlit run app.py
   ```
   *(If built with Flask or FastAPI, run `python app.py` instead.)*

3. **Access the Interface:**
   Open a web browser and go to `http://localhost:8501` (or the port displayed in your terminal).

4. **Using the Workspace:**
   - Select or upload a textbook PDF to generate its vector index.
   - Use **Question Answering** to ask subjective or multiple-choice questions and inspect the retrieved source passages.
   - Use **Paragraph Explanation** to paste complex passages for simplified breakdowns.
   - Switch to **Textbook Reader** or **Study Notes** for direct reading and revision.

---

## Important Notes

- **Initial Indexing Time:** Large textbooks (500+ pages) require extra processing time during the first upload while text is extracted and embedded. Once cached, subsequent queries execute within seconds.
- **Hardware Performance:** Response generation speed depends on local CPU/GPU hardware. Running quantized 7B or 8B models (e.g., `llama3:8b` or `mistral:7b`) offers the best balance between speed and comprehension on consumer laptops.
- **Scope of Answers:** BookBuddy is designed to answer based on the loaded textbook. Queries unrelated to the indexed material will either indicate insufficient context or rely strictly on the closest available passages.
- **Scanned PDFs:** Text extraction works best on digitally generated PDFs. Scanned image-only PDFs require OCR preprocessing before ingestion.

---

## Future Enhancements

- **Multi-Textbook Querying:** Allow students to index multiple reference books and retrieve cross-referenced answers across all sources simultaneously.
- **Automated Quiz & Flashcard Generator:** Generate chapter-wise practice tests and active-recall flashcards directly from indexed sections.
- **Hybrid Search (BM25 + Dense Vectors):** Combine lexical keyword scoring with semantic embeddings to improve accuracy on exact formulas, dates, and proper nouns.
- **Page & Chapter Citation Metadata:** Display exact page numbers and chapter headings alongside retrieved source snippets.
- **Session Export:** Export Q&A histories and simplified explanations into downloadable Markdown or PDF revision sheets.

---

## Learning Outcomes

- **End-to-End RAG Implementation:** Gained hands-on experience designing document ingestion, chunking, embedding, retrieval, and generation pipelines.
- **Vector Similarity Search:** Applied dense text embeddings and cosine similarity to solve semantic retrieval problems.
- **Local LLM Deployment:** Configured and integrated local open-weight models using Ollama without relying on proprietary cloud infrastructure.
- **Prompt Engineering for Grounding:** Designed structured prompts to enforce source adherence, support distinct Q&A formats, and minimize hallucinations.
- **Full-Stack AI Application Design:** Built a cohesive, user-focused educational tool combining document viewing, note management, and AI assistance.

---

## Author

**[Your Name]**  
- **GitHub:** [github.com/your-username](https://github.com/your-username)  
- **LinkedIn:** [linkedin.com/in/your-profile](https://linkedin.com/in/your-profile)  
- **Email:** your.email@example.com
