\# BookBuddy – AI-Powered Textbook Learning Assistant



BookBuddy is an AI-powered learning application that helps students understand academic textbooks through intelligent question answering and paragraph explanations.



Students can ask questions based on textbook content, receive context-aware answers, and simplify difficult paragraphs using locally running AI models.



\## Features



\- \*\*Textbook Question Answering:\*\* Ask questions and receive answers based on textbook content.

\- \*\*Context Retrieval:\*\* Retrieves relevant textbook passages using semantic similarity search.

\- \*\*MCQ Question Answering:\*\* Helps students get answers to multiple-choice questions.

\- \*\*Subjective Question Answering:\*\* Provides answers to descriptive questions based on textbook content.

\- \*\*Paragraph Explanation:\*\* Paste a difficult textbook paragraph and get a simplified explanation.

\- \*\*Source-Based Responses:\*\* Uses retrieved textbook content to provide relevant context for answers.

\- \*\*Local AI Processing:\*\* Uses locally running AI models through Ollama.



\## Screenshots



\### 1. Homepage

!\[Homepage](screenshots/01\_homepage.png)



\### 2. Answer with Sources

!\[Answer with Sources](screenshots/02\_answer\_with\_sources.png)



\### 3. MCQ Question Answering

!\[MCQ Question Answering](screenshots/03\_QAmcq.png)



\### 4. Subjective Question Answering

!\[Subjective Question Answering](screenshots/04\_QA\_Subjective.png)



\### 5. Textbook Reader

!\[Textbook Reader](screenshots/05\_Textbook.png)



\### 6. Paragraph Explanation

!\[Paragraph Explanation](screenshots/06\_paragraph\_explanation.png)



\### 7. Study Notes

!\[Study Notes](screenshots/07\_study\_notes.png)



\## Technology Stack



\- \*\*Frontend:\*\* Streamlit

\- \*\*Programming Language:\*\* Python

\- \*\*Language Model:\*\* Qwen2.5:3B

\- \*\*Embedding Model:\*\* nomic-embed-text

\- \*\*Local Model Runtime:\*\* Ollama

\- \*\*Similarity Search:\*\* NumPy and Cosine Similarity

\- \*\*Data Storage:\*\* JSON and text files



\## How It Works



1\. Textbook PDFs are processed to extract their content.

2\. Extracted text is divided into smaller chunks.

3\. The embedding model converts text chunks into numerical vectors.

4\. When a student asks a question, the application converts it into an embedding.

5\. Cosine similarity identifies the most relevant textbook chunks.

6\. Retrieved context is passed to Qwen2.5:3B to generate an answer.



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd BookBuddy

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



\### 3. Activate the virtual environment



\*\*Windows:\*\*



```bash

.venv\\Scripts\\activate

```



\### 4. Install dependencies



```bash

pip install -r requirements.txt

```



\### 5. Install and run Ollama models



```bash

ollama pull qwen2.5:3b

ollama pull nomic-embed-text

```



Make sure Ollama is running locally.



\### 6. Run the application



```bash

streamlit run app.py

```



\## Note



\- Ollama must be installed and running locally.

\- The required textbook PDFs and generated data files may need to be provided separately.

\- The application uses local models for embedding generation and answer generation.



\## Author



Developed as an academic project to make textbook learning easier through locally running AI and Retrieval-Augmented Generation (RAG).

