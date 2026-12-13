import base64
import html
import json
import re
from pathlib import Path

import numpy as np
import ollama
import streamlit as st
from streamlit_pdf_viewer import pdf_viewer

# -------------------- APP CONFIG --------------------
st.set_page_config(
    page_title="BookBuddy | AI-Powered Science Study Hub",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
PDF_DIR = ROOT / "data" / "raw" / "gecu1dd"
EXTRACTED_DIR = ROOT / "data" / "extracted"
DATA_PATH = EXTRACTED_DIR / "embeddings.json"
NOTES_DIR = ROOT / "data" / "notes"
NOTES_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5:3b"

CHAPTERS = {
    "01  The Ever-Evolving World of Science": "gecu101_cleaned.txt",
    "02  Nature — Our Science Laboratory": "gecu102_cleaned.txt",
    "03  Electricity: Circuits and their Components": "gecu103_cleaned.txt",
    "04  The World of Metals and Non-metals": "gecu104_cleaned.txt",
    "05  Changes Around Us: Physical and Chemical": "gecu105_cleaned.txt",
    "06  Adolescence: A Stage of Growth and Change": "gecu106_cleaned.txt",
    "07  Heat Transfer in Nature": "gecu107_cleaned.txt",
    "08  Measurement of Time and Motion": "gecu108_cleaned.txt",
    "09  Life Processes in Animals": "gecu109_cleaned.txt",
    "10  Life Processes in Plants": "gecu110_cleaned.txt",
    "11  Light: Shadows and Reflections": "gecu111_cleaned.txt",
    "12  Earth, Moon, and the Sun": "gecu112_cleaned.txt",
}

# -------------------- CUSTOM CSS & THEMING --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');

:root {
    --emerald-deep: #112a23;
    --emerald-mid: #1b4332;
    --sage-accent: #2d6a4f;
    --sage-light: #d8f3dc;
    --sand-cream: #f4efe6;
    --paper-warm: #faf7f2;
    --terracotta: #d97757;
    --ink-main: #1c2520;
    --ink-subtle: #526359;
    --border-color: #e2dcd2;
    --card-shadow: 0 8px 24px -8px rgba(17, 42, 35, 0.06);
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: var(--ink-main);
}

.stApp {
    background: radial-gradient(circle at 10% 20%, #f7f4ee 0%, #efebe0 100%);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1300px;
    padding: 1.2rem 2.0rem 2.5rem;
}

h1, h2, h3, h4 {
    font-family: 'Outfit', sans-serif !important;
    color: var(--emerald-deep);
    font-weight: 700;
}

.header-container {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1rem;
}

.brand-wrapper {
    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-logo-svg {
    width: 40px;
    height: 40px;
}

.brand-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    color: var(--emerald-deep);
    margin: 0;
    line-height: 1;
}

.brand-subtitle {
    font-size: 0.75rem;
    color: var(--terracotta);
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-top: 2px;
}

.hero-card {
    background: linear-gradient(135deg, var(--emerald-deep) 0%, var(--emerald-mid) 100%);
    border-radius: 16px;
    padding: 24px 32px;
    color: #ffffff;
    box-shadow: 0 12px 30px rgba(11, 31, 25, 0.15);
    margin-bottom: 1.5rem;
}

.hero-kicker {
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    font-weight: 800;
    color: var(--sage-light);
    margin-bottom: 0.3rem;
}

.hero-card h1 {
    color: #ffffff !important;
    font-size: clamp(1.8rem, 3vw, 2.6rem);
    line-height: 1.15;
    margin: 0.3rem 0 0.6rem 0;
}

.hero-card p {
    font-size: 0.95rem;
    color: rgba(255, 255, 255, 0.85);
    margin: 0;
}

div[data-testid="stTabs"] {
    margin-top: 0.8rem;
}

div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: rgba(226, 220, 210, 0.5);
    padding: 5px;
    border-radius: 12px;
}

div[data-testid="stTabs"] button {
    font-family: 'Outfit', sans-serif;
    font-size: 0.95rem;
    font-weight: 600;
    padding: 8px 18px;
    border-radius: 8px;
    color: var(--ink-subtle);
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    background: #ffffff;
    color: var(--emerald-deep);
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

.question-card {
    background: #ffffff;
    border: 1px solid var(--border-color);
    border-left: 4px solid var(--terracotta);
    border-radius: 12px;
    padding: 14px 18px;
    margin: 10px 0;
    box-shadow: var(--card-shadow);
}

.notes-meta-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #ffffff;
    border: 1px solid var(--border-color);
    padding: 10px 16px;
    border-radius: 10px;
    margin-bottom: 1rem;
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--ink-subtle);
}

div.stButton > button {
    border-radius: 8px;
    min-height: 38px;
    font-weight: 700;
    font-size: 0.9rem;
}

div.stButton > button[kind="primary"] {
    background: var(--emerald-deep);
    border-color: var(--emerald-deep);
    color: #ffffff;
}

div[data-testid="stTextArea"] textarea, div[data-testid="stSelectbox"] > div {
    border-radius: 10px;
    background: #ffffff;
    border: 1px solid var(--border-color);
}

footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# -------------------- BRAND HEADER --------------------
st.markdown("""
<div class="header-container">
    <div class="brand-wrapper">
        <svg class="brand-logo-svg" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect width="64" height="64" rx="14" fill="#112A23"/>
            <path d="M18 44V22C18 20.3431 19.3431 19 21 19H30C31.6569 19 33 20.3431 33 22V44M18 44C18 41.7909 19.7909 40 22 40H33M18 44H33" stroke="#D8F3DC" stroke-width="2.5" stroke-linecap="round"/>
            <path d="M46 44V22C46 20.3431 44.6569 19 43 19H34C32.3431 19 31 20.3431 31 22V44M46 44C46 41.7909 44.2091 40 42 40H31M46 44H31" stroke="#D8F3DC" stroke-width="2.5" stroke-linecap="round"/>
            <path d="M32 24L32 14M32 14L28 18M32 14L36 18" stroke="#D97757" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <div>
            <div class="brand-title">BookBuddy</div>
            <div class="brand-subtitle">Study Space</div>
        </div>
    </div>
</div>

<div class="hero-card">
  <div class="hero-kicker">Focused Student Workspace</div>
  <h1>Understand concepts.<br>Prepare with confidence.</h1>
  <p>Query your textbook, practice chapters, read materials, and maintain compact smart notes.</p>
</div>
""", unsafe_allow_html=True)


# -------------------- DATA HELPERS --------------------
@st.cache_data
def load_chunks():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Could not find embeddings file: {DATA_PATH}")
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_chapter_text(filename):
    path = EXTRACTED_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Could not find extracted chapter: {path}")
    return path.read_text(encoding="utf-8", errors="replace")


def embed_text(text):
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return np.asarray(response["embedding"], dtype=np.float32)


def retrieve(question, chunks, chapter_file=None, top_k=4):
    query_vector = embed_text(question)
    valid_chunks, vectors = [], []

    for chunk in chunks:
        if chapter_file and Path(chunk.get("source", "")).name != chapter_file:
            continue
        vector = chunk.get("embedding", [])
        if len(vector) != len(query_vector):
            continue
        valid_chunks.append(chunk)
        vectors.append(vector)

    if not vectors:
        return []

    matrix = np.asarray(vectors, dtype=np.float32)
    denominators = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
    similarities = np.divide(
        matrix @ query_vector,
        denominators,
        out=np.zeros_like(denominators),
        where=denominators != 0,
    )
    indices = np.argsort(similarities)[::-1][:top_k]
    return [valid_chunks[i] for i in indices]


def build_context(results):
    return "\n\n".join(
        f"Source: {Path(str(item.get('source', 'textbook'))).name}, "
        f"page {item.get('page', 'unknown')}\n{item.get('text', '')}"
        for item in results
    )


def answer_question(question, chunks, chapter_file=None):
    results = retrieve(question, chunks, chapter_file=chapter_file, top_k=4)
    if not results:
        return "I couldn't find a suitable passage in the selected textbook.", []
    prompt = f"""You are BookBuddy, a helpful Class 7 Science study companion.
Answer the student's exact question in simple, age-appropriate language.
Use only the textbook passages below. Do not invent facts. If the passages are insufficient, say so.
Keep the answer clear and reasonably short.

TEXTBOOK PASSAGES:
{build_context(results)}

STUDENT QUESTION:
{question}

ANSWER:"""
    response = ollama.generate(
        model=CHAT_MODEL, prompt=prompt, options={"num_predict": 220}
    )
    return response.get("response", "").strip(), results


def parse_json_response(raw):
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}|\[.*\]", raw, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


def generate_questions(chapter_text, chapter_name, count, objective):
    import requests

    if objective:
        shape = {
            "questions": [{
                "question": "Question text",
                "options": ["A", "B", "C", "D"],
                "answer": 0,
                "explanation": "Short explanation"
            }]
        }
        task = (
            f"Create exactly {count} Class 7 multiple-choice questions. "
            "Give four options per question. The answer must be an integer "
            "from 0 to 3 indicating the correct option. Include an explanation."
        )
    else:
        shape = {
            "questions": [{
                "question": "Question text",
                "sample_answer": "Short answer"
            }]
        }
        task = (
            f"Create exactly {count} Class 7 short-answer questions "
            "with concise sample answers."
        )

    prompt = f"""
{task}

Use only the textbook content provided below.
Return valid JSON only, with no Markdown.
Follow this example structure:
{json.dumps(shape)}

Chapter: {chapter_name}

Text:
{chapter_text[:8000]}
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": CHAT_MODEL,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": 1200
                }
            },
            timeout=180
        )
        response.raise_for_status()
        result = response.json()
        raw = result.get("response", "")

        data = parse_json_response(raw)
        questions = (
            data.get("questions", [])
            if isinstance(data, dict)
            else data
        )

        valid = []

        if isinstance(questions, list):
            for item in questions:
                if not isinstance(item, dict):
                    continue

                question = item.get("question")
                if not isinstance(question, str) or not question.strip():
                    continue

                if objective:
                    opts = item.get("options")
                    answer = item.get("answer")

                    if (
                        isinstance(opts, list)
                        and len(opts) == 4
                        and all(isinstance(o, str) for o in opts)
                        and isinstance(answer, int)
                        and not isinstance(answer, bool)
                        and 0 <= answer < 4
                    ):
                        valid.append({
                            "question": question,
                            "options": opts,
                            "answer": answer,
                            "explanation": str(
                                item.get("explanation", "")
                            )
                        })
                else:
                    sample = item.get("sample_answer")
                    if isinstance(sample, str) and sample.strip():
                        valid.append({
                            "question": question,
                            "sample_answer": sample
                        })

        if not valid:
            raise ValueError(
                "Ollama responded, but no valid questions were found. "
                "Try generating fewer questions."
            )

        return valid[:count]

    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "Question generation timed out after 180 seconds. "
            "Try again with fewer questions."
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Check that Ollama is running."
        ) from exc


def review_written_answer(chapter_name, chapter_text, question, student_answer, sample_answer):
    prompt = f"""Act as a kind Class 7 Science teacher.
Compare the student's answer with the chapter and sample answer.
Give concise feedback: what is correct, what could be added, and a better sample answer.
Accept correct ideas written in different words. Use only facts in the chapter.
CHAPTER: {chapter_name}
CHAPTER TEXT: {chapter_text[:10000]}
QUESTION: {question}
SAMPLE ANSWER: {sample_answer}
STUDENT ANSWER: {student_answer}
FEEDBACK:"""
    result = ollama.generate(
        model=CHAT_MODEL, prompt=prompt, options={"num_predict": 220}
    )
    return result.get("response", "").strip()


def note_path(filename):
    return NOTES_DIR / (Path(filename).stem + "_notes.html")


def load_notes(filename):
    path = note_path(filename)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def save_notes(filename, content):
    note_path(filename).write_text(content, encoding="utf-8")


def append_to_notes(filename, new_content_html):
    current = load_notes(filename)
    updated = current + f"<br><p>{new_content_html}</p>" if current else f"<p>{new_content_html}</p>"
    save_notes(filename, updated)


def clean_html_tags(raw_html):
    cleanr = re.compile('<.*?>')
    return re.sub(cleanr, '', raw_html)


# -------------------- TABS --------------------
ask_tab, test_tab, book_tab, notes_tab = st.tabs(
    ["Ask BookBuddy", "Test Prep", "Your Textbook", "Interactive Notes Hub"]
)

# --- TAB 1: ASK BOOKBUDDY ---
with ask_tab:
    st.markdown('<div class="hero-kicker">01 / Ask and Understand</div>', unsafe_allow_html=True)
    st.header("What concept would you like to explore?")
    st.caption("Ask questions directly about your Class 7 textbook. BookBuddy retrieves precise references.")

    col1, col2 = st.columns([1, 2])
    with col1:
        ask_chapter = st.selectbox(
            "Target Chapter Scope",
            ["All chapters"] + list(CHAPTERS.keys()),
            key="ask_chapter",
        )
    
    question = st.text_area(
        "Your Question",
        key="ask_question",
        placeholder="e.g., How does conduction differ from convection in heat transfer?",
        height=90,
    )
    if st.button("Find Answer", type="primary", key="ask_submit"):
        if not question.strip():
            st.warning("Please type a question first.")
        else:
            try:
                with st.spinner("Analyzing textbook content..."):
                    chunks = load_chunks()
                    selected_file = None if ask_chapter == "All chapters" else CHAPTERS[ask_chapter]
                    answer, sources = answer_question(question.strip(), chunks, selected_file)
                st.session_state["last_answer"] = answer
                st.session_state["last_sources"] = sources
                st.session_state["last_ask_chapter"] = ask_chapter
            except Exception as error:
                st.error(f"Could not prepare the answer: {error}")
                st.caption("Ensure Ollama is active and required local models are installed.")

    if st.session_state.get("last_answer"):
        st.markdown('<div class="question-card"><strong>BOOKBUDDY RESPONSE</strong></div>', unsafe_allow_html=True)
        st.write(st.session_state["last_answer"])
        
        # Button to insert this answer into notes
        target_ch = st.session_state.get("last_ask_chapter", "All chapters")
        notes_target_file = CHAPTERS[target_ch] if target_ch != "All chapters" else CHAPTERS[list(CHAPTERS.keys())[0]]
        if st.button("📥 Insert Answer into Chapter Notes", key="insert_ask_notes"):
            html_snippet = f"<b>Q: {question}</b><br>{html.escape(st.session_state['last_answer'])}"
            append_to_notes(notes_target_file, html_snippet)
            st.success(f"Inserted into notes for: {target_ch if target_ch != 'All chapters' else list(CHAPTERS.keys())[0]}")

        st.markdown("##### Reference Passages")
        for item in st.session_state.get("last_sources", []):
            with st.expander(
                f"{Path(str(item.get('source', 'textbook'))).name} · Page {item.get('page', 'unknown')}"
            ):
                st.write(item.get("text", ""))


# --- TAB 2: TEST PREP ---
with test_tab:
    st.markdown('<div class="hero-kicker">02 / Assessment Practice</div>', unsafe_allow_html=True)
    st.header("Test Your Understanding")
    
    col_a, col_b = st.columns([2, 1])
    with col_a:
        test_chapter = st.selectbox("Select Target Chapter", list(CHAPTERS.keys()), key="test_chapter")
    with col_b:
        count = st.select_slider("Question Count", options=[3, 5, 8], value=5, key="question_count")

    question_type = st.radio(
        "Question Format",
        ["Objective · Multiple choice", "Subjective · Written answer"],
        horizontal=True,
        key="question_type",
    )

    if st.button("Generate Practice Suite", type="primary", key="make_practice"):
        try:
            with st.spinner("Generating targeted questions..."):
                chapter_text = load_chapter_text(CHAPTERS[test_chapter])
                generated = generate_questions(
                    chapter_text, test_chapter, count,
                    question_type.startswith("Objective"),
                )
            if not generated:
                st.error("Invalid output format generated. Please try again.")
                st.session_state.pop("practice_questions", None)
            else:
                st.session_state["practice_chapter"] = test_chapter
                st.session_state["practice_filename"] = CHAPTERS[test_chapter]
                st.session_state["practice_type"] = "mcq" if question_type.startswith("Objective") else "written"
                st.session_state["practice_questions"] = generated
                st.session_state["practice_submitted"] = False
                st.session_state["practice_answers"] = {}
                st.session_state["written_review"] = None
        except Exception as error:
            st.error(f"Failed to generate set: {error}")

    if st.session_state.get("practice_questions"):
        qs = st.session_state["practice_questions"]
        filename = st.session_state["practice_filename"]
        mode = st.session_state["practice_type"]
        st.divider()
        st.subheader(st.session_state["practice_chapter"])

        if mode == "mcq":
            with st.form("mcq_form"):
                selected_answers = {}
                for i, q in enumerate(qs):
                    st.markdown(
                        f'<div class="question-card"><strong>QUESTION {i + 1}</strong><br>{html.escape(q["question"])}</div>',
                        unsafe_allow_html=True,
                    )
                    selected_answers[i] = st.radio(
                        f"Select Option for Question {i + 1}",
                        options=[0, 1, 2, 3],
                        format_func=lambda j, opts=q["options"]: f"{chr(65+j)}. {opts[j]}",
                        index=None,
                        key=f"mcq_{filename}_{i}",
                    )
                check = st.form_submit_button("Submit & Grade", type="primary")
            if check:
                st.session_state["practice_answers"] = selected_answers
                st.session_state["practice_submitted"] = True

            if st.session_state.get("practice_submitted"):
                answers = st.session_state.get("practice_answers", {})
                score = 0
                for i, q in enumerate(qs):
                    chosen = answers.get(i)
                    correct = q["answer"]
                    if chosen is None:
                        st.warning(f"Question {i + 1}: Unanswered. Correct: {chr(65+correct)}. {q['options'][correct]}")
                    elif chosen == correct:
                        score += 1
                        st.success(f"Question {i + 1}: Correct")
                    else:
                        st.error(f"Question {i + 1}: Correct choice: {chr(65+correct)}. {q['options'][correct]}")
                    if q.get("explanation"):
                        st.caption(f"Explanation: {q['explanation']}")
                st.subheader(f"Total Score: {score} / {len(qs)}")
        else:
            with st.form("written_form"):
                student_responses = []
                for i, q in enumerate(qs):
                    st.markdown(
                        f'<div class="question-card"><strong>QUESTION {i + 1}</strong><br>{html.escape(q["question"])}</div>',
                        unsafe_allow_html=True,
                    )
                    student_responses.append(
                        st.text_area(
                            f"Your Answer for Question {i + 1}", height=90,
                            key=f"written_{filename}_{i}",
                            placeholder="Draft your explanation...",
                        )
                    )
                review = st.form_submit_button("Evaluate Answers", type="primary")
            if review:
                st.session_state["written_review"] = student_responses

            if st.session_state.get("written_review") is not None:
                chapter_text = load_chapter_text(filename)
                for i, q in enumerate(qs):
                    response = st.session_state["written_review"][i]
                    st.markdown(f"#### Evaluation · Question {i + 1}")
                    if not response.strip():
                        st.info("No response provided.")
                    else:
                        with st.spinner(f"Evaluating Response {i + 1}..."):
                            try:
                                feedback = review_written_answer(
                                    st.session_state["practice_chapter"], chapter_text,
                                    q["question"], response, q["sample_answer"],
                                )
                                st.write(feedback)
                            except Exception as error:
                                st.error(f"Evaluation error: {error}")
                    with st.expander("View Reference Answer"):
                        st.write(q["sample_answer"])


# --- TAB 3: BOOK READER (MINIMIZED SIZE) ---
with book_tab:
    st.markdown('<div class="hero-kicker">03 / PDF Reader & Explanation Tool</div>', unsafe_allow_html=True)
    st.header("Textbook Viewer")
    
    col_sel, _ = st.columns([2, 1])
    with col_sel:
        reader_chapter = st.selectbox("Select Chapter to Read", list(CHAPTERS.keys()), key="reader_chapter")
        
    reader_filename = CHAPTERS[reader_chapter]
    reader_pdf = PDF_DIR / reader_filename.replace("_cleaned.txt", ".pdf")

    if reader_pdf.exists():
        col_pdf_left, col_pdf_mid, col_pdf_right = st.columns([1, 10, 1])
        with col_pdf_mid:
            pdf_viewer(
                input=str(reader_pdf),
                width=750,
                height=700,
                key=f"book_pdf_{reader_filename}",
                render_text=True,
            )
    else:
        st.error(f"PDF missing: {reader_pdf}")

    st.divider()
    st.subheader("Paragraph Clarification Tool")
    st.caption("Paste excerpts from the text above for rapid AI explanation.")
    paragraph = st.text_area(
        "Excerpt Text",
        height=100,
        key="paragraph_to_explain",
        placeholder="Paste text excerpt here...",
    )
    explanation_style = st.selectbox(
        "Explanation Style",
        ["Simple explanation", "Explain difficult words", "Give an example", "Short summary"],
        key="explanation_style",
    )
    if st.button("Explain Paragraph", type="primary", key="explain_paragraph"):
        if not paragraph.strip():
            st.warning("Please paste an excerpt first.")
        else:
            instructions = {
                "Simple explanation": "Explain in simple language suitable for a Class 7 student.",
                "Explain difficult words": "Highlight difficult vocabulary and define them simply.",
                "Give an example": "Provide an intuitive, real-world example explaining the concept.",
                "Short summary": "Summarize key ideas in concise bullet points.",
            }
            prompt = f"""You are BookBuddy, a Class 7 Science tutor.
Task: {instructions[explanation_style]}
TEXT EXCERPT:
{paragraph}
EXPLANATION:"""
            with st.spinner("Processing explanation..."):
                try:
                    result = ollama.generate(
                        model=CHAT_MODEL, prompt=prompt, options={"num_predict": 220}
                    )
                    explanation_text = result.get("response", "").strip()
                    st.subheader("Explanation")
                    st.write(explanation_text)
                    st.session_state["last_explanation"] = explanation_text
                except Exception as error:
                    st.error(f"Error generating explanation: {error}")

    if st.session_state.get("last_explanation"):
        if st.button("📥 Insert Explanation into Notes", key="insert_expl_notes"):
            append_to_notes(reader_filename, f"<b>Explanation ({explanation_style}):</b><br>{html.escape(st.session_state['last_explanation'])}")
            st.success("Inserted into chapter notes!")


# --- TAB 4: COMPACT INTERACTIVE NOTES HUB ---
with notes_tab:
    st.markdown('<div class="hero-kicker">04 / Workspace & AI Notes Assistant</div>', unsafe_allow_html=True)
    st.header("Interactive Notes Dashboard")

    col_n1, col_n2 = st.columns([2, 1])
    with col_n1:
        notes_chapter = st.selectbox("Target Chapter Notes", list(CHAPTERS.keys()), key="notes_chapter")
    with col_n2:
        template_choice = st.selectbox(
            "Insert Template",
            ["Choose template...", "Study Summary", "Revision Checklist", "Key Definitions"],
            key="template_dropdown"
        )

    notes_filename = CHAPTERS[notes_chapter]
    current_raw_notes = load_notes(notes_filename)

templates = {
    "Study Summary": "<h3>Core Concepts</h3><p>Main takeaways here...</p><h3>Key Insights</h3><p>Notes...</p>",
    "Revision Checklist": "<h3>Checklist</h3><ul><li>[ ] Review topic 1</li><li>[ ] Practice questions</li></ul>",
    "Key Definitions": "<h3>Definitions</h3><ul><li><b>Term:</b> Meaning...</li></ul>"
}


templates = {
    "Study Summary": "<h3>Core Concepts</h3><p>Main takeaways here...</p><h3>Key Insights</h3><p>Notes...</p>",
    "Revision Checklist": "<h3>Checklist</h3><ul><li>[ ] Review topic 1</li><li>[ ] Practice questions</li></ul>",
    "Key Definitions": "<h3>Definitions</h3><ul><li><b>Term:</b> Meaning...</li></ul>"
}

if template_choice != "Choose template...":
    if st.button("Insert Template", key="insert_note_template"):
        current_raw_notes = load_notes(notes_filename)
        current_raw_notes += "<br>" + templates[template_choice]
        save_notes(notes_filename, current_raw_notes)
        st.success("Template inserted successfully!")
        st.rerun()


    plain_text = clean_html_tags(current_raw_notes)
    word_count = len(plain_text.split()) if plain_text.strip() else 0
    est_read_time = max(1, round(word_count / 200)) if word_count > 0 else 0

    st.markdown(
        f'<div class="notes-meta-bar"><span>📝 Word Count: <b>{word_count}</b></span><span>⏱️ Est. Read Time: <b>~{est_read_time} min</b></span></div>',
        unsafe_allow_html=True
    )

    editor_col, sidebar_col = st.columns([2.2, 1])

    with editor_col:
        try:
            from streamlit_quill import st_quill

            edited_notes = st_quill(
                value=current_raw_notes,
                html=True,
                placeholder="Write your study notes here...",
                key=f"quill_{notes_filename}",
            )
            if st.button("Save Notes", type="primary", key="save_notes_btn"):
                save_notes(notes_filename, edited_notes or "")
                st.success("Notes saved successfully.")
        except ImportError:
            st.warning("Rich-text editor missing. Install via `pip install streamlit-quill`.")
            fallback_text = st.text_area("Plain Text Notes", value=plain_text, height=300)
            if st.button("Save Plain Text Notes", type="primary"):
                save_notes(notes_filename, f"<p>{fallback_text}</p>")
                st.success("Notes saved.")

    with sidebar_col:
        st.markdown("#### AI Notes Assistant")
        ai_action_dropdown = st.selectbox(
            "Action",
            ["Summarize Notes", "Extract Key Bullet Points", "Generate Flashcards"],
            key="ai_note_action_dropdown",
            label_visibility="collapsed"
        )

        if st.button("Run AI Action", type="primary", use_container_width=True):
            if not plain_text.strip():
                st.warning("Add note content before running AI.")
            else:
                prompts = {
                    "Summarize Notes": "Provide a concise summary of the following student notes:",
                    "Extract Key Bullet Points": "Extract the top key facts as bullet points from these notes:",
                    "Generate Flashcards": "Create 3 Q&A flashcards based on these notes:"
                }
                note_prompt = f"{prompts[ai_action_dropdown]}\n\nNOTES CONTENT:\n{plain_text[:4000]}"
                with st.spinner("Processing..."):
                    try:
                        ai_res = ollama.generate(model=CHAT_MODEL, prompt=note_prompt, options={"num_predict": 250})
                        st.session_state["notes_ai_output"] = ai_res.get("response", "").strip()
                    except Exception as err:
                        st.error(f"AI error: {err}")

        if st.session_state.get("notes_ai_output"):
            st.markdown('<div class="question-card" style="margin-top:10px;">', unsafe_allow_html=True)
            st.markdown(f"**AI Insights:**")
            st.write(st.session_state["notes_ai_output"])
            
            if st.button("📥 Insert Insights into Notes", key="insert_ai_insights"):
                append_to_notes(notes_filename, f"<b>AI Insights ({ai_action_dropdown}):</b><br>{html.escape(st.session_state['notes_ai_output'])}")
                st.success("Inserted into notes!")
            st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<hr><p style='text-align:center;color:#526359;font-size:.82rem;font-weight:600;'>BookBuddy Study Space · Powered by Local Ollama Models</p>", unsafe_allow_html=True)