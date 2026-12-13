import os
import json
import hashlib
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
import requests


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(BASE_DIR, ".env"), override=True)

def get_setting(name, default=""):
    try:
        return str(st.secrets.get(name, os.getenv(name, default))).strip()
    except Exception:
        return os.getenv(name, default).strip()


GROQ_API_KEY = get_setting("GROQ_API_KEY")
TAVILY_API_KEY = get_setting("TAVILY_API_KEY")

DEFAULT_MODEL = get_setting("GROQ_MODEL", "openai/gpt-oss-120b")
TRANSCRIPTION_MODEL = get_setting(
    "GROQ_TRANSCRIPTION_MODEL",
    "whisper-large-v3-turbo"
)

ENABLE_WEB_SEARCH = get_setting("ENABLE_WEB_SEARCH", "true").lower() == "true"
AI_CACHE_TTL = int(get_setting("AI_CACHE_TTL_SECONDS", "86400"))

st.set_page_config(
    page_title="AI Personal Tutor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 2. CUSTOM DARK THEME
# =========================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #101116;
        color: #F3F4F6;
    }

    [data-testid="stHeader"] {
        background-color: #101116;
    }

    [data-testid="stSidebar"] {
        background-color: #20232D;
        border-right: 1px solid #383D4D;
    }

    h1, h2, h3, h4, p, label, li {
        color: #F3F4F6;
    }

    /* Text inputs */
    .stTextInput input,
    .stTextArea textarea,
    [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input {
        background-color: #242835 !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        border: 1px solid #64718D !important;
        caret-color: #FFFFFF !important;
        border-radius: 9px !important;
    }

    textarea::placeholder,
    input::placeholder {
        color: #B9C0D0 !important;
        -webkit-text-fill-color: #B9C0D0 !important;
        opacity: 1 !important;
    }

    /* Dropdowns */
    [data-baseweb="select"] > div {
        background-color: #242835 !important;
        border: 1px solid #64718D !important;
    }

    [data-baseweb="select"] span,
    [data-baseweb="select"] input {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    [role="listbox"],
    [role="option"] {
        background-color: #242835 !important;
        color: #FFFFFF !important;
    }

    /* Buttons */
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        background-color: #FF2638 !important;
        color: #FFFFFF !important;
        border: 1px solid #FF5260 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        min-height: 42px;
    }

    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        background-color: #D91D30 !important;
        color: #FFFFFF !important;
    }

    /* Sidebar navigation */
    [data-testid="stSidebar"] .stButton > button {
        background-color: #303646 !important;
        color: #FFFFFF !important;
        border: 1px solid #50596D !important;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #414B61 !important;
    }

    /* Audio recorder */
    [data-testid="stAudioInput"] {
        background-color: #242835 !important;
        border: 1px solid #454D61 !important;
        border-radius: 12px !important;
        padding: 10px !important;
    }

    /* PDF uploader */
    [data-testid="stFileUploader"] {
        background-color: #1B1E27 !important;
        color: #FFFFFF !important;
        border: 1px solid #454D61 !important;
        border-radius: 12px !important;
        padding: 12px !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #242835 !important;
        border: 1px dashed #74809A !important;
        border-radius: 10px !important;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stFileUploaderFile"] {
        background-color: #303646 !important;
        color: #FFFFFF !important;
    }

    /* Cards and metrics */
    [data-testid="stMetric"],
    [data-testid="stChatMessage"] {
        background-color: #1B1E27 !important;
        border: 1px solid #383D4D !important;
        border-radius: 12px !important;
        padding: 14px !important;
    }

    [data-testid="stRadio"] label,
    [data-testid="stCheckbox"] label {
        color: #F3F4F6 !important;
    }

    .tutor-hero {
        background: linear-gradient(135deg, #20263A, #27213D);
        border: 1px solid #3B4057;
        border-radius: 18px;
        padding: 26px;
        margin-bottom: 22px;
    }

    .tutor-hero p,
    .small-note {
        color: #C5CAD8 !important;
    }

    hr {
        border-color: #383D4D !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. SESSION STATE
# =========================================================

DEFAULT_STATE = {
    "study_text": "",
    "study_filename": "",
    "study_explanation": "",
    "question": "",
    "last_question": "",
    "last_answer": "",
    "questions_asked": 0,
    "history": [],
    "goals": [],
    "quiz": [],
    "quiz_answers": {},
    "quiz_result": None,
    "quiz_history": [],
    "quiz_id": "",
    "last_audio_hash": "",
    "last_transcription": "",
    "transcription_error": "",
    "page": "Tutor",
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 4. GROQ AND TAVILY CLIENTS
# =========================================================

def _groq_headers():
    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Add your Groq API key to the .env file."
        )
    return {"Authorization": f"Bearer {GROQ_API_KEY}"}


def search_web(query):
    """Search the web through Tavily's REST API (without the Tavily SDK)."""
    if not ENABLE_WEB_SEARCH or not TAVILY_API_KEY:
        return ""

    try:
        response = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": TAVILY_API_KEY,
                "query": query[:350],
                "search_depth": "basic",
                "max_results": 3,
                "include_answer": False,
            },
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()

        excerpts = []
        for item in result.get("results", []):
            excerpts.append(
                f"Title: {item.get('title', '')}\\n"
                f"URL: {item.get('url', '')}\\n"
                f"Content: {item.get('content', '')[:1000]}"
            )
        return "\\n\\n".join(excerpts)[:4000]

    except requests.RequestException:
        # Search failure should not prevent ordinary tutoring.
        return ""


def groq_text(prompt, max_tokens=1200, json_mode=False):
    """Call Groq chat completions directly over HTTPS."""
    params = {
        "model": DEFAULT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": max_tokens,
    }
    if json_mode:
        params["response_format"] = {"type": "json_object"}

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={**_groq_headers(), "Content-Type": "application/json"},
            json=params,
            timeout=90,
        )
        if not response.ok:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(f"Groq API error ({response.status_code}): {detail}")

        payload = response.json()
        answer = payload["choices"][0]["message"].get("content") or ""
        if not answer.strip():
            raise ValueError("Groq returned an empty response.")
        return answer.strip()

    except requests.RequestException as exc:
        raise RuntimeError(f"Could not connect to Groq: {exc}") from exc


# 5. PDF EXTRACTION
# =========================================================

def extract_pdf_text(uploaded_file):

    reader = PdfReader(uploaded_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""

        if page_text.strip():
            pages.append(
                f"Page {page_number}:\n{page_text.strip()}"
            )

    extracted_text = "\n\n".join(pages)

    if not extracted_text.strip():
        raise ValueError(
            "No readable text was found. This PDF may be scanned "
            "and require OCR."
        )

    return extracted_text


# =========================================================
# 6. TUTOR ANSWER WITH STREAMING
# =========================================================

@st.cache_data(ttl=AI_CACHE_TTL, show_spinner=False)
def _cached_tutor_answer(question, study_context, level):

    web_context = ""
    if not study_context:
        web_context = search_web(question)

    prompt = f"""
You are a helpful, patient, and accurate personal tutor.

Student level: {level}

Study material:
{study_context if study_context else "No study material uploaded."}

Student's question:
{question}

Web research (may be empty):
{web_context if web_context else "No web results available."}

Instructions:
- Answer the question directly.
- Explain concepts in simple language.
- Use the supplied study material when relevant.
- Use web research when it is relevant, and distinguish sourced facts.
- Do not invent facts or misrepresent the supplied material.
- Include a useful example.
- Finish with a short recap.
- Use Markdown formatting.
- Be clear and educational.
- When using web results, include source URLs in a Sources section.
"""

    return groq_text(prompt, max_tokens=1000)


def stream_tutor_answer(
    question,
    context=None,
    level="Beginner"
):

    study_context = (context or "").strip()[:12000]
    answer = _cached_tutor_answer(
        question.strip(),
        study_context,
        level,
    )

    # Stream cached/generated text in chunks for the existing UI.
    for start in range(0, len(answer), 80):
        yield answer[start:start + 80]


# =========================================================
# 7. VOICE TRANSCRIPTION
# =========================================================

def transcribe_audio(audio_bytes, mime_type="audio/wav"):
    """Transcribe audio through Groq's REST API without the Groq SDK."""
    mime_to_extension = {
        "audio/wav": "wav",
        "audio/x-wav": "wav",
        "audio/webm": "webm",
        "audio/mp4": "mp4",
        "audio/mpeg": "mp3",
        "audio/ogg": "ogg",
        "audio/flac": "flac",
    }
    extension = mime_to_extension.get(mime_type.split(";")[0].lower(), "wav")

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers=_groq_headers(),
            data={
                "model": TRANSCRIPTION_MODEL,
                "response_format": "json",
            },
            files={"file": (f"recording.{extension}", audio_bytes, mime_type)},
            timeout=120,
        )
        if not response.ok:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(
                f"Groq transcription error ({response.status_code}): {detail}"
            )

        transcript = (response.json().get("text") or "").strip()
        if not transcript:
            raise ValueError("No transcription text was returned.")
        return transcript
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not connect to Groq transcription: {exc}") from exc


# =========================================================
# 8. EXPLAIN THE COMPLETE STUDY MATERIAL
# =========================================================

@st.cache_data(ttl=AI_CACHE_TTL, show_spinner=False)
def explain_study_material(study_text, level="Beginner"):

    if not study_text or not study_text.strip():
        raise ValueError("Please upload and extract a PDF first.")

    # Divide larger documents into manageable sections.
    chunk_size = 12000

    chunks = [
        study_text[i:i + chunk_size]
        for i in range(0, len(study_text), chunk_size)
    ]

    explanations = []

    for index, chunk in enumerate(chunks):

        prompt = f"""
You are an expert personal tutor.

Your task is to teach the student the actual contents of the
uploaded study material.

Student explanation level: {level}

This is section {index + 1} of {len(chunks)} of the document.

IMPORTANT:
- Explain the actual material provided.
- Follow the original document's headings and order.
- Do not merely repeat the extracted text.
- Explain every major concept in understandable language.
- Explain technical terms.
- Give practical examples where appropriate.
- Explain why concepts are important.
- Include important points for examinations.
- Do not invent information.
- If the supplied section is incomplete, mention the limitation.
- Avoid repeating explanations from previous sections.

Use this structure where appropriate:

# Section {index + 1}: Explanation

## Topics explained
Explain each major topic and heading.

## Simple explanation
Teach the concepts in simple language.

## Important terminology
Define technical words.

## Practical examples
Give examples to make the concepts understandable.

## Important exam points
List facts and concepts to remember.

## Quick revision
Give concise revision notes.

SOURCE MATERIAL:

{chunk}
"""

        explanation = groq_text(prompt, max_tokens=3500)

        if explanation:
            explanations.append(explanation)

    if not explanations:
        raise ValueError("Groq returned an empty explanation.")

    final_explanation = "\n\n---\n\n".join(explanations)

    summary_prompt = f"""
You are a personal tutor.

Based on the following explanations of a student's study material,
write a final overall summary.

Include:
1. What the complete document teaches.
2. The most important concepts.
3. Five important revision points.
4. A short concluding paragraph.

Do not introduce unsupported claims.

EXPLANATIONS:
{final_explanation[:18000]}
"""

    summary = groq_text(summary_prompt, max_tokens=1500)

    if summary:
        final_explanation += (
            "\n\n# Final overall summary\n\n" + summary
        )

    return final_explanation


# =========================================================
# 9. QUIZ GENERATION
# =========================================================

@st.cache_data(ttl=AI_CACHE_TTL, show_spinner=False)
def generate_quiz(
    topic="General knowledge",
    context="",
    difficulty="Medium",
    number_of_questions=5,
):

    if context and context.strip():

        source = (
            "Use the uploaded study material as the source. "
            "Base questions on its actual contents:\n\n"
            + context.strip()[:15000]
        )

    else:

        source = (
            f"Create an educational quiz about: {topic}. "
            "Use accurate established knowledge."
        )

    prompt = f"""
Create exactly {number_of_questions} multiple-choice questions.

Topic: {topic}
Difficulty: {difficulty}

Source:
{source}

Return ONLY valid JSON:

{{
  "questions": [
    {{
      "question": "Question text",
      "options": {{
        "A": "Option one",
        "B": "Option two",
        "C": "Option three",
        "D": "Option four"
      }},
      "correct_answer": "A",
      "explanation": "Short explanation"
    }}
  ]
}}

Requirements:
- Exactly {number_of_questions} questions.
- Four distinct options for each question.
- Only one correct answer.
- correct_answer must be A, B, C, or D.
- Answers must be accurate.
- Do not include Markdown code fences.
"""

    answer = groq_text(
        prompt,
        max_tokens=3500,
        json_mode=True,
    )

    data = json.loads(answer or "{}")
    questions = data.get("questions", [])

    if not questions:
        raise ValueError("No quiz questions were returned.")

    validated = []

    for item in questions:

        options = item.get("options", {})

        if not isinstance(options, dict):
            raise ValueError("Invalid quiz options.")

        if not all(
            key in options
            for key in ["A", "B", "C", "D"]
        ):
            raise ValueError("Each question needs four options.")

        if item.get("correct_answer") not in ["A", "B", "C", "D"]:
            raise ValueError("Invalid correct answer.")

        if not item.get("question"):
            raise ValueError("Question text is missing.")

        validated.append(item)

    if len(validated) != number_of_questions:
        raise ValueError(
            "The model returned an unexpected number of questions. "
            "Please generate the quiz again."
        )

    return validated


# =========================================================

# 10. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("# 🎓 AI Personal Tutor")
    st.caption("Your personal learning companion")

    st.divider()

    pages = [
        "Tutor",
        "Study Material",
        "Quiz",
        "Progress",
        "Study History",
        "Learning Goals",
    ]

    for page_name in pages:

        if st.button(
            page_name,
            key=f"nav_{page_name}",
            use_container_width=True,
            type=(
                "primary"
                if st.session_state.page == page_name
                else "secondary"
            ),
        ):

            st.session_state.page = page_name
            st.rerun()

    st.divider()

    st.markdown("### 📚 Current study material")

    if st.session_state.study_filename:

        st.success(st.session_state.study_filename)

        st.caption(
            f"{len(st.session_state.study_text):,} characters extracted"
        )

    else:

        st.info("No PDF uploaded yet.")

    st.markdown("### 📊 Quick progress")

    st.metric(
        "Questions asked",
        st.session_state.questions_asked,
    )

    st.metric(
        "Quizzes completed",
        len(st.session_state.quiz_history),
    )

    st.metric(
        "Study goals",
        len(st.session_state.goals),
    )

    if not GROQ_API_KEY:
        st.warning("Groq API key is not configured.")



st.markdown(
    """
    <div class="tutor-hero">
        <h1>🎓 AI Personal Tutor</h1>
        <p>
            Learn at your own pace. Ask questions, study PDFs,
            practise with quizzes, and track your progress.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


if st.session_state.page == "Tutor":

    st.subheader("💬 Ask your tutor")

    col1, col2 = st.columns([2, 1])

    with col1:

        explanation_level = st.selectbox(
            "Explanation level",
            ["Beginner", "Intermediate", "Advanced"],
            key="explanation_level",
        )

    with col2:

        st.markdown(" ")

        if st.session_state.study_text:
            st.success("Study material ready")
        else:
            st.info("General tutoring mode")

    st.markdown("#### 🎙️ Ask using your voice")

    audio_value = st.audio_input(
        "Record your question",
        key="audio_recorder",
    )

    if audio_value is not None:

        audio_bytes = audio_value.getvalue()

        audio_hash = hashlib.sha256(
            audio_bytes
        ).hexdigest()

        if audio_hash != st.session_state.last_audio_hash:

            st.session_state.last_audio_hash = audio_hash

            mime_type = (
                getattr(audio_value, "type", None)
                or "audio/wav"
            )

            try:

                with st.spinner("Transcribing your question..."):

                    transcript = transcribe_audio(
                        audio_bytes,
                        mime_type=mime_type,
                    )

                st.session_state.last_transcription = transcript
                st.session_state.question_input = transcript

                st.success("Voice transcription completed.")
                st.write(transcript)

            except Exception as exc:

                st.error("Voice transcription failed.")

                with st.expander("Technical details"):
                    st.code(str(exc))

    st.markdown("#### ✍️ Or type your question")

    with st.form("ask_tutor_form"):

        question = st.text_area(
            "What would you like to learn?",
            placeholder="For example: Explain artificial intelligence simply...",
            height=120,
            key="question_input",
        )

        ask_submitted = st.form_submit_button(
            "✨ Ask my tutor",
            use_container_width=True,
        )

    if ask_submitted:

        if not question.strip():

            st.warning("Please record or type a question.")

        else:

            submitted_question = question.strip()

            st.session_state.last_question = submitted_question

            st.markdown("### 📖 Tutor's explanation")

            try:

                with st.spinner("Your tutor is preparing an explanation..."):

                    answer = st.write_stream(
                        stream_tutor_answer(
                            question=submitted_question,
                            context=st.session_state.study_text,
                            level=explanation_level,
                        )
                    )

                if answer:

                    st.session_state.last_answer = answer
                    st.session_state.questions_asked += 1

                    st.session_state.history.insert(
                        0,
                        {
                            "time": datetime.now().strftime(
                                "%Y-%m-%d %H:%M"
                            ),
                            "question": submitted_question,
                            "answer": answer,
                            "level": explanation_level,
                        },
                    )

                    st.download_button(
                        "⬇️ Download this explanation",
                        data=answer,
                        file_name="tutor_explanation.md",
                        mime="text/markdown",
                        key="download_current_answer",
                    )

            except Exception as exc:

                st.error(
                    "Could not get an answer from Groq. "
                    "Check your API key, model name, and internet connection."
                )

                with st.expander("Technical details"):
                    st.code(str(exc))

    elif st.session_state.last_answer:

        st.divider()

        st.markdown("### 📖 Previous explanation")
        st.markdown(st.session_state.last_answer)

        st.download_button(
            "⬇️ Download explanation",
            data=st.session_state.last_answer,
            file_name="tutor_explanation.md",
            mime="text/markdown",
            key="download_previous_answer",
        )


# =========================================================
# 13. STUDY MATERIAL PAGE
# =========================================================

elif st.session_state.page == "Study Material":

    st.subheader("📚 Your Study Material")

    st.write(
        "Upload a PDF, extract its content, and let your AI tutor "
        "explain the complete material."
    )

    uploaded_file = st.file_uploader(
        "Upload PDF notes/book",
        type=["pdf"],
        help="Upload your study notes, textbook, or project document.",
        key="study_pdf_uploader",
    )

    if uploaded_file is not None:

        if st.button(
            "📄 Extract study material",
            use_container_width=True,
        ):

            try:

                with st.spinner("Reading your PDF..."):

                    extracted_text = extract_pdf_text(uploaded_file)

                st.session_state.study_text = extracted_text
                st.session_state.study_filename = uploaded_file.name
                st.session_state.study_explanation = ""

                st.success("PDF extracted successfully!")
                st.rerun()

            except Exception as exc:

                st.error("Could not extract the PDF.")

                with st.expander("Technical details"):
                    st.code(str(exc))

    if st.session_state.study_text:

        st.divider()

        st.markdown("### 📑 Loaded document")

        st.write(
            f"**Filename:** {st.session_state.study_filename}"
        )

        st.write(
            f"**Extracted characters:** "
            f"{len(st.session_state.study_text):,}"
        )

        st.write(
            f"**Approximate words:** "
            f"{len(st.session_state.study_text.split()):,}"
        )

        with st.expander("Preview extracted text"):

            st.text_area(
                "PDF content",
                value=st.session_state.study_text[:15000],
                height=300,
                disabled=True,
                key="pdf_text_preview",
            )

        st.download_button(
            "⬇️ Download extracted text",
            data=st.session_state.study_text,
            file_name="extracted_study_material.txt",
            mime="text/plain",
        )

        st.divider()

        # Explanation controls
        st.markdown("### 🧠 AI Study Material Explanation")

        st.write(
            "Your tutor will explain the actual topics in your PDF, "
            "instead of simply displaying the extracted text."
        )

        explanation_level = st.selectbox(
            "Choose explanation level",
            ["Beginner", "Intermediate", "Advanced"],
            key="study_explanation_level",
        )

        if st.button(
            "✨ Explain my study material",
            use_container_width=True,
        ):

            try:

                with st.spinner(
                    "Your AI tutor is reading and explaining your PDF..."
                ):

                    explanation = explain_study_material(
                        study_text=st.session_state.study_text,
                        level=explanation_level,
                    )

                st.session_state.study_explanation = explanation

                st.success("Your study material has been explained!")

            except Exception as exc:

                st.error("Could not explain the study material.")

                with st.expander("Technical details"):
                    st.code(str(exc))

        # Show explanation
        if st.session_state.study_explanation:

            st.divider()

            st.markdown("## 📖 Your tutor's explanation")

            st.markdown(
                st.session_state.study_explanation
            )

            st.download_button(
                "⬇️ Download complete explanation",
                data=st.session_state.study_explanation,
                file_name="study_material_explanation.md",
                mime="text/markdown",
                use_container_width=True,
            )

            st.divider()

            # Follow-up questions
            st.markdown("### 💬 Ask about this study material")

            with st.form("study_material_question_form"):

                material_question = st.text_input(
                    "What would you like explained further?",
                    placeholder="e.g. Explain RAG and Agentic AI in detail",
                )

                ask_material_question = st.form_submit_button(
                    "Ask my tutor",
                    use_container_width=True,
                )

            if ask_material_question:

                if not material_question.strip():

                    st.warning("Please enter a question.")

                else:

                    st.markdown("### Tutor's answer")

                    try:

                        answer = st.write_stream(
                            stream_tutor_answer(
                                question=material_question.strip(),
                                context=st.session_state.study_text,
                                level=explanation_level,
                            )
                        )

                        st.session_state.history.insert(
                            0,
                            {
                                "time": datetime.now().strftime(
                                    "%Y-%m-%d %H:%M"
                                ),
                                "question": material_question.strip(),
                                "answer": answer,
                                "level": explanation_level,
                            },
                        )

                        st.session_state.questions_asked += 1

                    except Exception as exc:

                        st.error("Could not answer your question.")

                        with st.expander("Technical details"):
                            st.code(str(exc))

        st.divider()

        if st.button("🗑️ Remove current study material"):

            st.session_state.study_text = ""
            st.session_state.study_filename = ""
            st.session_state.study_explanation = ""

            st.rerun()

    else:

        st.info(
            "Upload a PDF and click Extract study material to get started."
        )

#quiz page

elif st.session_state.page == "Quiz":

    st.subheader("📝 Quiz Generator")

    st.write(
        "Generate a quiz from any topic or your uploaded study material."
    )

    with st.form("quiz_generation_form"):

        quiz_topic = st.text_input(
            "Quiz topic",
            value="Artificial Intelligence",
            placeholder="e.g. Python, Biology, Machine Learning",
        )

        quiz_source = st.radio(
            "Question source",
            [
                "General topic",
                "Uploaded study material",
            ],
            index=0,
        )

        quiz_difficulty = st.selectbox(
            "Difficulty",
            ["Easy", "Medium", "Hard"],
            index=1,
        )

        quiz_count = st.slider(
            "Number of questions",
            min_value=3,
            max_value=10,
            value=5,
        )

        generate_submitted = st.form_submit_button(
            "🎯 Generate quiz",
            use_container_width=True,
        )

    if generate_submitted:

        if (
            quiz_source == "Uploaded study material"
            and not st.session_state.study_text
        ):

            st.error(
                "Upload and extract a PDF in Study Material first."
            )

        elif (
            quiz_source == "General topic"
            and not quiz_topic.strip()
        ):

            st.error("Please enter a quiz topic.")

        else:

            try:

                with st.spinner("Generating your quiz..."):

                    source_text = (
                        st.session_state.study_text
                        if quiz_source == "Uploaded study material"
                        else ""
                    )

                    new_quiz = generate_quiz(
                        topic=quiz_topic.strip(),
                        context=source_text,
                        difficulty=quiz_difficulty,
                        number_of_questions=quiz_count,
                    )

                st.session_state.quiz = new_quiz
                st.session_state.quiz_answers = {}
                st.session_state.quiz_result = None

                st.session_state.quiz_id = hashlib.sha256(
                    (
                        datetime.now().isoformat()
                        + quiz_topic
                        + str(len(new_quiz))
                    ).encode()
                ).hexdigest()[:12]

                st.rerun()

            except Exception as exc:

                st.error("Couldn't generate the quiz.")

                with st.expander("Technical details"):
                    st.code(str(exc))

    if st.session_state.quiz:

        st.divider()

        st.markdown("### ✏️ Answer the questions")

        if st.session_state.quiz_result is None:

            with st.form("quiz_answers_form"):

                selected_answers = {}

                for index, item in enumerate(st.session_state.quiz):

                    st.markdown(
                        f"**Question {index + 1}: {item['question']}**"
                    )

                    options = item["options"]

                    selected_answers[index] = st.radio(
                        "Select your answer",
                        options=["A", "B", "C", "D"],
                        format_func=lambda key, opts=options: (
                            f"{key}. {opts[key]}"
                        ),
                        key=(
                            f"quiz_{st.session_state.quiz_id}"
                            f"_question_{index}"
                        ),
                        index=None,
                    )

                    st.divider()

                grade_submitted = st.form_submit_button(
                    "✅ Submit answers",
                    use_container_width=True,
                )

            if grade_submitted:

                unanswered = [
                    i
                    for i, answer in selected_answers.items()
                    if answer is None
                ]

                if unanswered:

                    st.warning(
                        "Please answer every question before submitting."
                    )

                else:

                    score = 0
                    results = []

                    for index, item in enumerate(st.session_state.quiz):

                        chosen = selected_answers[index]
                        correct = item["correct_answer"]
                        is_correct = chosen == correct

                        if is_correct:
                            score += 1

                        results.append(
                            {
                                "question": item["question"],
                                "chosen": chosen,
                                "correct": correct,
                                "options": item["options"],
                                "explanation": item.get(
                                    "explanation", ""
                                ),
                                "is_correct": is_correct,
                            }
                        )

                    total = len(st.session_state.quiz)
                    percentage = round(score / total * 100)

                    result = {
                        "score": score,
                        "total": total,
                        "percentage": percentage,
                        "results": results,
                        "time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M"
                        ),
                        "topic": quiz_topic,
                    }

                    st.session_state.quiz_answers = selected_answers
                    st.session_state.quiz_result = result

                    # Save quiz attempt once.
                    st.session_state.quiz_history.append(
                        {
                            "score": score,
                            "total": total,
                            "percentage": percentage,
                            "time": result["time"],
                            "topic": quiz_topic,
                        }
                    )

                    st.rerun()

        # Display result
        if st.session_state.quiz_result:

            result = st.session_state.quiz_result

            score = result["score"]
            total = result["total"]
            percentage = result["percentage"]

            st.divider()

            st.markdown("### 📊 Your quiz results")

            c1, c2, c3 = st.columns(3)

            c1.metric("Correct answers", score)
            c2.metric("Total questions", total)
            c3.metric("Score", f"{percentage}%")

            st.progress(percentage / 100)

            if percentage >= 80:

                st.success(
                    "Excellent work! Keep challenging yourself."
                )

            elif percentage >= 50:

                st.info(
                    "Good effort. Review the explanations below."
                )

            else:

                st.warning(
                    "Keep practising. Review the material and try again."
                )

            for index, item in enumerate(result["results"]):

                if item["is_correct"]:

                    st.success(
                        f"Question {index + 1}: Correct — "
                        f"{item['options'][item['correct']]}"
                    )

                else:

                    st.error(
                        f"Question {index + 1}: Incorrect. "
                        f"Your answer: {item['chosen']}. "
                        f"Correct answer: {item['correct']}. "
                        f"{item['options'][item['correct']]}"
                    )

                if item["explanation"]:
                    st.write(item["explanation"])

            if st.button("🔄 Generate another quiz"):

                st.session_state.quiz = []
                st.session_state.quiz_answers = {}
                st.session_state.quiz_result = None

                st.rerun()


# =========================================================
# 15. PROGRESS PAGE
# =========================================================

elif st.session_state.page == "Progress":

    st.subheader("📈 Your Learning Progress")

    st.caption(
        "Track your questions, quiz performance, and learning goals."
    )

    history = st.session_state.history
    goals = st.session_state.goals
    quiz_history = st.session_state.quiz_history

    total_questions = st.session_state.questions_asked
    total_goals = len(goals)

    completed_goals = sum(
        1 for goal in goals if goal["completed"]
    )

    total_quizzes = len(quiz_history)

    total_quiz_questions = sum(
        quiz["total"] for quiz in quiz_history
    )

    total_correct = sum(
        quiz["score"] for quiz in quiz_history
    )

    average_score = (
        round(
            sum(quiz["percentage"] for quiz in quiz_history)
            / total_quizzes
        )
        if total_quizzes else 0
    )

    accuracy = (
        round(
            total_correct / total_quiz_questions * 100
        )
        if total_quiz_questions else 0
    )

    goal_percentage = (
        round(completed_goals / total_goals * 100)
        if total_goals else 0
    )

    # Overview
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Questions asked", total_questions)
    col2.metric("Quizzes completed", total_quizzes)
    col3.metric("Average quiz score", f"{average_score}%")
    col4.metric(
        "Goals completed",
        f"{completed_goals}/{total_goals}",
    )

    st.divider()

    # Quiz performance
    st.markdown("### 📝 Quiz performance")

    if quiz_history:

        c1, c2, c3 = st.columns(3)

        c1.metric("Correct answers", total_correct)
        c2.metric("Questions attempted", total_quiz_questions)
        c3.metric("Overall accuracy", f"{accuracy}%")

        st.markdown("#### Recent quiz results")

        for quiz in reversed(quiz_history[-10:]):

            with st.container(border=True):

                result_col1, result_col2 = st.columns([3, 1])

                with result_col1:

                    st.write(
                        f"**{quiz.get('topic', 'Quiz')}**"
                    )

                    st.caption(quiz["time"])

                    st.progress(
                        quiz["percentage"] / 100
                    )

                with result_col2:

                    st.metric(
                        "Score",
                        f"{quiz['percentage']}%",
                        delta=(
                            f"{quiz['score']}/{quiz['total']} correct"
                        ),
                    )

    else:

        st.info(
            "No quiz results yet. Go to Quiz, generate a quiz, "
            "and submit your answers to track performance."
        )

    st.divider()

    # Learning goals
    st.markdown("### 🎯 Learning goals")

    if goals:

        st.progress(goal_percentage / 100)

        st.write(
            f"**{goal_percentage}% completed** — "
            f"{completed_goals} of {total_goals} goals finished."
        )

        for goal in goals:

            with st.container(border=True):

                st.write(f"**{goal['title']}**")

                st.caption(
                    "✅ Completed"
                    if goal["completed"]
                    else "⏳ In progress"
                )

                if goal.get("description"):
                    st.write(goal["description"])

    else:

        st.info(
            "No learning goals yet. Add goals in Learning Goals "
            "to measure your progress."
        )

    st.divider()

    # Tutor activity
    st.markdown("### 📚 Tutor activity")

    activity_col1, activity_col2 = st.columns(2)

    activity_col1.metric(
        "Recorded study questions",
        len(history),
    )

    activity_col2.metric(
        "Questions answered this session",
        total_questions,
    )

    if history:

        st.markdown("#### Recent study activity")

        for entry in history[:5]:

            with st.expander(
                f"{entry['time']} — {entry['question'][:75]}"
            ):

                st.markdown(entry["answer"])

    else:

        st.info(
            "Your tutoring activity will appear here after "
            "you ask questions."
        )

    st.divider()

    # Summary
    st.markdown("### 🏆 Your learning summary")

    if (
        total_questions == 0
        and total_quizzes == 0
        and total_goals == 0
    ):

        st.write(
            "Start by asking your tutor a question, completing "
            "a quiz, or creating your first learning goal."
        )

    else:

        st.write(
            f"You have asked **{total_questions} questions**, "
            f"completed **{total_quizzes} quizzes**, and finished "
            f"**{completed_goals} of {total_goals} learning goals**."
        )

        if total_quizzes:

            if average_score >= 80:

                st.success(
                    "Excellent quiz performance! Try harder topics next."
                )

            elif average_score >= 50:

                st.info(
                    "You're making progress. Review missed answers "
                    "and practise again."
                )

            else:

                st.warning(
                    "Review your study material and practise more questions."
                )


elif st.session_state.page == "Study History":

    st.subheader("📜 Study History")

    if not st.session_state.history:

        st.info(
            "Your tutor questions and explanations will appear here."
        )

    else:

        st.write(
            f"Recorded questions: {len(st.session_state.history)}"
        )

        for index, entry in enumerate(st.session_state.history):

            with st.expander(
                f"📖 {entry['time']} — {entry['question'][:100]}"
            ):

                st.caption(f"Level: {entry['level']}")

                st.markdown("**Your question**")
                st.write(entry["question"])

                st.markdown("**Tutor's explanation**")
                st.markdown(entry["answer"])

                st.download_button(
                    "⬇️ Download explanation",
                    data=entry["answer"],
                    file_name=f"study_answer_{index + 1}.md",
                    mime="text/markdown",
                    key=f"history_download_{index}",
                )

        history_export = "\n\n---\n\n".join(
            [
                (
                    f"# Study session — {entry['time']}\n\n"
                    f"**Question:** {entry['question']}\n\n"
                    f"**Level:** {entry['level']}\n\n"
                    f"{entry['answer']}"
                )
                for entry in st.session_state.history
            ]
        )

        st.download_button(
            "📥 Export all study history",
            data=history_export,
            file_name="study_history.md",
            mime="text/markdown",
            use_container_width=True,
        )

        if st.button("🗑️ Clear study history"):

            st.session_state.history = []
            st.rerun()



elif st.session_state.page == "Learning Goals":

    st.subheader("🎯 Learning Goals")

    st.write(
        "Set goals and mark them complete as you make progress."
    )

    with st.form(
        "add_goal_form",
        clear_on_submit=True,
    ):

        goal_title = st.text_input(
            "Goal",
            placeholder="For example: Understand Python functions",
        )

        goal_description = st.text_area(
            "Description (optional)",
            placeholder="What do you want to achieve?",
            height=90,
        )

        add_goal_submitted = st.form_submit_button(
            "➕ Add learning goal",
            use_container_width=True,
        )

    if add_goal_submitted:

        if not goal_title.strip():

            st.warning("Please enter a goal title.")

        else:

            st.session_state.goals.append(
                {
                    "title": goal_title.strip(),
                    "description": goal_description.strip(),
                    "completed": False,
                    "created_at": datetime.now().strftime(
                        "%Y-%m-%d %H:%M"
                    ),
                }
            )

            st.success("Learning goal added.")
            st.rerun()

    st.divider()

    st.markdown("### Your goals")

    if not st.session_state.goals:

        st.info("No goals yet. Add your first goal above.")

    else:

        for index, goal in enumerate(st.session_state.goals):

            with st.container(border=True):

                col1, col2 = st.columns([5, 1])

                with col1:

                    st.markdown(f"**{goal['title']}**")

                    if goal["description"]:
                        st.write(goal["description"])

                    st.caption(
                        f"Created: {goal['created_at']}"
                    )

                with col2:

                    completed_now = st.checkbox(
                        "Done",
                        value=goal["completed"],
                        key=f"goal_completed_{index}",
                    )

                    if completed_now != goal["completed"]:

                        st.session_state.goals[index]["completed"] = (
                            completed_now
                        )

                        st.rerun()

                if goal["completed"]:
                    st.success("Completed")
                else:
                    st.info("In progress")

                if st.button(
                    "🗑️ Delete goal",
                    key=f"delete_goal_{index}",
                ):

                    st.session_state.goals.pop(index)
                    st.rerun()



st.divider()

st.markdown(
    """
    <p class="small-note" style="text-align:center;">
        🎓 AI Personal Tutor · Learn something new every day.
    </p>
    """,
    unsafe_allow_html=True,
)