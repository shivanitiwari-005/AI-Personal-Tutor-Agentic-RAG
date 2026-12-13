
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def tutor_answer(question, context=None, level="Beginner"):
    """Generate an explanation using Gemini AI."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please enter a question.")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to your .env file."
        )

    # Prepare optional study material
    if context:
        if isinstance(context, (list, tuple)):
            context_text = "\n\n".join(str(item) for item in context)
        else:
            context_text = str(context)

        context_text = context_text[:6000]
    else:
        context_text = "No PDF provided. Use general knowledge."

    # Explanation level
    styles = {
        "Beginner": (
            "Use simple words, explain step by step, "
            "and give one easy example."
        ),
        "Intermediate": (
            "Explain clearly with practical examples "
            "and useful technical details."
        ),
        "Advanced": (
            "Give a detailed, technically accurate explanation "
            "with advanced concepts where relevant."
        ),
    }

    style = styles.get(level, styles["Beginner"])

    prompt = f"""
You are a helpful AI Personal Tutor.

STUDENT QUESTION:
{question.strip()}

EXPLANATION LEVEL:
{level}

STYLE:
{style}

STUDY MATERIAL:
{context_text}

INSTRUCTIONS:
- Answer the student's actual question.
- Use the study material when relevant.
- If no useful study material exists, use general knowledge.
- Use headings and bullet points where helpful.
- For programming questions, include a simple code example.
- Keep the explanation clear and focused.
"""

    client = None

    try:
        # Timeout is in milliseconds.
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=60000,
                retry_options=types.HttpRetryOptions(
                    attempts=2
                ),
            ),
        )

        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=800,
            ),
        )

        answer = getattr(response, "text", None)

        if answer and answer.strip():
            return answer.strip()

        raise RuntimeError(
            "The AI Tutor received an empty response. Please try again."
        )

    except Exception as exc:
        message = str(exc)

        if "504" in message or "DEADLINE_EXCEEDED" in message:
            raise RuntimeError(
                "The AI Tutor is taking too long to respond. "
                "Please try again in a moment. If this keeps happening, "
                "check your internet connection and Gemini API status."
            ) from exc

        raise RuntimeError(
            f"The AI Tutor could not generate an answer: {message}"
        ) from exc

    finally:
        if client is not None:
            client.close()
