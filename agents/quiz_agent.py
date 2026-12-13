

import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Check your .env file."
        )
    return genai.Client(api_key=api_key)


def generate_quiz(topic, context, n=5):
    context_text = "\n\n".join(context) if context else (
        "No uploaded study material was found."
    )

    prompt = f"""
Create exactly {n} multiple-choice questions about {topic}.

Use the following study material when relevant:
{context_text}

Return only valid JSON, without Markdown fences, in this format:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": "Exact text of the correct option",
      "explanation": "Why the answer is correct"
    }}
  ]
}}

Requirements:
- Each question must have exactly four options.
- The answer must exactly match one option.
- Questions should test understanding, not just memorization.
- Return exactly {n} questions.
"""

    gemini_client = client()

    try:
        response = gemini_client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )
    finally:
        gemini_client.close()

    if not response.text:
        raise ValueError("Gemini returned an empty quiz response.")

    try:
        data = json.loads(response.text)
        questions = data["questions"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ValueError(
            "Gemini did not return valid quiz JSON. Try again."
        ) from e

    if len(questions) != n:
        raise ValueError(
            f"Expected {n} questions, received {len(questions)}."
        )

    for q in questions:
        if len(q.get("options", [])) != 4:
            raise ValueError(
                "A quiz question must have exactly four options."
            )

        if q.get("answer") not in q["options"]:
            raise ValueError(
                "Quiz answer doesn't match any of its options."
            )

    return questions


def evaluate_answer(question, selected, correct):
    if selected == correct:
        return {
            "correct": True,
            "feedback": "Correct!"
        }

    return {
        "correct": False,
        "feedback": f"Not quite. The correct answer is: {correct}"
    }
