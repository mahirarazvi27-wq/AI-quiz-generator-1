import json
import os
import streamlit as st
from groq import Groq

# Free-tier model on Groq (verify in Groq Console if needed)
FREE_MODEL = "openai/gpt-oss-20b"


@st.cache_resource
def get_groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", "")
    if not api_key:
        st.error("GROQ_API_KEY is not set. Set it in your environment or .streamlit/secrets.toml.")
        st.stop()
    return Groq(api_key=api_key)


def generate_quiz(topic: str, num_questions: int, difficulty: str) -> list[dict]:
    client = get_groq_client()

    system_prompt = (
        "You are a quiz generator. Return ONLY valid JSON matching this exact structure:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "question": "string",\n'
        '      "options": ["A) ...", "B) ...", "C) ...", "D) ..."],\n'
        '      "answer": "A",\n'
        '      "explanation": "Brief explanation"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Always provide 4 options labeled A), B), C), D), and set 'answer' to just the single letter A, B, C, or D."
    )

    user_prompt = (
        f"Create {num_questions} {difficulty} multiple-choice questions about: {topic}"
    )

    response = client.chat.completions.create(
        model=FREE_MODEL,
        temperature=0.4,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = response.choices[0].message.content or "{}"
    data = json.loads(content)
    questions = data.get("questions", [])
    if not isinstance(questions, list):
        raise ValueError("Invalid quiz structure returned by model.")
    return questions


def init_state() -> None:
    defaults = {
        "questions": [],
        "current_idx": 0,
        "score": 0,
        "submitted": False,
        "finished": False,
        "last_correct": None,
        "history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def reset_quiz() -> None:
    st.session_state.questions = []
    st.session_state.current_idx = 0
    st.session_state.score = 0
    st.session_state.submitted = False
    st.session_state.finished = False
    st.session_state.last_correct = None
    st.session_state.history = []


def main() -> None:
    st.set_page_config(page_title="Groq AI Quiz Generator", page_icon="🧠", layout="centered")
    init_state()

    st.title("AI Quiz Generator")
    st.caption(f"Powered by Groq free model: `{FREE_MODEL}`")

    with st.sidebar:
        st.header("Quiz Setup")
        topic = st.text_input("Topic", value="Python programming")
        num_questions = st.slider("Number of questions", min_value=1, max_value=10, value=5)
        difficulty = st.selectbox("Difficulty", options=["easy", "medium", "hard"], index=1)

        if st.button("Generate Quiz", type="primary", use_container_width=True):
            if not topic.strip():
                st.warning("Please enter a topic.")
            else:
                with st.spinner("Generating questions..."):
                    try:
                        qs = generate_quiz(topic.strip(), num_questions, difficulty)
                        if not qs:
                            st.error("No questions returned. Try again.")
                        else:
                            reset_quiz()
                            st.session_state.questions = qs
                            st.rerun()
                    except (json.JSONDecodeError, ValueError) as exc:
                        st.error(f"Could not parse model response as JSON: {exc}")
                    except Exception as exc:
                        st.error(f"Groq API error: {exc}")

        if st.session_state.questions:
            st.divider()
            if st.button("Restart Quiz", use_container_width=True):
                reset_quiz()
                st.rerun()

    questions = st.session_state.questions

    if not questions:
        st.info("Configure a topic in the sidebar and click **Generate Quiz** to begin.")
        return

    if st.session_state.finished:
        total = len(questions)
        score = st.session_state.score
        st.subheader("Quiz Complete")
        st.metric("Final Score", f"{score} / {total}")

        for item in st.session_state.history:
            status = "✅" if item["is_correct"] else "❌"
            with st.expander(f"{status} Q{item['num']}: {item['question']}"):
                st.write(f"**Your answer:** {item['user_choice']}")
                st.write(f"**Correct answer:** {item['correct_answer']}")
                if item.get("explanation"):
                    st.write(f"**Explanation:** {item['explanation']}")

        if st.button("Start New Quiz", type="primary"):
            reset_quiz()
            st.rerun()
        return

    idx = st.session_state.current_idx
    q = questions[idx]
    total = len(questions)

    st.progress((idx + (1 if st.session_state.submitted else 0)) / total)
    st.markdown(f"**Score:** `{st.session_state.score}`  |  **Question:** `{idx + 1} of {total}`")
    st.subheader(q["question"])

    options = q.get("options", [])
    choice = st.radio(
        "Select an option:",
        options=options,
        key=f"q_{idx}_radio",
        disabled=st.session_state.submitted,
    )

    if not st.session_state.submitted:
        if st.button("Submit Answer", type="primary"):
            selected_letter = choice.strip().upper()[:1] if choice else ""
            correct_letter = str(q.get("answer", "")).strip().upper()[:1]
            is_correct = selected_letter == correct_letter

            st.session_state.submitted = True
            st.session_state.last_correct = is_correct
            if is_correct:
                st.session_state.score += 1

            st.session_state.history.append(
                {
                    "num": idx + 1,
                    "question": q["question"],
                    "user_choice": choice,
                    "correct_answer": correct_letter,
                    "is_correct": is_correct,
                    "explanation": q.get("explanation", ""),
                }
            )
            st.rerun()
    else:
        correct_letter = str(q.get("answer", "")).strip().upper()[:1]
        if st.session_state.last_correct:
            st.success("Correct!")
        else:
            st.error(f"Incorrect. Correct answer: **{correct_letter}**")

        if q.get("explanation"):
            st.info(f"**Explanation:** {q['explanation']}")

        next_label = "See Final Score" if idx + 1 >= total else "Next Question"
        if st.button(next_label, type="primary"):
            st.session_state.submitted = False
            st.session_state.last_correct = None
            if idx + 1 >= total:
                st.session_state.finished = True
            else:
                st.session_state.current_idx += 1
            st.rerun()


if __name__ == "__main__":
    main()