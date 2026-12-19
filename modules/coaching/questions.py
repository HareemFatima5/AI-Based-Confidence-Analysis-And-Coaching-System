"""Curated interview prompts; no external LLM or audio service needed."""
BANK = {
    "interview": {
        "general": (
            ("intro", "Tell me about yourself and the role you are looking for.", "Open with a short introduction, relevant experience and your goal."),
            ("challenge", "Describe a challenging situation and how you handled it.", "Use Situation, Task, Action, Result (STAR)."),
            ("team", "Tell me about a time you worked with a team.", "Explain your own contribution and what you learned."),
            ("strength", "What is one strength you would bring to this role?", "Support the strength with a concrete example."),
            ("growth", "Describe a skill you are currently improving.", "Explain your learning process and progress."),
        ),
        "data-science": (
            ("ds-intro", "Introduce yourself and describe a data science project you are proud of.", "Cover the problem, your role, approach and outcome."),
            ("ds-model", "How would you evaluate a model on an imbalanced classification dataset?", "Discuss the baseline, metrics, splitting strategy and limitations."),
            ("ds-clean", "How would you investigate missing values or unusual records in a new dataset?", "Explain checks, decisions and how you would avoid leakage."),
            ("ds-explain", "How would you explain a model's result to a non-technical stakeholder?", "Give an example and describe uncertainty."),
            ("ds-team", "Tell me about a technical problem you solved with a teammate.", "Describe your contribution and evidence of success."),
        ),
    },
    "viva": {
        "general": (
            ("viva-problem", "What problem does your project solve and why is it important?", "Explain the problem, proposed solution and target users."),
            ("viva-design", "Why did you choose your current design or methodology?", "Compare alternatives and explain trade-offs."),
            ("viva-validation", "How did you evaluate your results, and what limitations remain?", "Distinguish implemented functionality from validated findings."),
            ("viva-ethics", "What ethical or practical risks does your project have?", "Describe risks and concrete safeguards."),
            ("viva-next", "What would you improve if you had another month?", "Prioritize evidence-based improvements."),
        ),
    },
    "presentation": {
        "general": (
            ("pres-open", "Introduce your topic and explain why the audience should care.", "Present a clear opening and main message."),
            ("pres-evidence", "Explain your most important finding with one example.", "State the finding, evidence and interpretation."),
            ("pres-close", "Summarize your presentation and give the audience one takeaway.", "End with a concise, memorable conclusion."),
        ),
    },
}


def questions(mode, track="general"):
    """Return a safe, explicit set of practice questions."""
    bank = BANK.get(mode, {}).get(track)
    if bank is None:
        raise ValueError("Choose a supported mode and question set.")
    return [{"id": qid, "text": text, "tip": tip} for qid, text, tip in bank]


def lookup_question(mode, question_id):
    for track in BANK.get(mode, {}):
        for question in questions(mode, track):
            if question["id"] == question_id:
                return question
    raise ValueError("Question does not belong to this practice mode.")
