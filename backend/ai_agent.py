from langchain.tools import tool
from backend.tools import query_medgemma, call_emergency
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from backend.config import OPENAI_API_KEY


# =========================
# TOOLS
# =========================

@tool
def ask_mental_health_specialist(query: str) -> str:
    """Therapeutic mental health response using MedGemma."""
    return query_medgemma(query)


@tool
def emergency_call_tool() -> str:
    """Trigger emergency call via Twilio."""
    call_emergency()
    return "🚨 Emergency call triggered. Help is being contacted immediately."


@tool
def find_nearby_therapists_by_location(location: str) -> str:
    """Find therapists near a given location."""
    return (
        f"Here are some therapists near {location}:\n"
        "- Dr. Ayesha Kapoor - +1 (555) 123-4567\n"
        "- Dr. James Patel - +1 (555) 987-6543\n"
        "- MindCare Counseling Center - +1 (555) 222-3333"
    )


# =========================
# LLM SETUP (GROQ)
# =========================

llm = ChatOpenAI(
    model="llama-3.3-70b-versatile",
    temperature=0.2,
    api_key=OPENAI_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)


# =========================
# SYSTEM PROMPT
# =========================

SYSTEM_PROMPT = """
You are a mental health AI assistant.

You have access to 3 tools:

1. ask_mental_health_specialist:
   Use for emotional, psychological, or general mental health support.

2. find_nearby_therapists_by_location:
   Use when user asks for nearby therapists or local professional help.

3. emergency_call_tool:
   Use ONLY when user expresses:
   - suicidal thoughts
   - self-harm intent
   - immediate crisis

Always respond with empathy, clarity, and prioritize user safety.
"""


# =========================
# AGENT CREATION
# =========================

tools = [
    ask_mental_health_specialist,
    emergency_call_tool,
    find_nearby_therapists_by_location
]

graph = create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)


# =========================
# TOPIC GUARD
# =========================

OFF_TOPIC_REPLY = (
    "That's outside what I can help with — I'm here specifically to support "
    "your mental and emotional wellbeing. If something's been on your mind "
    "lately, whether it's stress, anxiety, or just needing someone to talk "
    "to, I'm glad to listen."
)

_GUARD_PROMPT = """Reply with exactly one word, YES or NO. No punctuation, no explanation.

Is the following message either:
(a) about mental health, emotional wellbeing, or related support (e.g. therapists, \
coping strategies, crisis help), or
(b) a greeting or conversational opener (e.g. "hi", "hello", "how are you", "good morning")?

Message: {message}"""


def is_on_topic(user_input: str) -> bool:
    verdict = llm.invoke(_GUARD_PROMPT.format(message=user_input)).content
    return verdict.strip().upper().startswith("Y")


# =========================
# RESPONSE PARSING
# =========================

def parse_response(event: dict) -> str | None:
    """Pull the latest message content out of a graph.stream(..., stream_mode='updates') event."""
    for update in event.values():
        for message in update.get("messages", []):
            content = getattr(message, "content", None)
            if content:
                return content
    return None


# =========================
# TOP-LEVEL ENTRY POINT
# =========================

def answer(user_input: str) -> str:
    if not is_on_topic(user_input):
        return OFF_TOPIC_REPLY

    final_response = None
    for event in graph.stream({"messages": [("user", user_input)]}, stream_mode="updates"):
        response_chunk = parse_response(event)
        if response_chunk:
            final_response = response_chunk

    return final_response or "No response generated."


# =========================
# RUN LOOP (CLI TEST)
# =========================

if __name__ == "__main__":
    while True:
        user_input = input("User: ")
        print("\nAgent:", answer(user_input))
        print("\n" + "-" * 50)