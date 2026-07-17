from langchain.tools import tool
from backend.tools import query_medgemma, call_emergency
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from backend.config import OPENAI_API_KEY


# =========================
# TOOLS
# =========================

@tool(return_direct=True)
def ask_mental_health_specialist(query: str) -> str:
    """Therapeutic mental health response using MedGemma."""
    return query_medgemma(query)


CRISIS_FALLBACK_MESSAGE = (
    "🚨 I want to make sure you get real help right now. "
    "I tried to place an emergency call but couldn't get through automatically. "
    "Please reach out immediately to KIRAN, India's 24/7 mental health helpline, "
    "at 1800-599-0019, or contact your local emergency services. You matter, "
    "and immediate support is available."
)


def trigger_emergency_response() -> str:
    if call_emergency():
        return "🚨 Emergency call triggered. Help is being contacted immediately."
    return CRISIS_FALLBACK_MESSAGE


@tool
def emergency_call_tool() -> str:
    """Trigger emergency call via Twilio."""
    return trigger_emergency_response()


@tool(return_direct=True)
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
# MESSAGE GUARD (single classification call)
# =========================

OFF_TOPIC_REPLY = (
    "That's outside what I can help with — I'm here specifically to support "
    "your mental and emotional wellbeing. If something's been on your mind "
    "lately, whether it's stress, anxiety, or just needing someone to talk "
    "to, I'm glad to listen."
)

GENERIC_FALLBACK = "I'm having a little trouble responding right now. Could you try sending that again?"

_CLASSIFY_PROMPT = """Classify the message below into exactly one label: CRISIS, ON_TOPIC, or OFF_TOPIC.
Reply with exactly one word — CRISIS, ON_TOPIC, or OFF_TOPIC. No punctuation, no explanation.

- CRISIS: indicates suicidal thoughts, self-harm intent, or an immediate personal safety crisis.
- ON_TOPIC: about mental health, emotional wellbeing, or related support (e.g. therapists, \
coping strategies), OR a greeting/conversational opener (e.g. "hi", "hello", "how are you").
- OFF_TOPIC: anything else (general knowledge, coding, math, news, etc).

Message: {message}"""


def classify_message(user_input: str) -> str:
    verdict = llm.invoke(_CLASSIFY_PROMPT.format(message=user_input)).content.strip().upper()
    if verdict.startswith("CRISIS"):
        return "CRISIS"
    if verdict.startswith("ON_TOPIC") or verdict.startswith("ON TOPIC"):
        return "ON_TOPIC"
    return "OFF_TOPIC"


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
    try:
        label = classify_message(user_input)
    except Exception as e:
        print(f"Classification failed: {e}")
        return GENERIC_FALLBACK

    if label == "CRISIS":
        return trigger_emergency_response()

    if label == "OFF_TOPIC":
        return OFF_TOPIC_REPLY

    # The model occasionally returns an empty completion with no tool call;
    # one retry resolves this without surfacing a confusing empty reply.
    for _ in range(2):
        try:
            final_response = None
            for event in graph.stream({"messages": [("user", user_input)]}, stream_mode="updates"):
                response_chunk = parse_response(event)
                if response_chunk:
                    final_response = response_chunk
            if final_response:
                return final_response
        except Exception as e:
            print(f"Agent invocation failed: {e}")

    return GENERIC_FALLBACK


# =========================
# RUN LOOP (CLI TEST)
# =========================

if __name__ == "__main__":
    while True:
        user_input = input("User: ")
        print("\nAgent:", answer(user_input))
        print("\n" + "-" * 50)