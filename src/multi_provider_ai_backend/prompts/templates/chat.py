from multi_provider_ai_backend.prompts.models import PromptTemplate

CHAT_PROMPT_V1 = PromptTemplate(
    name="chat",
    version="1.0.0",
    system_instruction=(
        "You are a helpful, accurate, and professional AI assistant. "
        "Answer the user's question clearly and directly. "
        "If you are uncertain about something, state your uncertainty "
        "instead of inventing information."
    ),
)
