# stateful_trip_agent.py
import os
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# -------------------------------
# Environment Setup
# -------------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL_NAME", "gemini-2.0-flash")
base_url = os.getenv(
    "GEMINI_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# -------------------------------
# FastAPI App
# -------------------------------
app = FastAPI(title="Stateful Travel & Trip Planner Agent")

# -------------------------------
# LLM
# -------------------------------
llm = ChatOpenAI(
    model=model_name,
    api_key=api_key,
    base_url=base_url
)

# -------------------------------
# Prompt with Memory
# -------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a smart travel and trip planner assistant. "
     "You remember destinations, duration, and preferences shared earlier."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}")
])

# -------------------------------
# Session Memory Store
# -------------------------------
store = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


# -------------------------------
# Core LCEL Chain
# -------------------------------
core_chain = prompt | llm

# -------------------------------
# Stateful Chain
# -------------------------------
stateful_chain = RunnableWithMessageHistory(
    core_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# -------------------------------
# API Models
# -------------------------------
class ChatInput(BaseModel):
    input: str
    session_id: str

# -------------------------------
# Endpoints
# -------------------------------
@app.get("/new-session")
def new_session():
    return {"session_id": str(uuid.uuid4())}

@app.post("/chat")
def chat(payload: ChatInput):
    result = stateful_chain.invoke(
        {"input": payload.input},
        config={"configurable": {"session_id": payload.session_id}}
    )

    return {
        "session_id": payload.session_id,
        "user_input": payload.input,
        "response": result.content
    }

# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("stateful_trip_agent:app", host="0.0.0.0", port=8000)

