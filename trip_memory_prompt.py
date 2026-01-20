# trip_memory_prompt.py
import os
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage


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

# -------------------------------
# FastAPI App
# -------------------------------
app = FastAPI(title="Memory-Aware Prompt Demo")

# -------------------------------
# LLM
# -------------------------------
llm = ChatOpenAI(
    model=model_name,
    api_key=api_key,
    base_url=base_url
)

# -------------------------------
# Memory-Aware Prompt
# -------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful travel assistant. "
     "You remember trip details shared earlier in the conversation."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}")
])

# -------------------------------
# Manual Chat History (Demo Memory)
# -------------------------------
chat_history = [
    HumanMessage(content="I want to plan a trip to Goa"),
    AIMessage(content="Great! How many days are you planning to stay?")
]

# -------------------------------
# Endpoint
# -------------------------------
@app.get("/trip_chat")
def trip_chat(input: str):
    # Append user message
    chat_history.append(HumanMessage(content=input))

    # Format prompt with memory
    messages = prompt.format_messages(
        input=input,
        chat_history=chat_history
    )

    # Call LLM
    response = llm.invoke(messages)

    # Append AI response
    chat_history.append(AIMessage(content=response.content))

    return {
        "user_input": input,
        "response": response.content,
        "memory_size": len(chat_history)
    }

# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("trip_memory_prompt:app", host="0.0.0.0", port=8000)

