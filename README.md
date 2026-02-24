

## Problem Statement

Extend your **Travel & Trip Planner Agent** into a **stateful conversational agent** that remembers trip details across multiple turns using **LangChain Expression Language (LCEL)** components.  
Your agent should maintain context within the same session but start fresh for new sessions.  
You will complete **two main tasks**:

---

### **Task 1 — Create a Memory-Aware Prompt**

#### Goal  
Build a prompt that can accept and display conversation history using `MessagesPlaceholder` to make the agent memory-aware.

#### Requirements  
1. Create a `ChatPromptTemplate` that includes a system message, a `MessagesPlaceholder` for chat history, and a user input placeholder.

2. Test the prompt with manually created chat history to verify that conversation history is correctly inserted into the prompt.

3. Ensure the prompt structure allows the LLM to access and reference previous conversation turns when generating responses.

---

### **Task 2 — Build a Stateful Trip Planner API**

#### Goal  
Create a FastAPI-based AI agent that remembers trip details across turns within the same session using `RunnableWithMessageHistory`.

#### Requirements  
1. Implement a session management function that returns a unique chat message history for each session ID, initializing it if it doesn't already exist.

2. Create a `ChatPromptTemplate` that includes a `MessagesPlaceholder` for chat history to enable memory-aware conversations.

3. Build a core LCEL chain that combines the prompt with the LLM.

4. Wrap the core chain using `RunnableWithMessageHistory` to enable automatic memory management per session, configuring the input and history message keys appropriately.

5. Create a FastAPI endpoint `/new-session` that generates and returns a unique session ID for each new chat.

6. Create a FastAPI endpoint `/chat` that accepts user input and session ID, invokes the stateful chain with the appropriate configuration, and returns the session ID, user input, and agent's response.

---



