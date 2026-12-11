import os
from langchain.chat_models import init_chat_model # type: ignore
from langchain.messages import HumanMessage, SystemMessage, AIMessage # type: ignore
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate # type: ignore
from langchain_core.prompts import MessagesPlaceholder # type: ignore
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, PydanticOutputParser # type: ignore
from pydantic import BaseModel, Field, ValidationError # type: ignore
from langchain_core.exceptions import OutputParserException # type: ignore
from typing import Literal
from langchain_core.runnables import RunnableSequence # type: ignore
from operator import itemgetter, attrgetter, methodcaller
from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory # type: ignore
from langchain_core.runnables.history import RunnableWithMessageHistory  # type: ignore




load_dotenv()

try:
    api_key = os.getenv("GEMINI_API_KEY")
except Exception as e:
    print("Error loading environment variables:", e)
    api_key = None



model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider = "google_genai",
    api_key=api_key
)


prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Be concise. Always answer in JSON format with keys 'topic' and 'explanation'."),
    MessagesPlaceholder(variable_name="history"),    # this is where the chat history will be inserted
    ("human", "{user_input}"),
])

# prompt_value = prompt_template.invoke({"user_input": "Explain Langchain to a beginner in 3 sentences."})

# response = model.invoke(prompt_value)

# print(response.content)


class ResponseModel(BaseModel):
    topic: str
    explanation: str

chain = prompt_template | model

store = {}  # session_id -> InMemoryChatMessageHistory or history object

def get_chat_session_history(session_id):
    if session_id  not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]




memory_consistent_chain = RunnableWithMessageHistory(
    chain,  # cause runnablewithmessagehistory saves str or aimessage to the history, so we need to pass the chain which returns str or ai message to it.
    get_chat_session_history,
    input_messages_key="user_input",
    history_messages_key="history"
)

full_chain = memory_consistent_chain | PydanticOutputParser(pydantic_object=ResponseModel) # after that storing procedure we are passing the output to pydantic output parser to validate the output and return the pydantic object.

resilient_chain = full_chain.with_retry(
    stop_after_attempts=3,
    wait_exponential_jitter= True
)

def ask(user_input: str, session_id: str):
    user_input = (user_input or "").strip()      # also catches "   " (spaces only)

    if not user_input:
        return {"error": "Please type a message first."}

    try:
        result = resilient_chain.invoke(
            {"user_input": user_input},
            config={"configurable": {"session_id": session_id}},
        )
        return {"ok": True, "data": result}
    
    except OutputParserException:
        return {"ok": False, "error": "Model returned an invalid format. Try again."}
    except ValueError as e:
        return {"ok": False, "error": "Service is busy or unavailable. Please try again."}

print("Your assistant is ready! Type your message below. Type 'exit' to quit.")

while True:
    user_input = input("You: ")
    if user_input.lower().strip() == "exit":
        break

    session_id = input("Enter session ID for your chat history (e.g., 'user_1', 'user_2'): ").strip().lower()
    response = ask(user_input, session_id)
    print("Assistant:", response)