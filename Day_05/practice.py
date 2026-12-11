from langchain_core.messages import HumanMessage, AIMessage, SystemMessage # type: ignore
from langchain.chat_models import init_chat_model # type: ignore
from dotenv import load_dotenv
import os
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage # type: ignore
from langchain_core.chat_history import InMemoryChatMessageHistory # type: ignore
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder # type: ignore
from langchain_core.output_parsers import StrOutputParser  # type: ignore
from langchain_core.runnables.history import RunnableWithMessageHistory  # type: ignore




load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")


model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider = "google_genai",
    temperature=0,
    api_key=api_key
)

history = [SystemMessage(content="You are a helpful assistant. Be concise.")]

def chat(user_text):
    history.append(HumanMessage(content=user_text))
    response = model.invoke(history)       # whole history is sent
    history.append(response)               # response is already an AIMessage
    return response.content

print(chat("My name is Azmaeen."))
print(chat("What is my name?"))            # now it knows


# but this approach is not scalable, as the history grows, the model will take longer to respond. So we can use InMemoryChatMessageHistory to store the history per user and per chat in memory and only send the last few messages to the model.

# InMemoryChatMessageHistory stores the chat history per session in ram and allows you to retrieve the last few messages to send to the model. This way, you can keep the context of the conversation without sending the entire history every time. for deployed system we just need to store the history in a database and retrieve the last few messages to send to the model.

store = {}  # session_id -> InMemoryChatMessageHistory or history object

def get_chat_session_history(session_id):
    if session_id  not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]



# RunnableWithMessageHistory is a wrapper around the model that allows you to run the model with a chat history. It takes a model and a chat history and returns a function that takes a user message and returns the model's response. It also updates the chat history with the user message and the model's response.


chat_prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Be concise."),
    MessagesPlaceholder(variable_name="history"),    # this is where the chat history will be inserted
    ("human", "{user_input}"),
])


chain = chat_prompt_template | model | StrOutputParser()


wrapped_chain = RunnableWithMessageHistory(
    chain,
    get_chat_session_history,
    input_messages_key="user_input",
    history_messages_key="history"
)

res1 = wrapped_chain.invoke(
    {
        "user_input": "My name is Azmaeen.",
    },
    config={
        "configurable": {
            "session_id": "user_1"
        }
    }
)

print(res1)

res2 = wrapped_chain.invoke(
    {
        "user_input": "What is my name?",
    },
    config={
        "configurable": {
            "session_id": "user_1"
        }
    }
)

print(res2)


# separate session does not leak
config_a = {"configurable": {"session_id": "user_A"}}
config_b = {"configurable": {"session_id": "user_B"}}

wrapped_chain.invoke({"user_input": "My favorite language is Python."}, config=config_a)

print(wrapped_chain.invoke({"user_input": "What is my favorite language?"}, config=config_a))  # Python
print(wrapped_chain.invoke({"user_input": "What is my favorite language?"}, config=config_b))  # does not know



# inspecting the history of a session
for msg in get_chat_session_history("user_A").messages:
    print(type(msg).__name__, "->", msg.content)