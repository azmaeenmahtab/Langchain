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

load_dotenv()

try:
    api_key = os.getenv("GEMINI_API_KEY")
except Exception as e:
    print("Error loading environment variables:", e)
    api_key = None



model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider = "google_genai",
    temperature=0,
    api_key=api_key
)



# a normal chain in Langchain 
# dict of variables → prompt template → chat model → output parser → result



prompt_template = ChatPromptTemplate.from_messages([
    ("system" , "You are a {role}. Always answer in {language}. Be concise."),
    ("human" , "Explain {topic} to a {level} in {n} sentences. Give response in JSON format with keys 'topic' and 'explanation'.")
])

print(prompt_template.messages)


# LCEL is a way of writing chains using pipe operator (|).

chain = prompt_template | model | StrOutputParser()
print(type(chain))
# <class 'langchain_core.runnables.base.RunnableSequence'>

# behind the scene , chain creates a runnable sequence of the components in the chain.
# we can also create a runnable sequence of the components in the chain using RunnableSequence class.
chain = RunnableSequence(prompt_template, model, StrOutputParser())
# runnables are the components of langchian like prompt template, chat model, output parser etc. which can be run in a sequence to get the final result.
# runnables share same interface like chain.invoke(), model.invoke(), prompt_template.invoke() etc, also the interface shares more functions like batch_invoke() or batch() , streaming_invoke() or stream() etc. which can be used to run the chain in different ways.



# multi step chain - two models calls in one chain
summarize_prompt = ChatPromptTemplate.from_template(
    "Summarize in 2 sentences:\n{text}"
)
translate_prompt = ChatPromptTemplate.from_template(
    "Translate to {language}:\n{summary}"
)

summarize_chain = summarize_prompt | model | StrOutputParser()

full_chain = (
    {
        "summary": summarize_chain,
        "language": itemgetter("language"),
    }
    | translate_prompt
    | model
    | StrOutputParser()
)

result = full_chain.invoke({
    "text": "Quantum computing uses qubits that can be in many states at once...",
    "language": "Bengali",
})

print(result)


# RunnableLambda - any function can become a chain step. 
from langchain_core.runnables import RunnableLambda # type: ignore

def to_uppercase(text: str) -> str:
    return text.upper()

chain_with_lambda = prompt_template | model | StrOutputParser() | RunnableLambda(to_uppercase)
