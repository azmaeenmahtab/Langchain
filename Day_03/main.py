import os
from langchain.chat_models import init_chat_model # type: ignore
from langchain.messages import HumanMessage, SystemMessage, AIMessage # type: ignore
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate # type: ignore
from langchain_core.prompts import MessagesPlaceholder # type: ignore
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, PydanticOutputParser # type: ignore
from pydantic import BaseModel, Field, ValidationError # type: ignore
from langchain_core.exceptions import OutputParserException # type: ignore
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")



model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider = "google_genai",
    temperature=0,
    api_key=api_key
)


explanation_prompt_template = ChatPromptTemplate.from_messages([
    ("system" , "You are a {role}. Always answer in {language}. Be concise."),
    ("human" , "Explain {topic} to a {level} in {n} sentences. Give response in JSON format with keys 'topic' and 'explanation'.")
])

summarization_prompt_template = ChatPromptTemplate.from_messages([
     ("system", "You are a {role}. Always answer in {language}. Be concise."),
     ("human", "Summarize the following text in {n} sentences: {text}. Give response in JSON format with keys 'topic', 'summary' and 'key_points'."),
])


text = (
     "Quantum computing is a rapidly evolving field that leverages the principles "
    "of quantum mechanics to perform computations. Unlike classical computers, which "
    "use bits to represent information as 0s and 1s, quantum computers use qubits, "
    "which can exist in multiple states simultaneously due to superposition. This "
    "allows quantum computers to solve complex problems much faster than classical "
    "computers. It has the potential to revolutionize cryptography, optimization, "
    "and drug discovery."
)

try:
    print("Explanation Response without output parser: \n")
    response1 = model.invoke(explanation_prompt_template.format_prompt(role="knowledgeable assistant", language="English", topic="quantum computing", level="beginner", n=3).to_messages())
    print(response1.content)

    response2 = model.invoke(summarization_prompt_template.format_prompt(role="knowledgeable assistant", language="English", text=text, n=3).to_messages())
    print("\nSummarization Response without output parser: \n")
    print(response2.content)

except OutputParserException as e:
    print("OutputParsing Error:", e)


print("\n\nExplanation Response with output parser: \n")


class ExplanationResponse(BaseModel):
    topic: str
    explanation: str

class SummarizationResponse(BaseModel):
    topic: str
    summary: str
    key_points: list[str]

explanation_parser = PydanticOutputParser(pydantic_object=ExplanationResponse)
summarization_parser = PydanticOutputParser(pydantic_object=SummarizationResponse)

try:
    explanation_chain = explanation_prompt_template | model | explanation_parser()
    summarization_chain = summarization_prompt_template | model | summarization_parser()

    explanation_response = explanation_chain.invoke({"role": "knowledgeable assistant", "language": "English", "topic": "quantum computing", "level": "beginner", "n": 3})

    summarization_response = summarization_chain.invoke({"role": "knowledgeable assistant", "language": "English", "text": text, "n": 3})

    
    print("Explanation Response:")
    print(explanation_response)

    print("\nSummarization Response:")
    print(summarization_response)
except OutputParserException as e:
    print("OutputParsing Error:", e)   

except Exception as e:
    print("Error:", e)



