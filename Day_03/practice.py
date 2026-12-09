import os
from langchain.chat_models import init_chat_model # type: ignore
from langchain.messages import HumanMessage, SystemMessage, AIMessage # type: ignore
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate # type: ignore
from langchain_core.prompts import MessagesPlaceholder # type: ignore
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, PydanticOutputParser # type: ignore
from pydantic import BaseModel, Field, ValidationError, OutputParserException # type: ignore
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

messages = [
    SystemMessage(content="You are a helpful assistant that translates English to French."),
    HumanMessage(content="Translate the following English text to French: 'Hello, how are you?'")
]

# response = model.invoke(messages)

# print(response.content)


# for chaining
# messages.append(response)
messages.append(HumanMessage(content="Translate the following English text to French: 'What is your name?'"))
# model.invoke(messages)


# PromptTemplate and ChatPromptTemplate can be used to create more complex prompts and manage the conversation flow.

prompt_template = PromptTemplate.from_template(
    "Explain {topic} to a {level} in {n} sentences."
)

formatted_prompt = prompt_template.format(
    topic="quantum computing", 
    level="beginner", 
    n=3)

print(formatted_prompt)

# response = model.invoke(formatted_prompt)

# print(response.content)


chat_prompt_template = ChatPromptTemplate.from_messages([
    SystemMessage(content="You are a {role}. Always answer in {language}. Be concise."),
    HumanMessage(content="Explain {topic} in {n} sentences.")
])

messages = chat_prompt_template.format_messages(
    role="helpful assistant", 
    language="French", 
    topic="quantum computing", 
    n=3)


model.invoke(messages)


#  partial() - pre fills some variables
english_prompt_template = chat_prompt_template.partial(
    language= "english",)

english_prompt_template.invoke({"role": "tutor", "topic": "what is docker", "n": 2})


prompt = ChatPromptTemplate.from_messages([
    SystemMessage(
        content="You are a helpful assistant."
    ), 
    MessagesPlaceholder(variable_name="history"),  # inserts a whole list of messages
    HumanMessage(
        content="{input}"
    )
])


prompt.invoke(
    {
        "history": [
            HumanMessage(content="What is the capital of France?"),
            AIMessage(content="The capital of France is Paris."),
            HumanMessage(content="What is the population of Paris?")
        ],
        "input": "What is the currency used in France?"
    }
)



# output parsers make the model return the output in a specific format. 

# Pydantic is a library that defines the output data format

class Person(BaseModel):
    name: str
    age: int
    email: str = Field(..., regex=r'^\S+@\S+\.\S+$')  # Email must be a valid format


# tell the model to fill the form 
structured_model = model.with_structured_output(Person)   # now this model will follow this format 
# this line is telling the model to use this Person format. 


response = structured_model.invoke("Rahim is a 25-year-old software engineer. His email is rahim@gmail.com")

print(response)  # This will print the structured output as a Person object
print(response.name)  # Accessing the name attribute
print(response.age)   # Accessing the age attribute
print(response.email)  # Accessing the email attribute



class Review(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    score: int = Field(ge=1, le=5)  # Score must be between 1 and 5
    summary: str = Field(description="A brief summary of the review", max_length=200)


structured_model = model.with_structured_outpur(Review)
response = model.invoke("The product is great! I love it. I would give it a 5 out of 5. The best purchase I've made this year.")

print(response)  # This will print the structured output as a Review object
print(response.sentiment)  # Accessing the sentiment attribute
print(response.score)  # Accessing the score attribute

# model.invoke() always returns AIMessage Object.

# An output parser is a small tool that sits after the model and converts the raw response into the type you want.

# prompt  →  model  →  parser  →  your code
#                       ↑
#          converts AIMessage into str / dict / object


# 1. StrOutputParser: AIMessage to plain string

prompt = ChatPromptTemplate.from_messages(
    "Explain {topic} in simple terms. Be concise and clear."
)

chain = prompt | model | StrOutputParser() 
# chain = prompt | model | JsonOutputParser()  # AIMessage to dict
# chain = prompt | model | PydanticOutputParser(pydantic_object = Person)  # AIMessage to validated Pydantic object

text = chain.invoke("what is docker?")


# parser vs with_structured_output
# in with_structured_output, the model is forced to follow the format or schema  -  reliability Higher
# in output parser, the we normally get the output and then we parse it into the format we want. - reliability Lower



# validation means the output is correct before we use it 
class BasicReview(BaseModel):
    score: int = Field(ge=1, le=5)

try:
    Review(score=9)
except ValidationError as e:
    print("Invalid:", e)

# in real application
try:
    result = chain.invoke({"review": "Great phone!"})
except (OutputParserException, ValidationError):
    result = None   # or retry, or return a default

