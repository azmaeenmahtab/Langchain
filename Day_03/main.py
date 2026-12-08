import os
from langchain.chat_models import init_chat_model # type: ignore
from langchain.messages import HumanMessage, SystemMessage, AIMessage # type: ignore
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate # type: ignore
from langchain_core.prompts import MessagesPlaceholder # type: ignore
from langchain_core.output_parsers import StrOutParse, JsonOutputParser, PydanticOutputParser # type: ignore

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


