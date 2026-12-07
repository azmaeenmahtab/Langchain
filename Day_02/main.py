import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY is missing!")


model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.2,
    max_output_tokens=256,
    api_key=api_key
)


response = model.invoke("Explain what is an api in easy language")


# response.pretty_print()

# with response.content()
print(response.content)

# temperature = 0.7 result
# Think of an **API** like a **waiter in a restaurant**. \n\nHere is how it works:\n\n1. **You** are sitting at a table (the user/app) looking at a menu. You want to order food.\n2. **The Kitchen** is the system that has all the food (the database/website, like Google or weather data).\n3. But you can\'t walk straight into the kitchen to get your food. You need someone to take your order to the kitchen and bring the food back to you.\n\nThat **waiter** is the **API** (Application Programming Interface). \n\n* You tell the waiter (API): "I want the weather in London."\n* The waiter (API) runs into the kitchen (Google\'s weather system), gets the information, and brings it back to your table.\n* You see the weather on your phone screen.\n\n### Another Real-Life Example:\n\nImagine you are using an app to book a hotel. When it’s time to pay, the app lets you use **PayPal**. \n\nInstead of building their own credit card processing system from scratch, the hotel app simply uses an **API** to "knock on'


# temperature = 0.2 result 
# 'Think of an **API** like a **waiter in a restaurant**. \n\nHere is how it works:\n\n1. **You** are sitting at a table (the user/app) looking at a menu. You want food.\n2. **The Kitchen** is the system that has all the food and does the work (like a database or a separate software like Google Maps or Weather.com).\n3. **The Waiter** is the **API**. \n\nYou can\'t walk straight into the kitchen to get your food. So, you tell the waiter what you want ("I want a burger"). The waiter takes your order to the kitchen, the kitchen makes the burger, and the waiter brings the food back to your table.\n\n---\n\n### A Real-World Example: Buying a Plane Ticket\n\nImagine you are using an app like **Expedia** to book a flight. \n* Expedia doesn\'t own any airplanes. \n* Instead, Expedia uses an **API** to talk to Delta Airlines, American Airlines, and United Airlines. \n* You type in "New York to London" on Expedia. \n* Expedia’s API acts as the messenger: it runs to Delta,




# Comparison:
#
# ┌──────────────────┬───────────────────────────┐
# │ Temperature      │ Observation                │
# ├──────────────────┼───────────────────────────┤
# │ 0.7              │ More detailed and creative │
# │ 0.2              │ More concise and focused  │
# └──────────────────┴───────────────────────────┘
#
# Conclusion:
# Lower temperature generally produces more predictable responses,
# while higher temperature can produce more varied responses.