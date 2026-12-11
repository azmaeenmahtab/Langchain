import os
import logging
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- menu ----------------
MENU = {
    "margherita pizza": 450,
    "chicken burger": 150,
    "french fries": 80,
    "pasta alfredo": 70,
    "coke": 50,
}

def menu_text() -> str:
    return "\n".join(f"- {name}: ৳{price}" for name, price in MENU.items())

# ---------------- structured output ----------------
class OrderItem(BaseModel):
    name: str = Field(description="Menu item name, exactly as written in the menu")
    quantity: int = Field(default=1, ge=1, description="How many of this item")

class BotAction(BaseModel):
    intent: Literal[
        "greeting", "show_menu", "add_item", "remove_item",
        "show_order", "confirm_order", "cancel_order", "other",
    ]
    items: list[OrderItem] = Field(
        default_factory=list,
        description="Items the customer wants to add or remove. Empty for other intents.",
    )
    reply: str = Field(
        default="",
        description="Short friendly reply. Only used for greeting or other.",
    )

# ---------------- langchain setup ----------------
model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai",
    api_key=os.getenv("GEMINI_API_KEY"),
)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are the ordering assistant of a small restaurant. "
     "Read the customer's message and fill the required fields.\n\n"
     "Menu:\n{menu}\n\n"
     "Current cart:\n{cart}\n\n"
     "Rules:\n"
     "- Map items to the exact menu names (for example 'burger' means 'chicken burger').\n"
     "- Only use items from the menu. Never invent items or prices.\n"
     "- Use the cart and previous messages to understand words like 'it' or 'that'.\n"
     "- For greeting or other, write a short friendly reply and guide the customer to order.\n"
     "- If the customer asks for something that is not on the menu, use intent 'other' "
     "and say it is not available."),
    MessagesPlaceholder("history"),
    ("human", "{text}"),
])

chain = prompt | model.with_structured_output(BotAction)

# ---------------- per-chat state ----------------
sessions: dict[int, dict] = {}   # chat_id -> {"cart": {...}, "history": [...]}

def get_session(chat_id: int) -> dict:
    return sessions.setdefault(chat_id, {"cart": {}, "history": []})

def cart_text(cart: dict) -> str:
    if not cart:
        return "(empty)"
    lines = [f"- {qty} x {name} (৳{MENU[name] * qty})" for name, qty in cart.items()]
    total = sum(MENU[name] * qty for name, qty in cart.items())
    return "\n".join(lines) + f"\nTotal: ৳{total}"

# ---------------- business logic ----------------
def apply_action(session: dict, action: BotAction) -> str:
    cart = session["cart"]

    if action.intent in ("greeting", "other"):
        return action.reply or "How can I help you? Type /menu to see our food."

    if action.intent == "show_menu":
        return f"Our menu:\n{menu_text()}"

    if action.intent == "show_order":
        return f"Your order:\n{cart_text(cart)}"

    if action.intent in ("add_item", "remove_item"):
        unknown = []
        for item in action.items:
            name = item.name.lower().strip()
            if name not in MENU:
                unknown.append(item.name)
                continue
            if action.intent == "add_item":
                cart[name] = cart.get(name, 0) + item.quantity
            else:
                cart[name] = cart.get(name, 0) - item.quantity
                if cart[name] <= 0:
                    del cart[name]

        text = f"Updated! Your order:\n{cart_text(cart)}"
        if unknown:
            text += f"\n\nSorry, we do not have: {', '.join(unknown)}."
        return text

    if action.intent == "confirm_order":
        if not cart:
            return "Your order is empty. Tell me what you would like!"
        summary = cart_text(cart)
        cart.clear()
        return f"Order placed! Thank you.\n{summary}"

    if action.intent == "cancel_order":
        cart.clear()
        return "Your order is cancelled."

    return "Sorry, I did not understand that."

# ---------------- telegram handlers ----------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Welcome! Tell me what you would like to eat.\n\n"
        f"Our menu:\n{menu_text()}"
    )

async def show_menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(f"Our menu:\n{menu_text()}")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (update.message.text or "").strip()
    if not text:
        return

    session = get_session(update.effective_chat.id)

    try:
        action = await chain.ainvoke({
            "menu": menu_text(),
            "cart": cart_text(session["cart"]),
            "history": session["history"][-6:],
            "text": text,
        })
        reply = apply_action(session, action)
    except Exception:
        logger.exception("Failed to process message")
        reply = "Sorry, something went wrong. Please try again."

    session["history"] += [HumanMessage(content=text), AIMessage(content=reply)]
    await update.message.reply_text(reply)

# ---------------- run ----------------
def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is missing in .env")

    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("menu", show_menu))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("Bot is running. Press Ctrl+C to stop.")
    app.run_polling()

if __name__ == "__main__":
    main()