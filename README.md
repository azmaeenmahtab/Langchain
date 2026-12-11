# LangChain Fundamentals: 7-Day Practice

My 7-day hands-on training on building LLM apps with Python, LangChain and Google Gemini. Each `Day_0X` folder has the code for that day. The final project is a Telegram food ordering bot.

## What I Learned

| Day | Topic | What I built / learned |
|---|---|---|
| [Day 1](./Day_01) | Generative AI and LLMs | What an LLM is, how next-token prediction works, models vs providers. Sent my first prompt to an LLM using an API key from environment variables. |
| [Day 2](./Day_02) | LangChain and Models | Connected a chat model with LangChain, set model name, temperature, max tokens and API key. Used `invoke()` and compared outputs at different temperatures. |
| [Day 3](./Day_03) | Prompts and Templates | Used system / human / AI messages, `ChatPromptTemplate` with variables, JSON output with fixed keys, Pydantic validation and output parsers. Handled invalid output. |
| [Day 4](./Day_04) | Chains and LCEL | Connected steps with the pipe operator (`prompt \| model \| parser`). Built summarization and translation chains, then a two-step workflow: summarize, then translate. |
| [Day 5](./Day_05) | Conversational Memory | Learned why LLMs are stateless. Built a chatbot with chat history, separate session IDs and `RunnableWithMessageHistory`. |
| [Day 6](./Day_06) | Combining Components | Built a small AI assistant using prompts, chains, JSON responses, chat history and error handling (empty input and failed API calls). |
| [Day 7](./TelegramBot) | Final Project: Telegram Food Ordering Bot | Built a Telegram bot that understands food orders in normal language. Gemini extracts the order as structured output, and Python handles the menu, cart and total. Each customer has their own cart and chat history. |

## Key Concepts

- **LLMs are stateless:** the model remembers nothing, so we send the chat history every time.
- **Prompt templates:** reusable prompts with variables like `{topic}`.
- **Structured output:** Pydantic classes give predictable data instead of free text.
- **LCEL:** `prompt | model | parser` builds a chain in one line.
- **Session IDs:** keep a separate history for each user (in the bot, the Telegram chat ID).
- **Error handling:** validate input, catch errors and give the user a clean message.
- **LLM understands, code decides:** the LLM reads the message, and Python controls the menu, cart and prices.

## Tech Stack

- Python 3.12
- LangChain
- Google Gemini (`langchain-google-genai`)
- Pydantic
- python-telegram-bot
- uv (package manager)

## How to Run

### 1. Install uv

If you don't have it yet, install uv from [docs.astral.sh/uv](https://docs.astral.sh/uv/).

### 2. Clone the repo

```bash
git clone https://github.com/azmaeenmahtab/Langchain.git
cd Langchain
```

### 3. Get a Gemini API key

Go to [Google AI Studio](https://aistudio.google.com) and create a free API key.

### 4. Open a day folder and install packages

```bash
cd Day_06
uv sync
```

### 5. Create a `.env` file inside that folder

```
GEMINI_API_KEY=your-gemini-key-here
```

### 6. Run the code

```bash
uv run practice.py
```

Replace `practice.py` with the file you want to run.

## Run the Telegram Food Bot (TelegramBot)

### 1. Create your bot

1. Open Telegram and search for **@BotFather**.
2. Send `/newbot`.
3. Choose a name and a username that ends with `bot`.
4. Copy the **token** BotFather gives you.

### 2. Install packages

```bash
cd Day_07
uv sync
```

### 3. Add your keys to `.env`

Create a `.env` file inside `Day_07`:

```
GEMINI_API_KEY=your-gemini-key-here
TELEGRAM_BOT_TOKEN=your-botfather-token-here
```

### 4. Start the bot

```bash
uv run bot.py
```

You should see `Bot is running.` Keep this terminal open.

### 5. Chat with your bot

Open your bot in Telegram and try:

```
/start
2 burgers and a coke
make the burgers 1
remove the coke
show my order
confirm
```

To stop the bot, press `Ctrl + C` in the terminal.

## Security

- Never push your `.env` file to GitHub. It has your API key and bot token.
- Make sure `.env` is listed in `.gitignore`.
- If a key or token leaks, create a new one. For a Telegram token, send `/revoke` to BotFather.

## Author

**Azmaeen Mahtab Ezaz**
[GitHub](https://github.com/azmaeenmahtab) · [LinkedIn](https://www.linkedin.com/in/azmaeen-mahtab-ezaz/)