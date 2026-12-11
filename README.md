# LangChain Fundamentals: Weekly Practice

My 6-day hands-on training on building LLM apps with LangChain, Python and Google Gemini. Each folder has the code for one day.

## What I Learned

| Day | Topic | What I built / learned |
|---|---|---|
| [Day 1](./Day_01) | Generative AI and LLMs | What an LLM is, how next-token prediction works, models vs providers. Sent my first prompt to an LLM using an API key from environment variables. |
| [Day 2](./Day_02) | LangChain and Models | Connected a chat model with LangChain, set model name, temperature, max tokens and API key. Used `invoke()` and compared outputs at different temperatures. |
| [Day 3](./Day_03) | Prompt Engineering and Templates | Used system / human / AI messages, `ChatPromptTemplate` with dynamic variables, JSON output with fixed keys, Pydantic validation and output parsers. Handled invalid output. |
| [Day 4](./Day_04) | Chains and LCEL | Connected steps with the pipe operator (`prompt \| model \| parser`). Built summarization and translation chains, then a two-step workflow: summarize, then translate. |
| [Day 5](./Day_05) | Conversational Memory | Learned why LLMs are stateless. Built a chatbot with chat history, separate session IDs, and `RunnableWithMessageHistory`. |
| [Day 6](./Day_06) | Combining Components | Built a small AI assistant that combines prompts, chains, JSON responses, chat history and error handling (empty input and failed API calls). |

## Key Concepts

- **LLM stateless:** the model remembers nothing, so we send the history every time.
- **Prompt templates:** reusable prompts with variables like `{topic}`.
- **Structured output:** Pydantic classes and parsers give predictable JSON instead of free text.
- **LCEL:** `prompt | model | parser` builds a chain in one line.
- **Session IDs:** keep a separate conversation history for each user.
- **Error handling:** validate input, catch parser errors, retry temporary API failures.

## Tech Stack

- Python 3.12
- LangChain
- Google Gemini (`langchain-google-genai`)
- Pydantic
- uv (package manager)

## How to Run

1. Clone the repo
   ```bash
   git clone https://github.com/azmaeenmahtab/Langchain.git
   cd Langchain/Day_06
   ```

2. Install dependencies
   ```bash
   uv sync
   ```

3. Create a `.env` file in the day folder
   ```
   GEMINI_API_KEY=your-key-here
   ```
   Get a free key from [Google AI Studio](https://aistudio.google.com).

4. Run a script
   ```bash
   uv run practice.py
   ```

> Note: `.env` is in `.gitignore`, so my API key is never pushed.

## Author

**Azmaeen Mahtab Ezaz**
[GitHub](https://github.com/azmaeenmahtab) · [LinkedIn](https://www.linkedin.com/in/azmaeen-mahtab-ezaz/)