# GENERATIVE AI PRACTICE

A Python learning project for experimenting with LangChain and generative AI.
It includes a LangChain basics notebook, a Groq-powered Streamlit chatbot with
customer-data analysis, and a small installable Python package starter.

## What’s in the project

### LangChain basics notebook

[`LANGCHAIN_BASICS/langchain_basics.ipynb`](./LANGCHAIN_BASICS/langchain_basics.ipynb)
introduces LangChain model calls, Groq chat models, messages, invocation and
streaming, prompt templates, output parsers, and a simple story-generation
chain. Open it in VS Code with the Jupyter extension or in Jupyter using the
project’s Python environment.

### Groq chat and data-analysis app

[`LANGCHAIN_BASICS/qachatbot.py`](./LANGCHAIN_BASICS/qachatbot.py) is a
Streamlit chat app built with LangChain’s `ChatGroq` integration. It:

- Loads active text-generation models available to the configured Groq API key.
- Streams responses and keeps conversation history for the current session.
- Provides suggested prompts, a creativity control, and editable assistant
  instructions.
- Accepts uploads in the sidebar and lets you ask questions about their content.

Data processing and upload limits are implemented in
[`LANGCHAIN_BASICS/data_analysis.py`](./LANGCHAIN_BASICS/data_analysis.py):

- **CSV, Excel (`.xlsx`/`.xls`), and JSON:** processed locally. Groq receives
  column profiles and aggregate statistics, not raw table rows. Small
  categorical groups (fewer than five records) are suppressed.
- **PDF, Word (`.docx`), and UTF-8 text:** text is extracted locally and sent to
  Groq for content questions. Scanned PDFs without selectable text are not
  OCR-processed.
- **Images:** OCR runs locally. Only extracted text is sent to Groq; image
  bytes are not sent.
- Uploads are limited to 10 MB per file and 25 MB total. Extracted document
  text is capped at 12,000 characters per document and 16,000 characters for
  the combined model context.
- Uploaded files are processed in memory for the current Streamlit session;
  the app does not save them to disk.

The sidebar includes a masked **Customer-data API key** field, separate from
`GROQ_API_KEY`. It is kept in Streamlit session memory, is not saved to disk,
and is not sent to Groq. **Fetching data from a server is not implemented yet**;
it requires a server endpoint and authentication details.

### Python package starter

[`src/gen_ai_practice/__init__.py`](./src/gen_ai_practice/__init__.py) contains
the package’s starter `main()` function. The `gen-ai-practice` command currently
prints a hello message.

## Repository layout

```text
LANGCHAIN_BASICS/
  langchain_basics.ipynb   LangChain learning exercises
  qachatbot.py             Streamlit chat and upload UI
  data_analysis.py         Local file parsing and data summaries
src/
  gen_ai_practice/         Installable package starter
tests/
  test_data_analysis.py    Data parsing and privacy-focused tests
pyproject.toml             Project metadata and dependencies
requirement.txt            Pip-compatible dependency list
uv.lock                    Locked dependencies for uv
.python-version            Python version used by uv
```

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- A Groq API key for model listing and chat

## Setup and run

Install the project dependencies:

```powershell
uv sync
```

Set `GROQ_API_KEY` in the environment or in a `.env` file at the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Keep `.env` private; it is ignored by Git. Start the chatbot:

```powershell
uv run streamlit run LANGCHAIN_BASICS/qachatbot.py
```

Streamlit prints the local URL when the app starts.
The chatbot is available at:

- Local URL: [http://localhost:8501](http://localhost:8501)
- LAN URL: [http://192.168.0.100:8501](http://192.168.0.100:8501)

The LAN URL can be opened from another device connected to the same network.
The computer running the app must remain powered on and Streamlit must be
started with network access enabled:

```powershell
uv run streamlit run LANGCHAIN_BASICS/qachatbot.py --server.address=0.0.0.0 --server.port=8501
```

## Tests

Run the data-analysis tests with:

```powershell
uv run python -m unittest discover -s tests -v
```

## Main dependencies

- **LangChain:** chat models, messages, prompts, and output parsing.
- **langchain-groq / Groq:** Groq model discovery and chat completions.
- **Streamlit:** interactive chat and file-upload interface.
- **Pandas, openpyxl, xlrd:** tabular data and spreadsheet parsing.
- **pypdf, python-docx:** PDF and Word text extraction.
- **RapidOCR, Pillow, NumPy:** local OCR for images.
- **LangGraph and langchain-openai:** additional libraries available for
  practice and future examples.
