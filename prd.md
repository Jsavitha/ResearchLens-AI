# ResearchLens AI - Product Requirements Document

## 1. Project Overview

ResearchLens AI is a multi-document research assistant built with Python and Streamlit. It allows users to upload academic research papers in PDF format, process their content, ask research questions, compare multiple papers, and view supporting evidence from the uploaded documents.

The project uses Gemini for text embeddings and answer generation, ChromaDB for semantic search, and PyMuPDF for PDF text extraction.

## 2. Problem Statement

Researchers and students commonly spend considerable time:

- Reading long academic papers
- Searching manually for relevant information
- Comparing findings across multiple documents
- Identifying methodologies, datasets, limitations, and conclusions
- Keeping track of source paper names and page numbers

ResearchLens AI reduces this effort by providing a focused interface that answers questions using only the evidence from uploaded papers.

## 3. Product Goals

- Make uploaded research papers searchable.
- Provide clear answers with paper and page citations.
- Compare findings and methodologies across several papers.
- Reduce unsupported or unrelated AI responses.
- Display concise research-library statistics.
- Provide a simple interface suitable for non-technical users.

## 4. Target Users

- Students preparing literature reviews
- Researchers comparing academic papers
- Faculty members reviewing related work
- Project teams conducting research
- Anyone needing quick access to findings inside uploaded PDFs

## 5. Core Features

### 5.1 PDF Upload

Users can:

- Upload one or more PDF files.
- Upload papers from the top of the research workspace.
- Use the process button to start text extraction and indexing.
- Receive a warning if no PDF is selected.
- See processing and success/error messages.

### 5.2 PDF Text Processing

The application:

- Opens each PDF using PyMuPDF.
- Extracts readable text from every page.
- Skips pages that do not contain extractable text.
- Splits text into chunks of approximately 1200 characters.
- Uses a 200-character overlap to preserve context between chunks.
- Records the source filename and page number for every chunk.

### 5.3 Vector Embeddings

The text chunks are converted into numerical vector representations using the Gemini `gemini-embedding-001` model.

Embeddings help the system identify information by meaning rather than exact keyword matching. Text chunks are processed in batches of up to 20.

### 5.4 Semantic Storage

ChromaDB is used as a persistent vector database.

For every text chunk, the application stores:

- The original text
- Its embedding
- A unique identifier
- The source PDF name
- The source page number

Cosine similarity is used to find text chunks most relevant to a question.

### 5.5 Question Answering

The Ask ResearchLens tab allows a user to enter a natural-language research question.

The application:

1. Converts the question into an embedding.
2. Retrieves the six most relevant chunks.
3. Sends the retrieved chunks and question to Gemini.
4. Produces a structured answer.
5. Displays the supporting source excerpts.

The prompt directs Gemini to:

- Answer from uploaded evidence only.
- Avoid invented findings or statistics.
- Cite paper names and pages.
- Explain unavailable information.
- Compare papers when appropriate.

### 5.6 Paper Comparison

The Compare Papers tab provides a comparison workspace.

The default comparison request asks Gemini to compare:

- Methodologies
- Algorithms
- Datasets
- Limitations
- Research findings

Users can replace the default question with a custom comparison question.

### 5.7 Research Dashboard

The dashboard displays:

- Number of uploaded research papers
- Number of indexed text chunks
- Names of uploaded documents

### 5.8 Welcome Page

The public entry page introduces ResearchLens AI and explains its main capabilities:

- Ask questions about uploaded research papers.
- Compare methods, datasets, findings, and limitations.
- Review source passages with paper names and page numbers.

The `Try ResearchLens` button opens the existing research workspace. Visitors do not need an account; they upload their own PDFs after entering the workspace. A Home button returns to the welcome page.

## 6. System Architecture

The project follows a simple application and retrieval pipeline:

```text
PDF Upload
    |
    v
PyMuPDF Text Extraction
    |
    v
Chunking and Source Metadata
    |
    v
Gemini Embedding Model
    |
    v
ChromaDB Vector Storage
    |
    v
User Question
    |
    v
Gemini Question Embedding
    |
    v
Semantic Search in ChromaDB
    |
    v
Relevant Chunks and Citations
    |
    v
Gemini Answer Generation
    |
    v
Structured Answer in Streamlit
```

## 7. Retrieval-Augmented Generation

ResearchLens AI uses Retrieval-Augmented Generation, or RAG.

RAG combines document retrieval with an AI language model:

- ChromaDB retrieves relevant evidence from the uploaded documents.
- Gemini generates a response using that evidence.
- Source filenames and page numbers are preserved.
- Gemini is instructed not to rely on unsupported external research claims.

This is more suitable for research-focused applications than sending an uncited question directly to a general-purpose model.

## 8. Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| User interface | Streamlit | Creates the web application |
| PDF processing | PyMuPDF (`fitz`) | Extracts text from PDF documents |
| Vector database | ChromaDB | Stores embeddings and performs semantic search |
| Embeddings | Google Gemini | Converts text into numerical vectors |
| Answer generation | Google Gemini | Creates structured research answers |
| API key management | python-dotenv | Loads configuration securely from `.env` |
| Environment | Python virtual environment | Isolates project dependencies |
| Unique IDs | Python `uuid` | Creates identifiers for text chunks |

## 9. Project Files

### `app.py`

The main application file. It contains:

- Gemini and ChromaDB initialization
- PDF extraction logic
- Embedding generation
- Document indexing
- Semantic retrieval
- Prompt construction
- Answer generation
- Streamlit interface
- Main-page upload controls and research-library sidebar
- Question-answer tab
- Paper-comparison tab
- Research dashboard

### `requirements.txt`

Lists the required Python packages:

- `streamlit`
- `pymupdf`
- `chromadb`
- `google-genai`
- `python-dotenv`

### `.env`

Stores the environment variable `GEMINI_API_KEY`.

The key should be kept private and must not be committed to public repositories or included in documentation.

### `chroma_db/`

The persistent ChromaDB database directory. It stores the indexed documents and embeddings created from uploaded PDFs.

### `venv/`

The local Python virtual environment containing installed project dependencies.

## 10. User Flow

1. The visitor opens the Streamlit application and sees the welcome page.
2. The visitor selects `Try it · Upload papers` to enter the research workspace.
3. The application checks whether the Gemini API key is configured.
4. The user uploads one or more PDF papers.
5. The user selects `Process papers`.
6. The system extracts text and creates embeddings.
7. ChromaDB stores the processed document chunks.
8. The user asks a question or requests a comparison.
9. The system retrieves relevant chunks.
10. Gemini creates an evidence-based answer.
11. The user reviews the answer and source excerpts.

## 11. Current Implementation Status

Completed features:

- Professional welcome page with larger headings, blue-and-black typography, and pastel blue, lavender, and sky feature cards
- Matching colorful workspace styling, with a highlighted PDF drop area and upload controls at the top
- Home navigation from the research workspace
- Streamlit web interface
- Multi-PDF upload
- PDF text extraction
- Text chunking with overlap
- Gemini embedding generation
- Persistent ChromaDB storage
- Semantic search
- Evidence-based question answering
- Paper comparison interface
- Source and page display
- Research library dashboard
- Retry handling for Gemini API requests
- API key configuration check
- Processing and query error messages

## 12. User Requirements

- Python must be installed.
- Required packages must be installed.
- A valid Gemini API key must be provided.
- PDFs must contain extractable text.
- Internet access is required to call the Gemini API.

Scanned image-only PDFs may not work unless an OCR step is added.

## 13. Non-Functional Requirements

### Reliability

- API requests include retry handling for rate limits and server errors.
- Processing and answering operations display errors if they fail.

### Usability

- The interface includes clear labels and upload instructions.
- Tabs organize the major user workflows.
- Loading states indicate ongoing processing.

### Data Control

- Answers are based on uploaded document content.
- The system identifies unavailable information instead of inventing it.

### Performance

- Text is split into chunks for efficient processing.
- Embeddings are sent in batches of 20.
- Searches retrieve only the six most relevant chunks.

### Persistence

- ChromaDB persists processed document data in `chroma_db`.
- Processing a new set of PDFs replaces the previous collection.

## 14. Known Limitations

- Only PDFs with readable text are supported.
- Uploading new papers replaces the existing research collection.
- Retrieval is limited to six relevant chunks for each question.
- Gemini output depends on the quality and completeness of the retrieved content.
- No authentication or user accounts are currently implemented.
- Data is stored locally on the server or application environment.
- Answers are not independently verified for scientific accuracy.
- No citation database or DOI integration is included.
- The application does not currently support OCR for scanned PDFs.

## 15. Potential Future Enhancements

- Document chat with conversation history
- PDF or Word export for generated answers
- Citation formatting in APA, MLA, or IEEE formats
- Multiple research libraries instead of replacing the collection
- Metadata extraction for author, title, journal, and DOI
- Keyword search alongside semantic search
- Direct image and table extraction
- OCR support for scanned PDFs
- Source confidence scores
- Highlighted source passages in the PDF
- User authentication and private sessions
- Cloud database and cloud deployment
- Automated literature-review generation
- Fact-checking and contradiction detection
- Summary generation for each uploaded paper
- Downloadable methodology and limitation tables

## 16. Example Interview Explanation

"ResearchLens AI is a Python and Streamlit application that provides an evidence-based assistant for academic research papers. Users upload PDFs, and the application extracts text using PyMuPDF, splits it into overlapping chunks, and converts the chunks into Gemini embeddings.

The embeddings are stored in ChromaDB as a persistent vector database. When a user asks a question, the system converts the question into an embedding, finds the most relevant text chunks using cosine similarity, and sends them along with the question to Gemini.

The application implements Retrieval-Augmented Generation so that the generated answer is grounded in uploaded papers. It also preserves source filenames and page numbers and provides a comparison tab and a dashboard.

The project demonstrates PDF processing, vector embeddings, semantic search, database persistence, prompt engineering, API integration, and frontend development using Python."

## 17. Interview Questions and Short Answers

### Why did you use ChromaDB?

ChromaDB stores document embeddings and supports fast semantic similarity searches. It is lightweight and provides persistent local storage.

### What is an embedding?

An embedding is a numerical representation of text that captures semantic meaning. Similar concepts receive similar vector representations.

### What is cosine similarity?

Cosine similarity measures how similar two vectors are by comparing their direction. ChromaDB uses it to rank text chunks relevant to a question.

### Why split the text into chunks?

Large documents are difficult to process and retrieve efficiently. Chunking creates manageable sections for embeddings and semantic search.

### Why use overlapping chunks?

The overlap helps prevent information from being cut off at chunk boundaries and preserves context.

### What is RAG?

Retrieval-Augmented Generation retrieves relevant source documents before a language model generates an answer. This grounds the answer in specific evidence.

### How are source citations maintained?

The application stores the source filename and page number with every text chunk. The interface shows this metadata for retrieved results.

### Why does uploading new PDFs replace the existing collection?

The current implementation maintains one active collection named `researchlens`. Processing documents deletes that collection and creates a fresh collection so that old papers are not mixed with newly uploaded research.

### What happens if a PDF contains no readable text?

The system raises a `No readable text found in the uploaded PDFs` error. This occurs for image-only PDFs that require OCR.

### How does the Gemini API retry work?

The Gemini client is configured with up to five attempts and retry delays for common rate-limit and server-side HTTP errors.

## 18. Running the Project

Activate the virtual environment:

```powershell
venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Configure the Gemini API key in `.env`:

```text
GEMINI_API_KEY=your_api_key_here
```

Start the application:

```powershell
streamlit run app.py
```
