
import os
import uuid

import streamlit as st
import fitz
import chromadb

from google import genai
from google.genai import types
from dotenv import load_dotenv


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="ResearchLens AI",
    page_icon="🔬",
    layout="wide"
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

# ==========================================
# 2. INITIALIZE CLIENTS
# ==========================================

@st.cache_resource
def initialize_chroma():
    return chromadb.PersistentClient(path="chroma_db")



@st.cache_resource
def initialize_gemini(key):
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=5,
                initial_delay=2,
                max_delay=30,
                exp_base=2,
                jitter=1,
                http_status_codes=[429, 500, 502, 503, 504]
            )
        )
    )



chroma_client = initialize_chroma()

if GEMINI_API_KEY:
    gemini_client = initialize_gemini(GEMINI_API_KEY)
else:
    gemini_client = None


# ==========================================
# 3. PDF TEXT EXTRACTION
# ==========================================

def extract_pdf(uploaded_file):

    pdf = fitz.open(
        stream=uploaded_file.getvalue(),
        filetype="pdf"
    )

    chunks = []

    for page_number, page in enumerate(pdf):

        text = page.get_text("text").strip()

        if not text:
            continue

        chunk_size = 1200
        overlap = 200

        start = 0

        while start < len(text):

            chunk = text[start:start + chunk_size]

            if chunk.strip():

                chunks.append({
                    "text": chunk,
                    "source": uploaded_file.name,
                    "page": page_number + 1
                })

            start += chunk_size - overlap

    pdf.close()

    return chunks


# ==========================================
# 4. GEMINI EMBEDDINGS
# ==========================================

def generate_embeddings(texts):

    all_embeddings = []

    # Process in batches
    batch_size = 20

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        response = gemini_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch
        )

        for embedding in response.embeddings:

            all_embeddings.append(embedding.values)

    return all_embeddings


# ==========================================
# 5. STORE DOCUMENTS IN CHROMADB
# ==========================================

def process_papers(uploaded_files):

    all_chunks = []

    for uploaded_file in uploaded_files:

        chunks = extract_pdf(uploaded_file)

        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError(
            "No readable text found in the uploaded PDFs."
        )

    texts = [
        item["text"] for item in all_chunks
    ]

    embeddings = generate_embeddings(texts)

    # Remove previous collection before re-indexing
    try:
        chroma_client.delete_collection(
            name="researchlens"
        )
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name="researchlens",
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=[
            str(uuid.uuid4())
            for _ in all_chunks
        ],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "source": item["source"],
                "page": item["page"]
            }
            for item in all_chunks
        ]
    )

    return len(all_chunks)


# ==========================================
# 6. SEMANTIC SEARCH
# ==========================================

def retrieve_context(question):

    collection = chroma_client.get_collection(
        name="researchlens"
    )

    query_embedding = generate_embeddings(
        [question]
    )

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(6, collection.count())
    )

    retrieved = []

    for i, document in enumerate(
        results["documents"][0]
    ):

        metadata = results["metadatas"][0][i]

        retrieved.append({
            "text": document,
            "source": metadata["source"],
            "page": metadata["page"]
        })

    return retrieved


# ==========================================
# 7. GENERATE ANSWERS USING GEMINI
# ==========================================

def generate_answer(question, retrieved):

    context = ""

    for item in retrieved:

        context += f"""
Source: {item['source']}
Page: {item['page']}

Content:
{item['text']}

-------------------------
"""

    prompt = f"""
You are ResearchLens AI, an academic research assistant.

Answer the user's question using ONLY the
research evidence provided below.

Instructions:
1. Explain the answer clearly.
2. Compare different research papers when relevant.
3. Never invent research findings or statistics.
4. Mention paper names and page numbers.
5. If the information is unavailable, say so.
6. Identify similarities and differences where relevant.

RESEARCH EVIDENCE:

{context}

USER QUESTION:

{question}

Provide a structured academic answer with citations.
"""

    response = gemini_client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    return response.text or "No answer generated."


# ==========================================
# 8. STREAMLIT USER INTERFACE
# ==========================================

st.title("🔬 ResearchLens AI")

st.subheader(
    "Multi-Document Research Intelligence System"
)

st.write(
    "Upload research papers, explore their findings, "
    "compare methodologies and discover insights "
    "using Retrieval-Augmented Generation."
)

st.divider()

# Check API key

if not GEMINI_API_KEY:

    st.error(
        "Gemini API key not found. "
        "Please configure your .env file."
    )

    st.stop()


# ==========================================
# 9. SIDEBAR - PDF UPLOAD
# ==========================================

with st.sidebar:

    st.header("📚 Research Library")

    uploaded_files = st.file_uploader(
        "Upload Research Papers",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button(
        "Process Research Papers",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning(
                "Please upload at least one PDF."
            )

        else:

            try:

                with st.spinner(
                    "Reading PDFs and generating embeddings..."
                ):

                    total_chunks = process_papers(
                        uploaded_files
                    )

                    st.session_state["indexed"] = True

                    st.session_state["paper_names"] = [
                        file.name for file in uploaded_files
                    ]

                st.success(
                    f"Successfully processed {total_chunks} chunks!"
                )

            except Exception as error:

                st.error(
                    f"Processing failed: {error}"
                )


# ==========================================
# 10. MAIN APPLICATION TABS
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "💬 Ask ResearchLens",
    "⚖️ Compare Papers",
    "📊 Dashboard"
])


# ==========================================
# TAB 1 - QUESTION ANSWERING
# ==========================================

with tab1:

    st.header("Ask Questions About Your Research")

    question = st.text_area(
        "Enter your research question:",
        placeholder=(
            "What are the main methodologies "
            "used in these research papers?"
        )
    )

    if st.button("Generate Answer"):

        if not st.session_state.get("indexed"):

            st.warning(
                "Please upload and process research papers first."
            )

        elif not question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            try:

                with st.spinner(
                    "Searching papers and generating answer..."
                ):

                    retrieved = retrieve_context(question)

                    answer = generate_answer(
                        question,
                        retrieved
                    )

                st.subheader("🧠 AI Research Answer")

                st.markdown(answer)

                st.subheader("📖 Retrieved Sources")

                for item in retrieved:

                    with st.expander(
                        f"{item['source']} - Page {item['page']}"
                    ):

                        st.write(item["text"])

            except Exception as error:

                st.error(str(error))


# ==========================================
# TAB 2 - PAPER COMPARISON
# ==========================================

with tab2:

    st.header("Research Paper Comparison")

    compare_question = st.text_area(
        "What would you like to compare?",
        value=(
            "Compare the methodologies, algorithms, "
            "datasets and limitations of the research papers."
        )
    )

    if st.button("Compare Research Papers"):

        if not st.session_state.get("indexed"):

            st.warning(
                "Please process your research papers first."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing research papers..."
                ):

                    retrieved = retrieve_context(
                        compare_question
                    )

                    answer = generate_answer(
                        compare_question,
                        retrieved
                    )

                st.subheader("📊 Comparative Analysis")

                st.markdown(answer)

                st.subheader("Supporting Research Sources")

                for item in retrieved:

                    st.write(
                        f"📄 {item['source']} | Page {item['page']}"
                    )

            except Exception as error:

                st.error(str(error))


# ==========================================
# TAB 3 - RESEARCH DASHBOARD
# ==========================================

with tab3:

    st.header("Research Library Dashboard")

    if st.session_state.get("indexed"):

        collection = chroma_client.get_collection(
            name="researchlens"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Research Papers",
            len(st.session_state["paper_names"])
        )

        col2.metric(
            "Indexed Text Chunks",
            collection.count()
        )

        st.subheader("Uploaded Documents")

        for paper in st.session_state["paper_names"]:

            st.write(f"📄 {paper}")

    else:

        st.info(
            "Upload and process your PDFs to view the dashboard."
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ResearchLens AI | Built using Python, "
    "Streamlit, ChromaDB and Gemini API"
)
