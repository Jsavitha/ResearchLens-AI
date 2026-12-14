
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
# 8. LANDING PAGE
# ==========================================

def render_landing_page():

    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(ellipse at 88% 2%, rgba(199, 218, 255, 0.62), transparent 34%),
                radial-gradient(ellipse at 8% 52%, rgba(226, 216, 255, 0.32), transparent 36%),
                #f4f7ff;
            color: #17243b;
        }
        .block-container {
            max-width: 1120px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }
        [data-testid="stSidebar"], #MainMenu, footer {
            display: none;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        .rl-brand {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin: 0.4rem 0 2.2rem;
            color: #17243b;
            font-size: 1.1rem;
            font-weight: 750;
            letter-spacing: -0.02em;
        }
        .rl-brand-mark {
            display: grid;
            width: 2.35rem;
            height: 2.35rem;
            place-items: center;
            border-radius: 0.8rem;
            background: #e8efff;
            font-size: 1.25rem;
        }
        .rl-hero {
            display: grid;
            grid-template-columns: 1.15fr 0.85fr;
            gap: 3rem;
            align-items: center;
            padding: clamp(2rem, 6vw, 4.5rem);
            border: 1px solid #e4eaf3;
            border-radius: 1.8rem;
            background: linear-gradient(125deg, #ffffff 8%, #edf4ff 62%, #f3efff 100%);
            box-shadow: 0 24px 70px rgba(37, 61, 99, 0.11);
        }
        .rl-eyebrow {
            display: inline-block;
            margin-bottom: 1rem;
            color: #4169d8;
            font-size: 0.76rem;
            font-weight: 750;
            letter-spacing: 0.13em;
            text-transform: uppercase;
        }
        .rl-hero h1 {
            margin: 0 0 1.1rem;
            color: #111827;
            font-size: clamp(3rem, 5.4vw, 4.8rem);
            font-weight: 850;
            letter-spacing: -0.065em;
            line-height: 1.02;
        }
        .rl-hero h1 span {
            color: #4169d8;
        }
        .rl-description {
            max-width: 38rem;
            margin: 0;
            color: #5b687d;
            font-size: 1.16rem;
            line-height: 1.75;
        }
        .rl-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1.5rem;
        }
        .rl-tag {
            padding: 0.4rem 0.72rem;
            border: 1px solid #e3eaf5;
            border-radius: 999px;
            background: #ffffff;
            color: #59677d;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .rl-preview {
            padding: 1.4rem;
            border: 1px solid #e4eaf3;
            border-radius: 1.25rem;
            background: linear-gradient(145deg, #e8f1ff, #f1edff);
            box-shadow: 0 16px 40px rgba(55, 81, 145, 0.12);
        }
        .rl-preview-label {
            margin-bottom: 1rem;
            color: #758197;
            font-size: 0.7rem;
            font-weight: 750;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .rl-question {
            margin-bottom: 1rem;
            padding: 0.9rem 1rem;
            border-radius: 0.8rem;
            background: #ffffff;
            color: #263650;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .rl-answer {
            padding: 1rem;
            border: 1px solid #dfe8ff;
            border-radius: 0.8rem;
            background: linear-gradient(135deg, #ffffff, #edf4ff);
            color: #4a5870;
            font-size: 0.9rem;
            line-height: 1.65;
        }
        .rl-citation {
            display: block;
            margin-top: 0.8rem;
            color: #4169d8;
            font-size: 0.75rem;
            font-weight: 650;
        }
        .rl-section-title {
            margin: 2.8rem 0 1rem;
            color: #17243b;
            font-size: 1.7rem;
            font-weight: 780;
            letter-spacing: -0.03em;
        }
        .rl-section-copy {
            margin: 0 0 1.2rem;
            color: #68758a;
            font-size: 0.95rem;
        }
        .rl-feature {
            height: 100%;
            min-height: 11rem;
            padding: 1.4rem;
            border: 1px solid transparent;
            border-radius: 1.1rem;
            box-shadow: 0 12px 30px rgba(35, 54, 91, 0.07);
        }
        .rl-feature--blue {
            border-color: #c9dcff;
            background: linear-gradient(145deg, #e4efff, #f5f8ff);
        }
        .rl-feature--lavender {
            border-color: #d9cdfc;
            background: linear-gradient(145deg, #eee8ff, #f9f6ff);
        }
        .rl-feature--sky {
            border-color: #c5e5f7;
            background: linear-gradient(145deg, #e2f5ff, #f4fbff);
        }
        .rl-feature-icon {
            display: grid;
            width: 2.7rem;
            height: 2.7rem;
            place-items: center;
            margin-bottom: 0.75rem;
            border-radius: 0.85rem;
            background: rgba(255, 255, 255, 0.78);
            font-size: 1.45rem;
        }
        .rl-feature h3 {
            margin: 0 0 0.45rem;
            color: #173a78;
            font-size: 1.12rem;
            font-weight: 760;
        }
        .rl-feature--lavender h3 {
            color: #543c91;
        }
        .rl-feature--sky h3 {
            color: #155578;
        }
        .rl-feature p {
            margin: 0;
            color: #39465e;
            font-size: 0.96rem;
            line-height: 1.7;
        }
        .rl-footer {
            margin-top: 2.5rem;
            color: #8792a4;
            font-size: 0.78rem;
            text-align: center;
        }
        div.stButton > button {
            min-height: 3rem;
            border: 0;
            border-radius: 0.75rem;
            background: #4169d8;
            color: #ffffff;
            font-weight: 700;
            box-shadow: 0 8px 18px rgba(65, 105, 216, 0.2);
        }
        div.stButton > button:hover {
            border: 0;
            background: #3158c3;
            color: #ffffff;
        }
        @media (max-width: 760px) {
            .rl-hero {
                grid-template-columns: 1fr;
                gap: 2rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    brand_column, action_column = st.columns([4, 1.5])
    with brand_column:
        st.markdown(
            """
            <div class="rl-brand">
                <span class="rl-brand-mark">🔬</span>
                <span>ResearchLens AI</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    with action_column:
        if st.button(
            "Try it · Upload papers",
            type="primary",
            use_container_width=True,
            key="landing_top_try"
        ):
            st.session_state["show_research_app"] = True
            st.rerun()

    st.markdown(
        """
        <section class="rl-hero">
            <div>
                <span class="rl-eyebrow">A research assistant for students and researchers</span>
                <h1>Understand your<br><span>research papers.</span></h1>
                <p class="rl-description">
                    Upload PDF papers, ask questions in everyday language, and compare
                    studies. ResearchLens finds relevant passages and shows which paper
                    and page support the answer.
                </p>
                <div class="rl-tags">
                    <span class="rl-tag">Upload PDFs</span>
                    <span class="rl-tag">Ask and compare</span>
                    <span class="rl-tag">See source pages</span>
                </div>
            </div>
            <div class="rl-preview">
                <div class="rl-preview-label">How it helps</div>
                <div class="rl-question">
                    Your question: “How do these studies differ?”
                </div>
                <div class="rl-answer">
                    Search the papers you upload, then get a clear answer based on
                    relevant passages.
                    <span class="rl-citation">Source shown: paper name and page number</span>
                </div>
            </div>
        </section>
        <h2 class="rl-section-title">What can you do with it?</h2>
        <p class="rl-section-copy">
            Start with your own papers. No account is needed.
        </p>
        """,
        unsafe_allow_html=True
    )

    feature_columns = st.columns(3)
    features = [
        (
            "💬",
            "blue",
            "Ask your papers",
            "Ask questions naturally and get answers grounded in the research you upload."
        ),
        (
            "⚖️",
            "lavender",
            "Compare studies",
            "Explore differences in methods, datasets, findings, and limitations."
        ),
        (
            "📖",
            "sky",
            "Follow the evidence",
            "Review the relevant passages with paper names and page numbers."
        )
    ]

    for column, (icon, color, title, description) in zip(feature_columns, features):
        with column:
            st.markdown(
                f"""
                <div class="rl-feature rl-feature--{color}">
                    <div class="rl-feature-icon">{icon}</div>
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        """
        <div class="rl-footer">
            ResearchLens AI helps you explore papers you provide. Always check important findings against the original source.
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 9. RESEARCH WORKSPACE
# ==========================================

if not st.session_state.get("show_research_app", False):
    render_landing_page()
    st.stop()

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 92% 0%, rgba(204, 221, 255, 0.46), transparent 32%),
            radial-gradient(ellipse at 5% 42%, rgba(230, 222, 255, 0.3), transparent 34%),
            #f5f8ff;
        color: #111827;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #eaf2ff, #f3efff);
        border-right: 1px solid #dce5f5;
    }
    [data-testid="stSidebar"] * {
        color: #172033;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    h1, h2, h3 {
        color: #111827;
        letter-spacing: -0.025em;
    }
    h1 {
        font-size: 2.8rem;
        font-weight: 800;
    }
    h2 {
        font-size: 1.9rem;
        font-weight: 760;
    }
    p, label, [data-testid="stMarkdownContainer"] {
        color: #374151;
    }
    [data-testid="stFileUploader"] {
        padding: 1rem;
        border: 1px dashed #8ca9e8;
        border-radius: 1rem;
        background: linear-gradient(130deg, #e7f1ff, #f1edff);
    }
    [data-testid="stFileUploader"] section {
        background: rgba(255, 255, 255, 0.72);
        border-radius: 0.75rem;
    }
    [data-testid="stFileUploader"] button {
        border-color: #a9bee9;
        color: #214b9b;
        background: #ffffff;
    }
    .workspace-upload-banner {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin: 0.5rem 0 1rem;
        padding: 1rem 1.2rem;
        border: 1px solid #d2def7;
        border-radius: 1rem;
        background: linear-gradient(110deg, #e2eeff, #f0eaff 72%, #e4f6ff);
    }
    .workspace-upload-number {
        display: grid;
        flex: 0 0 2.8rem;
        width: 2.8rem;
        height: 2.8rem;
        place-items: center;
        border-radius: 0.85rem;
        background: #2458d3;
        color: #ffffff;
        font-size: 1.05rem;
        font-weight: 800;
    }
    .workspace-upload-banner strong {
        display: block;
        color: #173a78;
        font-size: 1.12rem;
    }
    .workspace-upload-banner span {
        color: #45536b;
        font-size: 0.92rem;
    }
    div.stButton > button {
        min-height: 2.8rem;
        border-radius: 0.7rem;
        border-color: #cbd5e1;
        color: #172033;
        font-weight: 650;
    }
    div.stButton > button[kind="primary"] {
        border-color: #2458d3;
        background: #2458d3;
        color: #ffffff;
    }
    div.stButton > button[kind="primary"]:hover {
        border-color: #1948b8;
        background: #1948b8;
        color: #ffffff;
    }
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.4rem;
        border-bottom: 1px solid #dbe3ef;
    }
    [data-testid="stTabs"] button[role="tab"] {
        color: #4b5563;
        font-weight: 650;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #2458d3;
    }
    [data-testid="stMetric"] {
        padding: 1rem;
        border: 1px solid #d6e2f8;
        border-radius: 0.9rem;
        background: linear-gradient(140deg, #ffffff, #edf4ff);
    }
    [data-testid="stExpander"] {
        border-color: #d5def0;
        border-radius: 0.75rem;
        background: linear-gradient(140deg, #ffffff, #f2f5ff);
    }
    [data-testid="stTextArea"] textarea {
        border-color: #b7c8e8;
        border-radius: 0.8rem;
        background: #ffffff;
    }
    [data-testid="stAlert"] {
        border-radius: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

home_column, title_column = st.columns([1, 5])
with home_column:
    if st.button("← Home"):
        st.session_state["show_research_app"] = False
        st.rerun()

with title_column:
    st.title("🔬 ResearchLens AI")

st.write(
    "Upload your research papers, ask questions in plain language, "
    "and explore answers with references to the original pages."
)

st.divider()

if not GEMINI_API_KEY:
    st.error(
        "Gemini API key not found. "
        "Please configure your .env file."
    )
    st.stop()


# ==========================================
# 10. UPLOAD RESEARCH PAPERS
# ==========================================

st.markdown(
    """
    <div class="workspace-upload-banner">
        <div class="workspace-upload-number">01</div>
        <div>
            <strong>Start with your research papers</strong>
            <span>Upload PDFs, then ask questions or compare what the studies say.</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

upload_column, process_column = st.columns([4, 1.35])
with upload_column:
    uploaded_files = st.file_uploader(
        "Choose PDF papers",
        type=["pdf"],
        accept_multiple_files=True,
        key="research_paper_upload"
    )

with process_column:
    process_clicked = st.button(
        "Process papers",
        type="primary",
        use_container_width=True
    )

if process_clicked:
    if not uploaded_files:
        st.warning("Please choose at least one PDF first.")
    else:
        try:
            with st.spinner("Reading papers and preparing them for search..."):
                total_chunks = process_papers(uploaded_files)

                st.session_state["indexed"] = True
                st.session_state["paper_names"] = [
                    file.name for file in uploaded_files
                ]

            st.success(
                f"Ready to explore! Processed {total_chunks} text sections "
                f"from {len(uploaded_files)} paper(s)."
            )
        except Exception as error:
            st.error(f"Paper processing failed: {error}")


# ==========================================
# 11. SIDEBAR - RESEARCH LIBRARY
# ==========================================

with st.sidebar:
    st.header("📚 Your Research Library")

    if st.session_state.get("indexed"):
        paper_names = st.session_state.get("paper_names", [])
        st.caption(f"{len(paper_names)} paper(s) processed")
        for paper in paper_names:
            st.write(f"📄 {paper}")
    else:
        st.info("Your library is empty. Upload papers above to get started.")


# ==========================================
# 12. MAIN APPLICATION TABS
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
