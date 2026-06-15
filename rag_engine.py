import os
import numpy as np
import PyPDF2
from docx import Document
from pptx import Presentation
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))


# -----------------------------
# Extract Text
# -----------------------------

def extract_pdf(filepath):
    text = ""

    with open(filepath, "rb") as file:
        reader = PyPDF2.PdfReader(file)

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    return text


def extract_docx(filepath):

    doc = Document(filepath)

    text = ""

    for para in doc.paragraphs:
        if para.text.strip():
            text += para.text + "\n"

    return text


def extract_ppt(filepath):

    prs = Presentation(filepath)

    text = ""

    for slide in prs.slides:

        for shape in slide.shapes:

            if hasattr(shape, "text"):

                if shape.text.strip():
                    text += shape.text + "\n"

    return text


def extract_text(filepath):

    extension = os.path.splitext(filepath)[1].lower()

    if extension == ".pdf":
        return extract_pdf(filepath)

    elif extension == ".docx":
        return extract_docx(filepath)

    elif extension in [".pptx", ".ppt"]:
        return extract_ppt(filepath)

    else:
        return ""


# -----------------------------
# Chunking
# -----------------------------

def chunk_text(text, chunk_size=400, overlap=80):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# -----------------------------
# Embeddings
# -----------------------------

def embed_chunks(chunks):

    embeddings = []

    for chunk in chunks:

        response = genai.embed_content(

            model="models/gemini-embedding-001",

            content=chunk,

            task_type="retrieval_document"

        )

        embeddings.append(response["embedding"])

    return np.array(embeddings)


def embed_query(query):

    response = genai.embed_content(

        model="models/gemini-embedding-001",

        content=query,

        task_type="retrieval_query"

    )

    return np.array(response["embedding"])


# -----------------------------
# Similarity
# -----------------------------

def cosine_similarity(query_vector, document_vectors):

    dot = document_vectors @ query_vector

    query_norm = np.linalg.norm(query_vector)

    document_norm = np.linalg.norm(document_vectors, axis=1)

    return dot / (query_norm * document_norm + 1e-10)


def retrieve_top_chunks(query, chunks, embeddings, top_k=5):

    query_embedding = embed_query(query)

    similarity = cosine_similarity(query_embedding, embeddings)

    indices = np.argsort(similarity)[::-1][:top_k]

    return [chunks[i] for i in indices]


# -----------------------------
# Prompt Builders
# -----------------------------

def build_summary_prompt(text):

    text = text[:6000]

    prompt = f"""
You are an AI Study Assistant.

Read the document and generate:

1. Short Summary
2. Important Points
3. Key Topics
4. Conclusion

Document:

{text}
"""

    return prompt


def build_qa_prompt(question, context_chunks):

    context = "\n\n".join(context_chunks)

    prompt = f"""
Answer ONLY using the document context.

If the answer is not available, reply:

"I could not find this information in the uploaded document."

Document Context:

{context}

Question:

{question}
"""

    return prompt