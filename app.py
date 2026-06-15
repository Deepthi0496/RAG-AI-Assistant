import os
from flask import Flask, render_template, request, redirect, session
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import google.generativeai as genai

from rag_engine import (
    extract_text,
    chunk_text,
    embed_chunks,
    retrieve_top_chunks,
    build_summary_prompt,
    build_qa_prompt,
)

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("gemini-2.5-flash")

app = Flask(__name__)
app.secret_key = "docmind123"

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"pdf", "docx", "pptx", "ppt"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

DOC_STORE = {}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def ask_gemini(prompt):

    response = model.generate_content(prompt)

    return response.text


@app.route("/")
def home():

    return render_template(
        "index.html",
        filename=session.get("filename"),
        summary=session.get("summary"),
        answer=session.get("answer"),
    )


@app.route("/upload", methods=["POST"])
def upload():

    file = request.files["file"]

    if file.filename == "":
        return redirect("/")

    if allowed_file(file.filename):

        filename = secure_filename(file.filename)

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        file.save(filepath)

        text = extract_text(filepath)

        chunks = chunk_text(text)

        embeddings = embed_chunks(chunks)

        DOC_STORE["chunks"] = chunks
        DOC_STORE["embeddings"] = embeddings

        summary_prompt = build_summary_prompt(text)

        summary = ask_gemini(summary_prompt)

        session["filename"] = filename
        session["summary"] = summary
        session["answer"] = ""

        os.remove(filepath)

    return redirect("/")


@app.route("/ask", methods=["POST"])
def ask():

    question = request.form["question"]

    if "chunks" not in DOC_STORE:

        session["answer"] = "Please upload a document first."

        return redirect("/")

    top_chunks = retrieve_top_chunks(

        question,

        DOC_STORE["chunks"],

        DOC_STORE["embeddings"],

        top_k=5,

    )

    prompt = build_qa_prompt(question, top_chunks)

    answer = ask_gemini(prompt)

    session["answer"] = answer

    return redirect("/")


@app.route("/clear")
def clear():

    DOC_STORE.clear()

    session.clear()

    return redirect("/")


if __name__ == "__main__":

    app.run(debug=True)