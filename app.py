from flask import Flask, request, jsonify, render_template, session
from dotenv import load_dotenv
import os
import gc
import json
import time
import uuid
from collections import OrderedDict
from typing import Dict

from werkzeug.exceptions import HTTPException

load_dotenv()  # loads GEMINI_API_KEY from .env into os.environ, locally

import pdfplumber

from pipeline.extract_text import extract_text_from_pdf
from pipeline.chunker import chunk_text
from pipeline.embedder import embed_chunks, embed_query
from pipeline.vectordb import VectorDB
from pipeline.generator import generate_answer
from pipeline.question_classifier import is_broad_question
from pipeline.graph import build_rag_graph


ALLOWED_EXTENSION = ".pdf"
MAX_FILE_SIZE_BYTES = 3 * 1024 * 1024   # 3 MB because of Render free tier limit. 
MAX_PAGES = 30
MAX_SESSIONS = 3                         # each session holds a FAISS index + chunks
SESSION_TTL = 30 * 60                    # seconds of inactivity before a session is dropped
MAX_HISTORY_TURNS = 3                    # prior Q&A pairs sent as context

UPLOAD_FOLDER = "uploads"
FEEDBACK_LOG = "feedback_log.jsonl"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
# Reject oversized request bodies before Flask reads them into memory.
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES + 100 * 1024

session_store: "OrderedDict[str, Dict[str, object]]" = OrderedDict()


@app.errorhandler(HTTPException)
def handle_http_error(e):
    if e.code == 413:
        msg = f"File too large. Please upload a PDF under {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
    else:
        msg = e.description
    return jsonify({"error": msg}), e.code


@app.errorhandler(Exception)
def handle_any_error(e):
    app.logger.exception(e)
    return jsonify({"error": "Server error. Try a smaller PDF."}), 500


def get_session_id() -> str:
    """Returns this browser's session ID, creating one on first visit."""
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return session["session_id"]


def get_session_data() -> Dict[str, object]:
    """Returns (creating if needed) this session's isolated document + history."""
    now = time.time()

    # Drop expired sessions
    expired = [sid for sid, d in session_store.items() if now - d["last_used"] > SESSION_TTL]
    for sid in expired:
        del session_store[sid]

    session_id = get_session_id()
    if session_id not in session_store:
        # Evict oldest sessions to stay under the cap
        while len(session_store) >= MAX_SESSIONS:
            session_store.popitem(last=False)
        session_store[session_id] = {
            "vector_db": VectorDB(embedding_dim=384),
            "history": [],
            "last_used": now,
        }

    session_store[session_id]["last_used"] = now
    session_store.move_to_end(session_id)
    return session_store[session_id]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "pdf" not in request.files:
        return jsonify({"error": "No PDF file provided"}), 400

    pdf_file = request.files["pdf"]

    if pdf_file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not pdf_file.filename.lower().endswith(ALLOWED_EXTENSION):
        return jsonify({"error": "Only PDF files are supported"}), 400

    pdf_file.stream.seek(0, os.SEEK_END)
    file_size = pdf_file.stream.tell()
    pdf_file.stream.seek(0)  # rewind — .save() below needs to read from byte 0

    if file_size == 0:
        return jsonify({"error": "Uploaded file is empty"}), 400

    if file_size > MAX_FILE_SIZE_BYTES:
        return jsonify({"error": f"File exceeds {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB limit"}), 413

    # Never trust the user's filename (path tricks, collisions between users).
    save_path = os.path.join(UPLOAD_FOLDER, f"{uuid.uuid4().hex}.pdf")
    pdf_file.save(save_path)

    try:
        try:
            with pdfplumber.open(save_path) as pdf_check:
                page_count = len(pdf_check.pages)
        except Exception:
            return jsonify({"error": "File is corrupt or not a valid PDF"}), 400

        if page_count == 0:
            return jsonify({"error": "PDF has no pages"}), 400
        if page_count > MAX_PAGES:
            return jsonify({"error": f"PDF has {page_count} pages. Limit is {MAX_PAGES}."}), 413

        extracted_pages = extract_text_from_pdf(save_path)
        chunks = chunk_text(extracted_pages)
        embedded_chunks = embed_chunks(chunks)

        session_data = get_session_data()
        session_data["vector_db"] = VectorDB(embedding_dim=384)
        session_data["vector_db"].add_chunks(embedded_chunks)
        session_data["history"] = []

        return jsonify({"message": "PDF processed", "chunks_indexed": len(embedded_chunks)})

    except (FileNotFoundError, RuntimeError, MemoryError) as e:
        return jsonify({"error": str(e) or "Not enough memory for this PDF"}), 500
    finally:
        # Don't keep uploaded files (e.g. resumes) on disk after processing.
        if os.path.exists(save_path):
            os.remove(save_path)
        gc.collect()


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True)

    if not data or "question" not in data:
        return jsonify({"error": "No question provided"}), 400

    question = data["question"]
    session_data = get_session_data()
    vector_db = session_data["vector_db"]
    history = session_data["history"]

    if len(vector_db.get_all_chunks()) == 0:
        return jsonify({"error": "No document uploaded yet for this session"}), 400

    try:
        rag_graph = build_rag_graph(vector_db)
        result = rag_graph.invoke({
            "question": question,
            "current_query": question,
            "history": history,
            "is_broad": None,
            "context_chunks": None,
            "answer": None,
            "provider": None,
            "retrieval_attempts": 0,
        })

        answer = result["answer"]
        history.append((question, answer))
        session_data["history"] = history[-MAX_HISTORY_TURNS:]  # sliding window

    except Exception as e:
        # Covers Gemini/Groq being down, rate-limited, timing out, or any other API failure.
        app.logger.exception(e)
        return jsonify({"error": f"Failed to generate answer: {str(e)}"}), 503

    return jsonify({"answer": answer, "provider": result["provider"]})


@app.route("/feedback", methods=["POST"])
def feedback():
    data = request.get_json(silent=True)
    if not data or "question" not in data or "rating" not in data:
        return jsonify({"error": "Missing question or rating"}), 400

    question = data["question"]
    answer = data.get("answer", "")
    rating = data["rating"]          # "up" or "down"
    comment = data.get("comment", "")

    with open(FEEDBACK_LOG, "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps({
            "session_id": get_session_id(),
            "question": question,
            "answer": answer,
            "rating": rating,
            "comment": comment
        }) + "\n")

    if rating != "down":
        return jsonify({"logged": True})

    # Negative feedback — regenerate a fresh answer for the same question
    session_data = get_session_data()
    vector_db = session_data["vector_db"]
    history = session_data["history"]

    if len(vector_db.get_all_chunks()) == 0:
        return jsonify({"logged": True, "regenerated": False})

    try:
        if is_broad_question(question):
            context_chunks = vector_db.get_all_chunks()
        else:
            query_embedding = embed_query(question)
            context_chunks = vector_db.search(query_embedding, top_k=3)

        history_for_retry = history[:-1] if history and history[-1][0] == question else history
        new_answer = generate_answer(context_chunks, question, history_for_retry)

        if history and history[-1][0] == question:
            history[-1] = (question, new_answer)
            session_data["history"] = history

        return jsonify({"logged": True, "regenerated": True, "answer": new_answer})
    except Exception as e:
        app.logger.exception(e)
        return jsonify({"logged": True, "regenerated": False}), 503


if __name__ == "__main__":
    app.run(debug=False)