import os
import json
import datetime
from flask import Flask, request, jsonify, session, render_template
from flask_cors import CORS
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import requests
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

app = Flask(__name__, static_folder="static")
app.secret_key = os.getenv("SECRET_KEY", "super-secret-key")  # Use environment variable for secret key
CORS(app, supports_credentials=True)

DATA_FILE = "data/delivery_data.json"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

# Load Hugging Face API token securely from environment variable
HF_API_TOKEN = os.getenv("HF_API_TOKEN")

HF_API_URL = "https://api-inference.huggingface.co/models/meta-llama/Llama-2-7b-chat-hf"

def load_data():
    try:
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {"deliveries": [], "availability": {}}

def save_data(data):
    # Ensure data folder exists before saving
    os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=4)

data = load_data()

raw_texts = []
for date, slots in data.get("availability", {}).items():
    raw_texts.append(f"Availability on {date}: {', '.join(slots)}")
for d in data.get("deliveries", []):
    raw_texts.append(f"Delivery for {d['customer']}: Product {d['product']} on {d['scheduled_date']} at {d['time_slot']}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
)
docs = [Document(page_content=t) for t in raw_texts]
chunks = splitter.split_documents(docs)
chunk_texts = [c.page_content for c in chunks]

retriever_model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = retriever_model.encode(chunk_texts, batch_size=32)
embeddings = np.array(embeddings).astype("float32")
faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

def hf_llm_rag_answer(query, top_k=3):
    q_emb = retriever_model.encode([query])
    q_emb = np.array(q_emb).astype("float32")
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, top_k)
    retrieved = [chunk_texts[i] for i in I[0]]
    context = "\n".join(retrieved)
    prompt = (
        "You are a helpful delivery assistant. Use the context below to answer the question.\n\n"
        f"Context:\n{context}\n"
        f"Question: {query}\nAnswer:"
    )
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    payload = {"inputs": prompt}
    try:
        response = requests.post(HF_API_URL, headers=headers, json=payload)
        result = response.json()
        if isinstance(result, dict) and "generated_text" in result:
            return result["generated_text"]
        elif isinstance(result, list) and "generated_text" in result[0]:
            return result[0]["generated_text"]
        else:
            return str(result)
    except Exception as e:
        return f"Sorry, an error occurred: {e}"

# --- Rest of your functions remain the same ---

def detect_intent(user_input):
    msg = user_input.lower().strip()
    if msg == "delivery" or any(kw in msg for kw in ["deliveries", "scheduled", "status"]):
        return "ask_delivery_id"
    if any(kw in msg for kw in ["reschedule", "change time", "delay", "change date"]):
        return "reschedule"
    if any(kw in msg for kw in ["cancel", "stop delivery", "remove delivery"]):
        return "cancel"
    if any(kw in msg for kw in ["product", "item", "order"]):
        return "product_info"
    if any(kw in msg for kw in ["complaint", "late", "damaged", "missing", "refund"]):
        return "complaint"
    if any(kw in msg for kw in ["help", "how", "options", "support"]):
        return "help"
    return "rag_fallback"

def get_delivery_by_id(delivery_id):
    for d in data.get('deliveries', []):
        if str(d.get('id', '')).strip() == delivery_id.strip():
            return d
    return None

def estimate_delivery_day(scheduled_date):
    today = datetime.date.today()
    try:
        sd = datetime.datetime.strptime(scheduled_date, "%Y-%m-%d").date()
        delta = (sd - today).days
        if delta <= 0:
            return "today"
        elif delta == 1:
            return "tomorrow"
        elif delta <= 7:
            return sd.strftime('%A')  # weekday
        else:
            return f"in {delta} days"
    except:
        return scheduled_date

def process_chatbot_input(user_input, state):
    intent = detect_intent(user_input)
    nearby_locations = [
        "Location A (5 km)",
        "Location B (8 km)",
        "Location C (12 km)"
    ]

    # (Rest of this function is unchanged, you can keep as is)

    # ... your existing code here ...

    # Fallback RAG answer
    rag_resp = hf_llm_rag_answer(user_input)
    return rag_resp, state

@app.route("/chat", methods=["POST"])
def chat():
    try:
        user_input = request.json.get("message", "").strip()
        state = session.get("chat_state", {})
        response, state = process_chatbot_input(user_input, state)
        session["chat_state"] = state
        return jsonify({"response": response})
    except Exception as e:
        print("Error:", e)
        return jsonify({"response": "Sorry, something went wrong. Please try again."})

@app.route("/")
def index():
    return render_template("index.html")

if __name__ == "__main__":
    print("Starting Delivery Chatbot with enhanced scheduling workflow...")
    app.run(host="0.0.0.0", port=5000, debug=True)
