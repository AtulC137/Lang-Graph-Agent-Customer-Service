# functions.py (FULL UPDATED with Atlas RAG)
import os
import json
import logging
import time
from typing import Dict, Any, List

import requests
import pymongo
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

# Logger
logger = logging.getLogger("agent_funcs")

# MongoDB Atlas setup
MONGO_URI = os.getenv("MONGO_URI")
mongo_client = pymongo.MongoClient(MONGO_URI)
collection = mongo_client["support_agent"]["knowledge_base"]

# HuggingFace embedding model (384-dim)
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def llm_chat(model, messages, timeout=15):
    """Call OpenAI chat models (fallback-safe)."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        resp = client.chat.completions.create(model=model, messages=messages, timeout=timeout)
        return resp.choices[0].message.content
    except Exception:
        import openai
        openai.api_key = os.getenv("OPENAI_API_KEY")
        resp = openai.ChatCompletion.create(model=model, messages=messages, timeout=timeout)
        return resp.choices[0].message["content"]

def create_embedding(input_text: str) -> List[float]:
    """Return 384-dim embedding for a string."""
    return embedding_model.encode([input_text])[0].tolist()

# ------------------ Local ability implementations ------------------ #
def accept_payload(state: Dict[str, Any], params=None):
    logger.info("accept_payload: storing input payload")
    schema_keys = ["customer_name", "email", "query", "priority", "ticket_id"]
    for k in schema_keys:
        state.setdefault(k, None)
    state["_history"] = state.get("_history", [])
    state["_history"].append({"stage":"intake","ts":time.time()})
    return state

def parse_request_text(state: Dict[str, Any], params=None):
    text = state.get("query") or state.get("text") or ""
    if not text:
        state["parsed_request"] = {"issue_type":"unknown", "description":""}
        return state
    logger.info("parse_request_text: calling LLM to parse query")
    system = "You are a parser. Return strict JSON: {\"issue_type\":\"<short>\",\"description\":\"<cleaned text>\"}"
    messages = [{"role":"system","content":system},
                {"role":"user","content":text}]
    try:
        out = llm_chat(params.get("model","gpt-4o-mini"), messages)
        parsed = _safe_extract_json(out)
        if parsed:
            state["parsed_request"] = parsed
        else:
            state["parsed_request"] = {"issue_type":"unknown","description":out}
    except Exception as e:
        logger.error("LLM parse error: %s", e)
        state["parsed_request"] = {"issue_type":"unknown","description":text}
    state["_history"].append({"stage":"understand_parse","ts":time.time()})
    return state

def extract_entities(state: Dict[str, Any], params=None):
    text = state.get("parsed_request", {}).get("description") or state.get("query","")
    logger.info("extract_entities: extracting entities (simulated Atlas)")
    entities = {}
    if "order" in text.lower():
        entities["product"] = "order_service"
    if "account" in text.lower() or "id" in text.lower():
        entities["account_id"] = "unknown_account"
    state["entities"] = entities
    state["_history"].append({"stage":"understand_entities","ts":time.time()})
    return state

def normalize_fields(state: Dict[str, Any], params=None):
    logger.info("normalize_fields")
    if state.get("parsed_request"):
        desc = state["parsed_request"].get("description","").strip()
        state["parsed_request"]["description"] = " ".join(desc.split())
    if state.get("email"):
        state["email"] = state["email"].strip().lower()
    state["_history"].append({"stage":"prepare_normalize","ts":time.time()})
    return state

def enrich_records(state: Dict[str, Any], params=None):
    logger.info("enrich_records (simulated Atlas)")
    state["enrichment"] = {"sla": "SLA-24h", "past_tickets": 2}
    state["_history"].append({"stage":"prepare_enrich","ts":time.time()})
    return state

def add_flags_calculations(state: Dict[str, Any], params=None):
    logger.info("add_flags_calculations")
    priority = state.get("priority") or state.get("parsed_request",{}).get("priority") or "normal"
    state["flags"] = {"high_priority": priority.lower() in ["high","urgent"]}
    state["_history"].append({"stage":"prepare_flags","ts":time.time()})
    return state

def clarify_question(state: Dict[str, Any], params=None):
    logger.info("clarify_question")
    missing = []
    if not state.get("parsed_request", {}).get("description"):
        missing.append("description")
    if not state.get("entities", {}).get("account_id"):
        missing.append("account_id")
    state["clarify_question"] = f"Could you provide: {', '.join(missing)}?" if missing else None
    state["_history"].append({"stage":"ask_clarify","ts":time.time()})
    return state

def extract_answer(state: Dict[str, Any], params=None):
    logger.info("extract_answer")
    answer = state.get("external_answer")
    if answer:
        state["stored_answer"] = answer
    state["_history"].append({"stage":"wait_extract","ts":time.time()})
    return state

def store_answer(state: Dict[str, Any], params=None):
    logger.info("store_answer")
    if state.get("stored_answer"):
        state["parsed_request"]["description"] += " " + state["stored_answer"]
    state["_history"].append({"stage":"wait_store","ts":time.time()})
    return state

# ---------------- RAG / RETRIEVE ---------------- #
def knowledge_base_search(state: Dict[str, Any], params=None, top_k=3):
    logger.info("knowledge_base_search: querying Atlas KB")
    query = state.get("parsed_request", {}).get("description") or state.get("query","")
    if not query:
        state["kb_hits"] = []
        return state

    q_emb = create_embedding(query)
    try:
        results = collection.aggregate([
            {
                "$vectorSearch": {
                    "queryVector": q_emb,
                    "path": "embedding",
                    "numCandidates": 50,
                    "limit": top_k,
                    "index": "vector_index",
                    "similarity": "cosine"
                }
            },
            {"$project": {"_id": 0, "text": 1, "score": {"$meta": "vectorSearchScore"}}}
        ])
        hits = list(results)
        state["kb_hits"] = hits
        logger.info(f"KB hits found: {len(hits)}")
    except Exception as e:
        logger.error(f"Atlas KB search error: {e}")
        state["kb_hits"] = []

    state["_history"].append({"stage":"retrieve_kb","ts":time.time()})
    return state

def store_data(state: Dict[str, Any], params=None):
    logger.info("store_data")
    state["attached_data"] = state.get("kb_hits", [])
    state["_history"].append({"stage":"retrieve_store","ts":time.time()})
    return state

# ---------------- DECIDE ---------------- #
def solution_evaluation(state: Dict[str, Any], params=None):
    logger.info("solution_evaluation")
    kb = state.get("kb_hits", [])
    score = 95 if kb else 70
    state["solution_score"] = score
    state["_history"].append({"stage":"decide_eval","ts":time.time()})
    return state

def escalation_decision(state: Dict[str, Any], params=None):
    logger.info("escalation_decision")
    score = state.get("solution_score", 0)
    if score < 90:
        resp = {"escalated": True, "escalation_ticket": {"id": f"ESC-{int(time.time())}"}}
        state["escalation"] = resp
    else:
        state["escalation"] = {"escalated": False}
    state["_history"].append({"stage":"decide_escalation","ts":time.time()})
    return state

def update_payload(state: Dict[str, Any], params=None):
    logger.info("update_payload")
    state["decision"] = {"score": state.get("solution_score"), "escalation": state.get("escalation")}
    state["_history"].append({"stage":"decide_update","ts":time.time()})
    return state

# ---------------- UPDATE ---------------- #
def update_ticket(state: Dict[str, Any], params=None):
    logger.info("update_ticket")
    url = params.get("url") if params and params.get("url") else "https://jsonplaceholder.typicode.com/posts"
    try:
        resp = requests.post(url, json={"ticket": state})
        state["update_ticket_response"] = resp.json()
    except Exception as e:
        state["update_ticket_response"] = {"error": str(e)}
    state["_history"].append({"stage":"update_ticket","ts":time.time()})
    return state

def close_ticket(state: Dict[str, Any], params=None):
    logger.info("close_ticket")
    state["ticket_closed"] = True
    state["_history"].append({"stage":"update_close","ts":time.time()})
    return state

# ---------------- CREATE ---------------- #
def response_generation(state: Dict[str, Any], params=None):
    logger.info("response_generation")
    model = params.get("model","gpt-4o-mini") if params else "gpt-4o-mini"
    prompt = params.get("prompt") if params and params.get("prompt") else (
        "Draft a polite customer response using the decision and attached KB. Keep under 120 words."
    )
    messages = [{"role":"system","content":prompt},
                {"role":"user","content": json.dumps({"decision": state.get("decision"), "kb": state.get("attached_data")})}]
    try:
        out = llm_chat(model, messages)
    except Exception as e:
        logger.error("LLM response error: %s", e)
        out = "We are working on your issue and will update you shortly."
    state["generated_response"] = out
    state["_history"].append({"stage":"create_response","ts":time.time()})
    return state

# ---------------- DO ---------------- #
def execute_api_calls(state: Dict[str, Any], params=None):
    logger.info("execute_api_calls")
    url = params.get("url") if params else "https://jsonplaceholder.typicode.com/posts"
    try:
        resp = requests.post(url, json={"action":"execute","payload":state})
        state["execute_api_result"] = resp.json()
    except Exception as e:
        state["execute_api_result"] = {"error": str(e)}
    state["_history"].append({"stage":"do_execute","ts":time.time()})
    return state

def trigger_notifications(state: Dict[str, Any], params=None):
    logger.info("trigger_notifications")
    state["notifications"] = {"email_sent": True, "sms_sent": False}
    state["_history"].append({"stage":"do_notify","ts":time.time()})
    return state

# ---------------- COMPLETE ---------------- #
def output_payload(state: Dict[str, Any], params=None):
    logger.info("output_payload")
    # Deduplicate KB hits
    seen = set()
    clean_hits = []
    for hit in state.get("attached_data", []):
        txt = hit.get("text")
        if txt and txt not in seen:
            clean_hits.append(hit)
            seen.add(txt)

    final = {
        "customer_name": state.get("customer_name"),
        "email": state.get("email"),
        "ticket_id": state.get("ticket_id"),
        "issue_type": state.get("parsed_request",{}).get("issue_type"),
        "description": state.get("parsed_request",{}).get("description"),
        "decision": state.get("decision"),
        "response": state.get("generated_response"),
        "attached_data": clean_hits[:3],
        "notifications": state.get("notifications", {})
    }
    # IMPORTANT: keep full state; add final_payload key
    state["final_payload"] = final
    return state  # <-- DO NOT return 'final' (this keeps the whole state)

# ---------------- Utility ---------------- #
def _safe_extract_json(text: str):
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end>start:
            try:
                return json.loads(text[start:end+1])
            except Exception:
                return None
    return None
