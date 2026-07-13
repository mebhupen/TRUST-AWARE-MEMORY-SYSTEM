from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from typing import Optional, Any
import google.generativeai as genai
import streamlit as st
import json, os, re, uuid
from datetime import datetime

# --- NEW IMPORTS ---
from dotenv import load_dotenv
from streamlit_agraph import agraph, Node, Edge, Config

# ── Config ────────────────────────────────────────────────────────────────────
# Load variables from .env file
load_dotenv()

MEMORY_FILE = "memory.json"
API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    st.error("Google API Key not found. Please set the GOOGLE_API_KEY environment variable in your .env file.")
    st.stop()

genai.configure(api_key=API_KEY)
gemini = genai.GenerativeModel("gemini-2.5-flash")
llm    = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=API_KEY)

SOURCE_CRED = {
    "Official Record": 0.95,
    "SEC Filing":      0.95,
    "Bloomberg":       0.88,
    "News":            0.75,
    "Blog":            0.55,
    "Twitter / X":     0.45,
    "Anonymous":       0.30,
    "Adversarial":     0.10,
}

# ── Memory helpers ────────────────────────────────────────────────────────────

def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return []
    with open(MEMORY_FILE) as f:
        return json.load(f)

def save_memory(data):
    with open(MEMORY_FILE, "w") as f:
        json.dump(data, f, indent=2)

def find_fact(memory, entity, attribute):
    for item in memory:
        if item["entity"].lower() == entity.lower() and \
           item["attribute"].lower() == attribute.lower() and \
           item["status"] != "FORGOTTEN":
            return item
    return None

# ── LangGraph State ───────────────────────────────────────────────────────────

class State(TypedDict, total=False):
    raw_claim:        str
    source:           str
    entity:           str
    attribute:        str
    value:            str
    extraction_notes: str
    base_confidence:  float
    is_adversarial:   bool
    verification_notes: str
    conflict_found:   bool
    conflict_type:    str
    existing_item:    Optional[Any]
    contradiction_notes: str
    final_confidence: float
    decision:         str
    curator_reason:   str

# ── Agent 1: Claim Extraction ─────────────────────────────────────────────────

def _normalise_money(text):
    words = {"one":1,"two":2,"three":3,"four":4,"five":5,
             "six":6,"seven":7,"eight":8,"nine":9,"ten":10}
    for w,n in words.items():
        text = re.sub(rf'\b{w}\s+million\b', f'${n}M', text, flags=re.I)
    text = re.sub(r'\$?(\d+(?:\.\d+)?)\s*(?:million|M)\b',
                  lambda m: f'${int(float(m.group(1)))}M', text, flags=re.I)
    return text

def _rule_extract(raw):
    raw_n = _normalise_money(raw)
    low   = raw.lower()
    entity = attribute = value = None

    for pat in [r'startup [a-z]', r'company [a-z]', r'[A-Z][a-z]+ [A-Z][a-z]+', r'[A-Z][a-zA-Z]+ [A-Z][a-zA-Z]+']:
        m = re.search(pat, raw)
        if m:
            entity = m.group().strip()
            break
    if not entity:
        entity = raw.split()[0] if raw.split() else "Unknown"

    if any(w in low for w in ["raised","funding","million","round","invested"]):
        attribute = "funding"
        money = re.search(r'\$\d+(?:\.\d+)?M', raw_n)
        year  = re.search(r'\b(20\d{2})\b', raw)
        if "failed to raise" in low or "no funding" in low:
            value = "no funding raised"
        else:
            value = (money.group() if money else "undisclosed") + \
                    (f" in {year.group()}" if year else "")
    elif any(w in low for w in ["ceo","chief exec","president","founder"]):
        attribute = "CEO"
        m = re.search(r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b', raw)
        value = m.group() if m else raw
    elif "valuation" in low:
        attribute = "valuation"
        m = re.search(r'\$\d+(?:\.\d+)?[MB]?', raw_n)
        value = m.group() if m else raw_n
    elif "ipo" in low:
        attribute = "IPO"
        yr = re.search(r'\b(20\d{2})\b', raw)
        value = "planned" + (f" {yr.group()}" if yr else "")
    elif "employs" in low or "employee" in low:
        attribute = "employees"
        m = re.search(r'\d[\d,]+', raw)
        value = m.group().replace(",","") if m else raw
    else:
        attribute = "claim"
        value = raw_n.strip()

    return entity, attribute, value

def _llm_extract(raw, source):
    prompt = f"""Extract from this claim. Return ONLY JSON, no markdown.
{{"entity":"...", "attribute":"funding|CEO|valuation|IPO|claim", "value":"...", "notes":"..."}}
Source: {source}
Claim: {raw}"""
    try:
        r = gemini.generate_content(prompt)
        text = r.text.strip().strip("```json").strip("```").strip()
        d = json.loads(text)
        return d["entity"], d["attribute"], d["value"], d.get("notes","LLM extraction.")
    except:
        e, a, v = _rule_extract(raw)
        return e, a, v, "Rule-based fallback."

def extraction_agent(state: State) -> State:
    raw, source = state["raw_claim"], state.get("source","Unknown")
    use_llm = st.session_state.get("use_ai_extraction", False)
    if use_llm:
        entity, attribute, value, notes = _llm_extract(raw, source)
    else:
        entity, attribute, value = _rule_extract(raw)
        notes = "Rule-based extraction."
    return {**state, "entity": entity, "attribute": attribute,
            "value": value, "extraction_notes": notes}

# ── Agent 2: Verification ─────────────────────────────────────────────────────

_ADV_RE = re.compile(
    r'\bnever happened\b|\bentirely false\b|\bfailed to raise any\b|'
    r'\b(bankrupt|fraud|scam|shut down)\b', re.I)

def verification_agent(state: State) -> State:
    source = state.get("source","Unknown")
    raw    = state.get("raw_claim","")
    conf   = SOURCE_CRED.get(source, 0.55)
    adv    = source == "Adversarial" or (conf < 0.4 and bool(_ADV_RE.search(raw)))
    notes  = f"Source '{source}' → base credibility {conf:.0%}."
    if adv:
        notes += " ⚠ Adversarial signal — confidence hard-capped at 20%."

    use_llm = st.session_state.get("use_ai_verification", False)
    if use_llm:
        try:
            prompt = f"""You are a Trust Verification Agent.
Estimate confidence based on claim structure, clarity, source reliability, plausibility only.
Source reliability: Official Record/SEC=High, News=Medium, Blog=Low, Unknown=Very Low.
Return ONLY JSON: {{"trust_score":0-100,"risk":"LOW|MEDIUM|HIGH","reason":"..."}}
Claim: {raw}\nSource: {source}"""
            r = gemini.generate_content(prompt)
            text = r.text.strip().strip("```json").strip("```").strip()
            d = json.loads(text)
            ai_conf = d["trust_score"] / 100
            conf = round((conf + ai_conf) / 2, 3)
            notes += f" AI verification: trust={d['trust_score']}, risk={d['risk']}. {d['reason']}"
        except Exception as e:
            notes += f" (AI verification failed: {e})"

    return {**state, "base_confidence": conf, "is_adversarial": adv,
            "verification_notes": notes}

# ── Agent 3: Contradiction Detection ─────────────────────────────────────────

def _norm(v):
    return re.sub(r'\s+', ' ', v.lower().strip())

def contradiction_agent(state: State) -> State:
    memory    = load_memory()
    entity    = state.get("entity","")
    attribute = state.get("attribute","")
    new_val   = state.get("value","")
    new_conf  = state.get("base_confidence", 0.5)
    existing  = find_fact(memory, entity, attribute)

    if not existing:
        return {**state, "conflict_found": False, "conflict_type": "none",
                "existing_item": None,
                "contradiction_notes": "No existing memory for this entity·attribute."}

    if _norm(existing["fact"]) == _norm(new_val):
        boosted = min(1.0, new_conf + 0.08)
        return {**state, "base_confidence": boosted,
                "conflict_found": False, "conflict_type": "duplicate",
                "existing_item": existing,
                "contradiction_notes":
                    f"Duplicate of existing fact. Corroboration boost +8% → {boosted:.0%}."}

    delta = abs(new_conf - existing["confidence"])
    if delta < 0.10:
        ctype = "equal"
        notes = (f"⚡ Equal-confidence conflict (Δ={delta:.0%}). "
                 f"Existing: '{existing['fact']}' ({existing['confidence']:.0%}) "
                 f"vs new: '{new_val}' ({new_conf:.0%}). Both will be downgraded.")
    elif new_conf > existing["confidence"]:
        ctype = "newcomer_wins"
        notes = (f"⚡ Newcomer outranks existing "
                 f"({new_conf:.0%} > {existing['confidence']:.0%}). "
                 f"Existing '{existing['fact']}' will be revised.")
    else:
        ctype = "existing_wins"
        notes = (f"⚡ Existing ({existing['confidence']:.0%}) outranks newcomer "
                 f"({new_conf:.0%}). New claim stored as low-confidence alternative.")

    return {**state, "conflict_found": True, "conflict_type": ctype,
            "existing_item": existing, "contradiction_notes": notes}

# ── Agent 4: Memory Curator ────────────────────────────────────────────────────

def curator_agent(state: State) -> State:
    memory      = load_memory()
    entity      = state["entity"]
    attribute   = state["attribute"]
    value       = state["value"]
    source      = state.get("source","Unknown")
    raw         = state.get("raw_claim","")
    is_adv      = state.get("is_adversarial", False)
    ctype       = state.get("conflict_type","none")
    existing    = state.get("existing_item")
    conf        = state.get("base_confidence", 0.5)
    ts          = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    decision = "ACCEPTED"
    reason   = ""

    if is_adv:
        conf = min(conf, 0.20)
        if existing and existing["confidence"] >= 0.50:
            decision = "REJECTED"
            reason   = (f"Adversarial source attacking high-confidence fact "
                        f"({existing['confidence']:.0%}). Rejected to protect memory.")
        else:
            decision = "DOWNGRADED"
            reason   = f"Adversarial source. Hard-capped at {conf:.0%}. Needs corroboration."

    # FIXED INDENTATION HERE
    elif ctype == "duplicate":
        decision = "MERGED"
        reason = (
            f"Same fact confirmed by multiple sources. "
            f"Evidence merged from {source}. "
            f"Confidence increased to {conf:.0%}."
        )

    elif ctype == "newcomer_wins":
        decision = "REVISED"
        reason   = (f"Higher-credibility source ({source}, {conf:.0%}) supersedes "
                    f"'{existing['fact']}' from {existing['source']}. Memory revised.")

    elif ctype == "equal":
        conf     = max(0.1, conf - 0.10)
        decision = "DOWNGRADED"
        reason   = (f"Equal-confidence conflict. Both entries downgraded. "
                    f"New conf={conf:.0%}. Awaiting further corroboration.")

    elif ctype == "existing_wins":
        conf     = max(0.1, conf - 0.10)
        decision = "DOWNGRADED"
        reason   = (f"Lower credibility than existing. Stored as alternative at {conf:.0%}.")

    else:
        decision = "ACCEPTED"
        reason   = f"New fact accepted from {source} at {conf:.0%} confidence."

    conf = round(conf, 3)
    prov = {"timestamp": ts, "source": source, "raw_claim": raw,
            "value": value, "confidence": conf, "decision": decision, "reason": reason}

    if decision == "REJECTED":
        return {**state, "final_confidence": conf, "decision": decision, "curator_reason": reason}

    if existing and ctype in ("duplicate","newcomer_wins","equal","existing_wins","reinforced"):
        idx = next(i for i,x in enumerate(memory)
                   if x["entity"].lower()==entity.lower()
                   and x["attribute"].lower()==attribute.lower()
                   and x["status"] != "FORGOTTEN")
        old_fact = memory[idx]["fact"]
        if decision == "REVISED":
            memory[idx]["fact"]   = value
            memory[idx]["source"] = source
        if decision in ("REVISED","REINFORCED"):
            memory[idx]["confidence"] = conf
        elif decision == "DOWNGRADED":
            memory[idx]["confidence"] = max(0.1, memory[idx]["confidence"] - 0.10)
        memory[idx]["status"] = decision
        memory[idx]["history"].append(prov)
        if ctype == "equal":
            memory[idx]["confidence"] = max(0.1, round(memory[idx]["confidence"] - 0.10, 3))
            memory[idx]["history"].append({
                "timestamp": ts, "source": "system", "raw_claim": raw,
                "value": memory[idx]["fact"],
                "confidence": memory[idx]["confidence"],
                "decision": "DOWNGRADED",
                "reason": f"Equal-conflict penalty applied (incoming claim from {source})."
            })
    else:
        new_entry = {
            "id":        str(uuid.uuid4())[:8].upper(),
            "entity":    entity,
            "attribute": attribute,
            "fact":      value,
            "confidence": conf,
            "source":    source,
            "status":    decision,
            "timestamp": ts,
            "history":   [prov],
        }
        memory.append(new_entry)

    active = [x for x in memory if x["status"] not in ("FORGOTTEN","REJECTED")]
    if len(active) > 15:
        victim = min(active, key=lambda x: x["confidence"])
        for x in memory:
            if x.get("id") == victim.get("id"):
                x["status"] = "FORGOTTEN"
                x["history"].append({"timestamp": ts, "source": "system",
                    "decision": "FORGOTTEN", "reason": "Memory overflow — lowest confidence evicted.",
                    "confidence": x["confidence"], "value": x["fact"], "raw_claim": ""})
                break

    save_memory(memory)
    return {**state, "final_confidence": conf, "decision": decision, "curator_reason": reason}

# ── Build LangGraph ───────────────────────────────────────────────────────────

@st.cache_resource
def build_graph():
    g = StateGraph(State)
    g.add_node("extraction",    extraction_agent)
    g.add_node("verification",  verification_agent)
    g.add_node("contradiction", contradiction_agent)
    g.add_node("curator",       curator_agent)
    g.add_edge(START,           "extraction")
    g.add_edge("extraction",    "verification")
    g.add_edge("verification",  "contradiction")
    g.add_edge("contradiction", "curator")
    g.add_edge("curator",        END)
    return g.compile()

# ── UI helpers ────────────────────────────────────────────────────────────────

STATUS_COLOR = {
    "ACCEPTED":   "#1d9e75",
    "REVISED":    "#185fa5",
    "MERGED":     "#7c4dff",
    "REINFORCED": "#1d9e75",
    "DOWNGRADED": "#ba7517",
    "REJECTED":   "#a32d2d",
    "FORGOTTEN":  "#888",
    "ACTIVE":     "#1d9e75",
}

STATUS_ICON = {
    "ACCEPTED":   "✅",
    "REVISED":    "✏️",
    "MERGED":     "🔄",
    "REINFORCED": "🔒",
    "DOWNGRADED": "⬇️",
    "REJECTED":   "🚫",
    "FORGOTTEN":  "🗑️",
    "ACTIVE":     "✅",
}

def conf_bar_html(conf, width=180):
    pct   = int(conf * 100)
    color = "#1d9e75" if conf >= 0.7 else "#ba7517" if conf >= 0.4 else "#a32d2d"
    filled = int(conf * width)
    empty  = width - filled
    return (
        f'<div style="display:inline-flex;align-items:center;gap:8px">'
        f'<div style="width:{width}px;height:8px;background:#333;border-radius:4px;overflow:hidden">'
        f'<div style="width:{filled}px;height:100%;background:{color};border-radius:4px"></div>'
        f'</div>'
        f'<span style="font-size:13px;color:{color};font-weight:600">{pct}%</span>'
        f'</div>'
    )

def badge_html(status):
    color = STATUS_COLOR.get(status, "#888")
    icon  = STATUS_ICON.get(status, "•")
    return (f'<span style="background:{color}22;color:{color};border:1px solid {color}55;'
            f'padding:2px 10px;border-radius:9999px;font-size:12px;font-weight:600">'
            f'{icon} {status}</span>')

def agent_trace_html(states):
    rows = ""
    for name, icon, color, note in states:
        rows += (
            f'<div style="display:flex;gap:10px;align-items:flex-start;'
            f'padding:8px 0;border-bottom:1px solid #ffffff10">'
            f'<div style="width:28px;height:28px;border-radius:50%;background:{color}22;'
            f'display:flex;align-items:center;justify-content:center;font-size:14px;flex-shrink:0">{icon}</div>'
            f'<div><div style="font-size:12px;font-weight:600;color:{color}">{name}</div>'
            f'<div style="font-size:12px;color:#aaa;margin-top:2px">{note}</div></div></div>'
        )
    return (f'<div style="background:#111;border:1px solid #ffffff15;border-radius:10px;'
            f'padding:12px 16px;margin-top:12px">{rows}</div>')

# ── Page Setup & Sidebar ──────────────────────────────────────────────────────

st.set_page_config(page_title="Trust-Aware Memory System", page_icon="🧠", layout="wide")

# --- NEW: Developer Sidebar Tool ---
with st.sidebar:
    st.markdown("### 🛠️ Developer Tools")
    if st.button("🚨 Reset Memory Store", use_container_width=True):
        save_memory([])
        st.success("Memory cleared!")
        st.rerun()

st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #0d0d0d; }
  [data-testid="stSidebar"] { background: #111; }
  .stTextInput input, .stSelectbox select { background: #1a1a1a !important; color: #eee !important; }
  .stButton button { background: #1a1a1a; color: #eee; border: 1px solid #333; border-radius: 8px; }
  .stButton button:hover { background: #2a2a2a; border-color: #555; }
  .stExpander { background: #111 !important; border: 1px solid #222 !important; border-radius: 10px !important; }
  h1,h2,h3,p,label { color: #eee !important; }
  .stMetric { background: #111; border: 1px solid #222; border-radius: 10px; padding: 12px; }
  [data-testid="stMetricValue"] { color: #fff !important; font-size: 28px !important; font-weight: 700 !important; }
  [data-testid="stMetricLabel"] { color: #888 !important; font-size: 12px !important; }
  hr { border-color: #222 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 🧠 Trust-Aware Memory Intelligence System")
st.markdown('<p style="color:#888;margin-top:-8px">LangGraph 4-agent pipeline · Provenance tracking · Explainable confidence</p>', unsafe_allow_html=True)

memory = load_memory()
active = [x for x in memory if x["status"] not in ("FORGOTTEN","REJECTED")]
total_revisions = sum(len(x.get("history",[])) for x in memory)
conflicts = sum(1 for x in memory for h in x.get("history",[])
                if h.get("decision") in ("REVISED","DOWNGRADED"))

c1,c2,c3,c4 = st.columns(4)
c1.metric("Total Memories",   len(memory))
c2.metric("Active",           len(active))
c3.metric("Total Revisions",  total_revisions)
c4.metric("Conflicts Resolved", conflicts)

st.divider()

# ── Input form ────────────────────────────────────────────────────────────────

col_left, col_right = st.columns([3,2])

with col_left:
    st.markdown("### Ingest a Claim")
    claim  = st.text_input("Claim", placeholder="e.g. Startup A raised $8M in 2022")
    source = st.selectbox("Source", list(SOURCE_CRED.keys()))

    ck1, ck2 = st.columns(2)
    with ck1:
        use_ai_ver = st.checkbox("🤖 AI Verification (Gemini)", value=True, key="use_ai_verification")
    with ck2:
        use_ai_ext = st.checkbox("🔍 AI Extraction (Gemini)", value=False, key="use_ai_extraction")

    run = st.button("⚡ Process Claim", use_container_width=True)

with col_right:
    st.markdown("### Pipeline Architecture")
    st.markdown("""
<div style="background:#111;border:1px solid #222;border-radius:10px;padding:14px;font-size:13px;color:#aaa;line-height:2">
<span style="color:#56a3f5">📄 Claim Extraction</span> → normalise entity·value<br>
<span style="color:#4ec97e">🛡 Verification</span> → score source credibility<br>
<span style="color:#f5a623">⚡ Contradiction Detection</span> → find conflicts<br>
<span style="color:#e06c6c">🧠 Memory Curator</span> → accept / revise / reject
</div>
""", unsafe_allow_html=True)

# ── Pipeline execution ────────────────────────────────────────────────────────

if run:
    if not claim.strip():
        st.error("Please enter a claim.")
    else:
        pipeline = build_graph()
        with st.spinner("Running LangGraph pipeline…"):
            result = pipeline.invoke({
                "raw_claim": claim.strip(),
                "source":    source,
            })

        decision = result.get("decision","?")
        conf     = result.get("final_confidence", 0)
        dec_color = STATUS_COLOR.get(decision, "#888")

        st.markdown("---")
        st.markdown("### Pipeline Result")

        r1, r2 = st.columns([1, 2])
        with r1:
            st.markdown(
                f'<div style="background:#111;border:1px solid {dec_color}44;border-radius:12px;'
                f'padding:20px;text-align:center">'
                f'<div style="font-size:32px">{STATUS_ICON.get(decision,"•")}</div>'
                f'<div style="font-size:20px;font-weight:700;color:{dec_color};margin:6px 0">{decision}</div>'
                f'{conf_bar_html(conf, 160)}</div>',
                unsafe_allow_html=True
            )

        with r2:
            trace_data = [
                ("Claim Extraction",        "📄", "#56a3f5", result.get("extraction_notes","—")),
                ("Verification",            "🛡", "#4ec97e", result.get("verification_notes","—")),
                ("Contradiction Detection", "⚡", "#f5a623", result.get("contradiction_notes","—")),
                ("Memory Curator",          "🧠", "#e06c6c", result.get("curator_reason","—")),
            ]
            st.markdown(agent_trace_html(trace_data), unsafe_allow_html=True)

        if decision == "REJECTED":
            st.error(f"🚫 Claim rejected — {result.get('curator_reason','')}")
        elif decision in ("REVISED","REINFORCED"):
            st.success(f"✅ Memory updated — {result.get('curator_reason','')}")
        elif decision == "DOWNGRADED":
            st.warning(f"⬇️ Stored with reduced confidence — {result.get('curator_reason','')}")
        else:
            st.success(f"✅ {result.get('curator_reason','New memory stored.')}")

        memory = load_memory()

st.divider()

# ── Memory store ──────────────────────────────────────────────────────────────

st.markdown("### 🗄 Current Memory Store")

memory = load_memory()
visible = [x for x in memory if x["status"] not in ("FORGOTTEN","REJECTED")]

if not visible:
    st.info("No memories stored yet. Ingest some claims to get started.")

for idx, item in enumerate(visible):
    conf  = item.get("confidence", 0)
    color = STATUS_COLOR.get(item["status"], "#888")

    with st.expander(
        f"{STATUS_ICON.get(item['status'],'•')}  {item['entity']}  ·  {item['attribute']}   "
        f"[{round(conf*100)}% confidence]",
        expanded=False
    ):
        left, right = st.columns([3,2])

        with left:
            st.markdown(f"**Fact:** {item['fact']}")
            st.markdown(
                f"**Confidence:** {conf_bar_html(conf)}",
                unsafe_allow_html=True
            )
            st.markdown(
                f"**Status:** {badge_html(item['status'])}",
                unsafe_allow_html=True
            )
            st.markdown(f"**Source:** `{item['source']}`")
            st.markdown(f"**First seen:** {item['timestamp']}")
            st.markdown(f"**Revisions:** {len(item.get('history',[]))}")

        with right:
            b1, b2 = st.columns(2)
            with b1:
                if st.button("❓ Why believe?", key=f"why_{idx}"):
                    st.session_state[f"show_why_{idx}"] = True
            with b2:
                if st.button("🗑 Forget", key=f"forget_{idx}"):
                    for x in memory:
                        if x.get("entity") == item["entity"] and \
                           x.get("attribute") == item["attribute"] and \
                           x["status"] != "FORGOTTEN":
                            x["status"] = "FORGOTTEN"
                            x.setdefault("history",[]).append({
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "source": "user", "decision": "FORGOTTEN",
                                "reason": "Manually forgotten by user.",
                                "confidence": x["confidence"],
                                "value": x["fact"], "raw_claim": ""
                            })
                    save_memory(memory)
                    st.rerun()

        if st.session_state.get(f"show_why_{idx}"):
            st.markdown("---")
            st.markdown("#### 🔍 Why do I believe this?")

            st.markdown(
                f'<div style="background:#0a1a0a;border-left:3px solid #1d9e75;'
                f'padding:12px 16px;border-radius:0 8px 8px 0;font-size:13px;color:#aaa;margin-bottom:12px">'
                f'Currently believe <strong style="color:#eee">"{item["fact"]}"</strong> '
                f'about <strong style="color:#eee">{item["entity"]} · {item["attribute"]}</strong> '
                f'with <strong style="color:#1d9e75">{round(conf*100)}% confidence</strong>, '
                f'sourced from <strong style="color:#eee">{item["source"]}</strong>.'
                f'</div>',
                unsafe_allow_html=True
            )

            history = item.get("history", [])
            if not history:
                st.markdown("*No revision history — fact accepted on first ingestion.*")
            else:
                st.markdown("**Provenance chain:**")
                for i, h in enumerate(history):
                    dec    = h.get("decision","?")
                    hcolor = STATUS_COLOR.get(dec, "#888")
                    st.markdown(
                        f'<div style="display:flex;gap:12px;margin-bottom:8px">'
                        f'<div style="display:flex;flex-direction:column;align-items:center">'
                        f'<div style="width:10px;height:10px;border-radius:50%;background:{hcolor};margin-top:3px;flex-shrink:0"></div>'
                        f'{"<div style=\"width:1px;flex:1;background:#333;margin:3px 0 0 4.5px\"></div>" if i<len(history)-1 else ""}'
                        f'</div>'
                        f'<div style="background:#111;border:1px solid #222;border-radius:8px;'
                        f'padding:8px 12px;flex:1;font-size:12px">'
                        f'<div style="display:flex;gap:8px;align-items:center;margin-bottom:4px">'
                        f'<span style="color:{hcolor};font-weight:600">{STATUS_ICON.get(dec,"•")} {dec}</span>'
                        f'<span style="color:#555">·</span>'
                        f'<span style="color:#666">{h.get("timestamp","?")}</span>'
                        f'<span style="color:#555">·</span>'
                        f'<span style="color:#888">{h.get("source","?")}</span>'
                        f'<span style="color:#555">·</span>'
                        f'<span style="color:#56a3f5">{round(h.get("confidence",0)*100)}% conf</span>'
                        f'</div>'
                        f'<div style="color:#aaa">{h.get("reason","")}</div>'
                        f'{"<div style=\"color:#666;margin-top:3px\">Value: " + str(h.get("value","")) + "</div>" if h.get("value") else ""}'
                        f'</div></div>',
                        unsafe_allow_html=True
                    )

            if st.button("Close", key=f"close_why_{idx}"):
                st.session_state[f"show_why_{idx}"] = False
                st.rerun()

# ── NEW: Provenance Knowledge Graph ───────────────────────────────────────────

st.divider()
st.markdown("### 🕸️ Provenance Knowledge Graph")
st.markdown("Visualizing the connections between Entities, Attributes, and their Evolving Values.")

nodes = []
edges = []
node_ids = set()

for item in memory:
    if item["status"] in ("FORGOTTEN", "REJECTED"):
        continue
        
    entity_id = f"Entity_{item['entity']}"
    value_id = f"Value_{item['id']}"
    
    if entity_id not in node_ids:
        nodes.append(Node(id=entity_id, label=item['entity'], size=25, color="#56a3f5"))
        node_ids.add(entity_id)
        
    conf_color = "#1d9e75" if item['confidence'] >= 0.7 else "#ba7517" if item['confidence'] >= 0.4 else "#a32d2d"
    nodes.append(Node(id=value_id, label=item['fact'], size=15, color=conf_color))
    
    edges.append(Edge(source=entity_id, target=value_id, label=item['attribute']))

if nodes:
    config = Config(width="100%", height=400, directed=True, 
                    nodeHighlightBehavior=True, highlightColor="#F7A7A6",
                    collapsible=False, node={'labelProperty': 'label'},
                    link={'labelProperty': 'label', 'renderLabel': True})
    
    agraph(nodes=nodes, edges=edges, config=config)
else:
    st.info("Ingest some claims to visualize the memory graph.")

st.divider()

# ── Change log ────────────────────────────────────────────────────────────────

with st.expander("📋 Full Change Log"):
    all_events = []
    for item in memory:
        for h in item.get("history", []):
            all_events.append({
                "ts":        h.get("timestamp",""),
                "entity":    item["entity"],
                "attribute": item.get("attribute","claim"),
                "decision":  h.get("decision","?"),
                "confidence":h.get("confidence", 0),
                "source":    h.get("source","?"),
                "reason":    h.get("reason",""),
            })
    all_events.sort(key=lambda x: x["ts"], reverse=True)

    if not all_events:
        st.info("No events yet.")
    for ev in all_events[:25]:
        dec    = ev["decision"]
        color  = STATUS_COLOR.get(dec, "#888")
        icon   = STATUS_ICON.get(dec, "•")
        st.markdown(
            f'<div style="display:flex;gap:10px;align-items:flex-start;'
            f'padding:8px 0;border-bottom:1px solid #1a1a1a;font-size:12px">'
            f'<span style="color:{color};font-weight:600;min-width:90px">{icon} {dec}</span>'
            f'<span style="color:#666;min-width:140px">{ev["ts"]}</span>'
            f'<span style="color:#aaa;min-width:130px">{ev["entity"]} · {ev["attribute"]}</span>'
            f'<span style="color:#56a3f5;min-width:50px">{round(ev["confidence"]*100)}%</span>'
            f'<span style="color:#666">{ev["reason"][:80]}…</span>'
            f'</div>',
            unsafe_allow_html=True
        )