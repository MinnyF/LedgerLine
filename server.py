"""Ledgerline backend.
Run:  pip install -r requirements.txt && uvicorn server:app --port 8000
Put the web app at static/index.html. Open http://localhost:8000
The page detects /api/v1/health and switches from mock to rest mode by itself.

Config: put your key in .env. Both models run through the Groq SDK with one GROQ_API_KEY:
  LLM  LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_REASONING_EFFORT   extraction, coding, drafts, assistant
  OCR  OCR_MODEL, OCR_TEMPERATURE, OCR_MAX_TOKENS, OCR_TOP_P, OCR_REASONING_EFFORT   reads receipt images
"""
import json, os, re
from datetime import date
from pathlib import Path
from groq import AsyncGroq
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

load_dotenv(Path(__file__).parent / ".env")  # always reads the .env next to server.py
print(".env found:", (Path(__file__).parent / ".env").exists(), "| GROQ_API_KEY loaded:", bool(os.getenv("GROQ_API_KEY")))


print("GROQ-like env names:", [k for k in os.environ if "GRO" in k.upper()], "| service:", os.getenv("RAILWAY_SERVICE_NAME"))
print("SERVICE:", os.getenv("RAILWAY_SERVICE_NAME"), "| ENV:", os.getenv("RAILWAY_ENVIRONMENT_NAME"))
print("VARS:", sorted(k for k in os.environ if k in ("STORE","PORT","LLM_MODEL","OCR_MODEL","GROQ_API_KEY") or k.startswith("RAILWAY_")))



LLM_P = dict(model=os.getenv("LLM_MODEL", "openai/gpt-oss-120b"), temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
           max_completion_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")), top_p=1, reasoning_effort=os.getenv("LLM_REASONING_EFFORT", "medium"))
OCR_P = dict(model=os.getenv("OCR_MODEL", "qwen/qwen3.8-27b"), temperature=float(os.getenv("OCR_TEMPERATURE", "0.6")),
           max_completion_tokens=int(os.getenv("OCR_MAX_TOKENS", "2048")), top_p=float(os.getenv("OCR_TOP_P", "0.95")),
           reasoning_effort=os.getenv("OCR_REASONING_EFFORT", "default"))
STORE = Path(os.getenv("STORE", "store.json"))
ACCOUNTS = ["6000 Cost of goods", "6100 Travel", "6200 Meals", "6300 Freight", "6400 Marketing"]
STAGES = ["Captured", "To review", "Approved", "Posted", "Paid"]
db = json.loads(STORE.read_text()) if STORE.exists() else {"bills": [], "cfg": {
    "approvalLimit": 10000, "lodgingCap": 1000, "mealCap": 25, "autoConf": 95,
    "rules": [["Amount above approval limit", "Finance manager"], ["Bank details changed", "Fraud review"],
              ["Duplicate bill detected", "Fraud review"], ["Expense above policy cap", "Line manager"]]}}
db.setdefault("vendors", [])
db.setdefault("journal", [])
db.setdefault("accounts", [{"code": c, "name": n, "type": t} for c, n, t in [("1000", "Bank", "Asset"), ("2000", "Accounts payable", "Liability"),
    ("6000", "Cost of goods", "Expense"), ("6100", "Travel", "Expense"), ("6200", "Meals", "Expense"), ("6300", "Freight", "Expense"), ("6400", "Marketing", "Expense")]])
app = FastAPI()

@app.exception_handler(Exception)          # show the real error in the page instead of a bare 500
async def boom(_, e): return JSONResponse({"detail": f"{type(e).__name__}: {e}"}, 500)

def save(): STORE.write_text(json.dumps(db, indent=1))
def num(v):
    try: return float(str(v).replace(",", "").replace("$", ""))
    except Exception: return 0.0
def tot(b): return sum(l[1] * l[2] for l in b["lines"])
def m(n): return f"${n:,.2f}"
def expense_names(): return [f'{a["code"]} {a["name"]}' for a in db["accounts"] if a["type"] == "Expense"]
def lines_from(x, cols):   # dynamic columns: [description, qty, price, *extra values in column order]
    return [[l.get("description") or "Item", num(l.get("qty")) or 1, num(l.get("unitPrice"))] + [(l.get("columns") or {}).get(c, "") for c in cols] for l in x.get("lines") or []]
def post_journal(when, ref, memo, lines):   # a journal entry must balance and use real accounts
    names = {f'{a["code"]} {a["name"]}' for a in db["accounts"]}
    dr, cr = sum(num(l["debit"]) for l in lines), sum(num(l["credit"]) for l in lines)
    if any(l["account"] not in names for l in lines): raise HTTPException(422, "Unknown account in journal entry")
    if dr == 0 or abs(dr - cr) > .005: raise HTTPException(422, f"Entry is not balanced: debits {m(dr)}, credits {m(cr)}")
    n = len(db["journal"]) + 1
    j = {"id": n, "no": f"JE/{n:04d}", "date": when or date.today().isoformat(), "ref": ref, "memo": memo,
         "lines": [{"account": l["account"], "debit": num(l["debit"]), "credit": num(l["credit"])} for l in lines]}
    db["journal"].append(j); return j
def get(i):
    if not 0 <= i < len(db["bills"]): raise HTTPException(404, "Bill not found")
    return db["bills"][i]


# ---------- model calls: any OpenAI-compatible cloud API (same shape as client.chat.completions.create) ----------
OCR_PROMPT = """Extract ALL readable text from this image.
Instructions:
1. Preserve the original wording.
2. Maintain headings and paragraphs.
3. Preserve numbers and dates.
4. Keep table rows and columns organized.
5. Do not invent missing information.
6. Mark unclear text as [Unclear].
Return only the extracted text."""

def parse_json(s):
    try: return json.loads(s)
    except ValueError:
        k = re.search(r"\{.*\}", s, re.S)
        try: return json.loads(k.group(0))
        except Exception: raise HTTPException(502, "Model did not return valid JSON")

_groq = None
async def groq_chat(messages, p):
    global _groq
    if not os.getenv("GROQ_API_KEY"): raise HTTPException(500, "GROQ_API_KEY is not set in .env")
    _groq = _groq or AsyncGroq()          # reads GROQ_API_KEY from the environment
    try:
        stream = await _groq.chat.completions.create(messages=messages, stream=True, stop=None, **p)
        out = ""
        async for chunk in stream:
            if chunk.choices: out += chunk.choices[0].delta.content or ""
    except Exception as e: raise HTTPException(502, f"Groq error: {e}")
    return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()

async def chat(messages, as_json=False):
    out = await groq_chat(messages, LLM_P)
    return parse_json(out) if as_json else out

async def ocr(image_b64, mime):
    return await groq_chat([{"role": "user", "content": [{"type": "text", "text": OCR_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}}]}], OCR_P)

EXTRACT = ('You are an invoice and receipt extraction engine. Return ONLY JSON: {"docType":"invoice"|"receipt",'
 '"vendor","reference","date","due","po","currency","lines":[{"description","qty","unitPrice","columns":{}}],"noQty","tax","total",'
 '"confidence","lowConfidenceFields":[]}. Dates are YYYY-MM-DD. Use only what the document shows. '
 'Use null for anything unreadable. Never guess values. confidence is 0 to 1. '
 'columns holds any other table columns on the document as {label: value} (for example HSN, Unit, Discount, Tax %). '
 'Keep labels as printed. If there is no quantity column set noQty to true and put each line amount in unitPrice.')

# ---------- deterministic controls (the LLM never overrides these) ----------
def norm(s): return re.sub(r"[^a-z0-9]", "", (s or "").lower())
def validate(b):
    cfg, C = db["cfg"], []
    add = lambda s, t, x: C.append([s, t, x])
    tl, me = tot(b), norm(b["vendor"])
    same = [o for o in db["bills"] if o["id"] != b["id"] and norm(o["vendor"]) and (norm(o["vendor"]) in me or me in norm(o["vendor"]))]
    if not b["total"]: add("w", "Total", "No total was read from the document.")
    elif abs(tl - b["total"]) < .01: add("ok", "Totals", f"Lines and tax add up to {m(b['total'])}.")
    else: add("x", "Totals", f"Lines and tax add up to {m(tl)}, but the document says {m(b['total'])}.")
    if b["srcText"] and b["total"] and f"{b['total']:.2f}" not in b["srcText"].replace(",", ""):
        add("w", "Source check", "The extracted total does not appear in the source text. Verify it.")
    dup = next((o for o in same if (b["docRef"] and o.get("docRef") == b["docRef"]) or abs(tot(o) - tl) < .01), None)
    add("x", "Duplicate", f"Same vendor and amount as {dup['ref']}.") if dup else add("ok", "Duplicate", "No similar bill found.")
    try:
        if not dup and any(abs((date.fromisoformat(o["date"]) - date.fromisoformat(b["date"])).days) <= 7 for o in same):
            add("w", "Split purchase", "Another bill from this vendor within 7 days.")
    except ValueError: pass
    if not same and not any(norm(v["name"]) == me for v in db["vendors"]): add("w", "New vendor", "No history for this vendor. Verify bank details.")
    L = cfg["approvalLimit"]
    if b["total"] > L: add("w", "Approval limit", f"Above the {m(L)} limit. Needs the finance manager.")
    elif b["total"] >= L * .95: add("x", "Approval limit", f"{m(L - b['total'])} below the {m(L)} limit.")
    text = b["vendor"] + " " + " ".join(l[0] for l in b["lines"])
    if re.search(r"hotel|inn|lodg|accommodation|room", text, re.I) and b["total"] > cfg["lodgingCap"]:
        add("w", "Lodging cap", f"{round((b['total'] / cfg['lodgingCap'] - 1) * 100)}% over the {m(cfg['lodgingCap'])} lodging cap.")
    if b["total"] >= 1000 and b["total"] % 1000 == 0: add("w", "Round amount", "Round-number totals are a fraud signal.")
    if b["conf"] * 100 < cfg["autoConf"]: add("w", "Confidence", f"Extraction confidence is below the {cfg['autoConf']}% auto-approve level.")
    X, W = [c for c in C if c[0] == "x"], [c for c in C if c[0] == "w"]
    f = (X or W or [None])[0]
    b.update(checks=C, sev="x" if X else "w" if W else "ok", risk=min(100, len(X) * 40 + len(W) * 15),
             rec=("Block payment and review: " if X else "Review before approving: ") + f[2] if f else "Low risk, high confidence. Approved automatically.")
    b["stage"] = 2 if b["sev"] == "ok" else 1

# ---------- API ----------
@app.get("/api/v1/health")
def health(): return {"ok": True, "llm": LLM_P["model"], "ocr": OCR_P["model"], "configured": bool(os.getenv("GROQ_API_KEY"))}

@app.get("/api/v1/bills")
def bills(): return db["bills"]

@app.get("/api/v1/bills/{i}")
def bill(i: int): return get(i)

@app.post("/api/v1/bills")
def create(x: dict):
    i, today = len(db["bills"]), date.today().isoformat()
    cols = x.get("columnOrder") or list(dict.fromkeys(k for l in x.get("lines") or [] for k in (l.get("columns") or {})))
    L = lines_from(x, cols)
    tax = num(x.get("tax"))
    if tax > 0: L.append(["Tax", 1, tax])
    low = (x.get("lowConfidenceFields") or [None])[0]
    b = {"id": i, "ref": ("EXP/2026/" if x.get("docType") == "receipt" else "BILL/2026/") + str(i + 1).zfill(4),
         "vendor": x.get("vendor") or "Unknown vendor", "date": x.get("date") or today, "due": x.get("due") or x.get("date") or today,
         "po": x.get("po") or "", "source": x.get("source") or "AI Capture", "cols": cols, "noQty": bool(x.get("noQty")), "conf": num(x.get("confidence")) or .8,
         "lines": L or [["Total (no lines read)", 1, num(x.get("total"))]], "docRef": x.get("reference") or "",
         "tax": tax, "total": num(x.get("total")), "srcText": x.get("srcText") or "", "low": [low, "Unclear", .4] if low else None, "match": None}
    validate(b)
    b["chat"] = [{"who": "AI Capture", "text": f"Read {len(L)} line(s). Confidence {round(b['conf'] * 100)}%. Risk {b['risk']}/100.", "t": "Today"}]
    if b["source"] == "Manual":   # manual entries never skip review
        b["stage"] = 1; b["chat"] = [{"who": "You", "text": f"Entered manually. Risk {b['risk']}/100.", "t": "Just now"}]
    db["bills"].append(b); save(); return b

NEEDS = {"approve": 1, "post": 2, "pay": 3}   # server-side controls: steps cannot be skipped
@app.post("/api/v1/bills/{i}/actions/{a}")
def act(i: int, a: str, d: dict):
    b = get(i)
    if a in NEEDS and b["stage"] != NEEDS[a]: raise HTTPException(409, f"Cannot {a} a bill that is {STAGES[b['stage']]}")
    say = lambda t: b["chat"].append({"who": "You", "text": t, "t": "Just now"})
    if a == "approve": b["stage"], b["sev"] = 2, "ok"; say("Approved. " + (d.get("note") or ""))
    elif a == "post":
        post_journal(d.get("date"), b["ref"], f"Bill {b['ref']} {b['vendor']}", [{"account": d.get("account"), "debit": tot(b), "credit": 0}, {"account": "2000 Accounts payable", "debit": 0, "credit": tot(b)}])
        b["stage"] = 3; say(f"Posted to {d.get('account')} on {d.get('date')}.")
    elif a == "pay":
        amt = num(d.get("amount")) or tot(b)
        post_journal(d.get("date"), b["ref"], f"Payment {b['ref']}", [{"account": "2000 Accounts payable", "debit": amt, "credit": 0}, {"account": "1000 Bank", "debit": 0, "credit": amt}])
        b["stage"] = 4; say(f"Paid {m(num(d.get('amount')))} by {d.get('method')} on {d.get('date')}.")
    elif a == "info": say(f"Asked {d.get('to')}: {d.get('message')}")
    elif a == "esc": say(f"Escalated to {d.get('to')}: {d.get('reason')}")
    elif a == "edit":
        if b["stage"] > 2: raise HTTPException(409, "Posted or paid bills can't be edited")
        cols = d.get("columnOrder") or []
        b.update(cols=cols, noQty=bool(d.get("noQty")), lines=lines_from(d, cols), tax=0, srcText="")
        b["total"] = num(d.get("total")) or tot(b)
        validate(b); b["stage"] = 1    # an edit needs a fresh approval
        say("Edited the invoice lines. Checks re-run.")
    else: raise HTTPException(404, "Unknown action")
    save(); return b

@app.post("/api/v1/bills/{i}/messages")
def note(i: int, d: dict):
    get(i)["chat"].append({"who": "You", "text": d.get("text", ""), "t": "Just now"}); save(); return {"ok": True}

@app.get("/api/v1/vendors")
def vendors():
    o = {v["name"]: {**v, "n": 0, "total": 0, "risk": False} for v in db["vendors"]}
    for b in db["bills"]:
        v = o.setdefault(b["vendor"], {"name": b["vendor"], "n": 0, "total": 0, "risk": False})
        v["n"] += 1; v["total"] += tot(b); v["risk"] |= b["sev"] == "x"
    return list(o.values())

@app.post("/api/v1/vendors")
def add_vendor(v: dict):
    name = (v.get("name") or "").strip()
    if not name: raise HTTPException(422, "Vendor name is required")
    if any(norm(x["name"]) == norm(name) for x in db["vendors"]): raise HTTPException(409, "Vendor already exists")
    rec = {"name": name, **{k: v.get(k) or "" for k in ("email", "taxId", "bank", "terms")}}
    db["vendors"].append(rec); save(); return rec

@app.get("/api/v1/accounts")
def accounts(): return db["accounts"]

@app.post("/api/v1/accounts")
def add_account(a: dict):
    code, name, typ = (a.get("code") or "").strip(), (a.get("name") or "").strip(), a.get("type")
    if not code or not name or typ not in ("Asset", "Liability", "Equity", "Income", "Expense"): raise HTTPException(422, "Code, name and a valid type are required")
    if any(x["code"] == code for x in db["accounts"]): raise HTTPException(409, "Account code already exists")
    acc = {"code": code, "name": name, "type": typ}; db["accounts"].append(acc); save(); return acc

@app.get("/api/v1/journal")
def journal(): return db["journal"]

@app.post("/api/v1/journal")
def add_journal(j: dict):
    e = post_journal(j.get("date"), j.get("ref", ""), j.get("memo", ""), j.get("lines") or []); save(); return e

@app.get("/api/v1/config")
def get_cfg(): return db["cfg"]

@app.put("/api/v1/config")
def put_cfg(c: dict): db["cfg"].update(c); save(); return db["cfg"]

@app.post("/api/v1/ai/extract")          # OCR model reads the image, analysis model structures it
async def extract(b: dict):
    text = await ocr(b["image"], b.get("mime") or "image/png") if b.get("image") else (b.get("text") or "")
    if not text.strip(): raise HTTPException(400, "Send text or an image")
    x = await chat([{"role": "system", "content": EXTRACT}, {"role": "user", "content": text}], True)
    x["srcText"] = text; return x

@app.post("/api/v1/ai/suggest-account")
async def suggest(b: dict):
    x = get(b["bill"])
    r = await chat([{"role": "user", "content": f'You are an accountant. Pick ONE account from: {", ".join(expense_names())}. Return JSON {{"account":"","reason":""}} with a one-sentence reason.\nVendor: {x["vendor"]}\nLines: {"; ".join(l[0] for l in x["lines"])}'}], True)
    a = r.get("account") if r.get("account") in expense_names() else expense_names()[0]
    return {"account": a, "reason": r.get("reason", ""), "journal": [[a, "Dr", tot(x)], ["2000 Accounts payable", "Cr", tot(x)]]}

@app.post("/api/v1/ai/draft")
async def draft(b: dict):
    x, k = get(b["bill"]), b.get("kind")
    who = "message to the vendor asking them to clarify" if k == "info" else "note to a finance manager explaining why this needs escalation"
    issues = " ".join(f"{c[1]}: {c[2]}" for c in x["checks"] if c[0] != "ok") or "none"
    return await chat([{"role": "user", "content": f"Write a short, polite {who}. Use only these facts. Plain text, under 90 words, no subject line.\nBill {x['ref']} from {x['vendor']}, total {m(tot(x))}.\nIssues: {issues}"}])

@app.post("/api/v1/ai/ask")               # answers grounded in the stored bills and policies
async def ask(b: dict):
    data = json.dumps({"bills": [{"ref": x["ref"], "vendor": x["vendor"], "total": tot(x), "stage": STAGES[x["stage"]], "due": x["due"],
        "issues": [f"{c[1]}: {c[2]}" for c in x["checks"] if c[0] != "ok"]} for x in db["bills"]],
        "policies": {k: db["cfg"][k] for k in ("approvalLimit", "lodgingCap", "mealCap")}})
    return await chat([{"role": "system", "content": "You are a finance assistant. Answer ONLY from DATA. Cite bill numbers. If DATA lacks the answer, say so. Be brief."},
                       {"role": "user", "content": f"DATA: {data}\nQuestion: {b.get('question', '')}"}])

Path("static").mkdir(exist_ok=True)
app.mount("/", StaticFiles(directory="static", html=True), name="web")
