"""Claude Gesture backend: FastAPI + WebSocket inference + GenAI sentence composer.

Browser does hand tracking (MediaPipe, on-device) and sends 63 numbers per frame.
This server runs the trained models (RF / XGBoost / PyTorch MLP / ensemble) and returns probabilities.

Run:  .venv\\Scripts\\python -m uvicorn server.app:app --port 8000
"""
import asyncio, io, json, os, re, sys, threading, time, urllib.request
import soundfile as sf
import numpy as np
import joblib
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from xgboost import XGBClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.mlp import MLP  # noqa: E402

MODELS = os.path.join(ROOT, "models")
torch.set_num_threads(2)


def load_env():
    p = os.path.join(ROOT, ".env")
    if os.path.exists(p):
        for line in open(p):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()


class Task:
    def __init__(self, name):
        self.metrics = json.load(open(os.path.join(MODELS, f"{name}_metrics.json")))
        self.classes = self.metrics["classes"]
        self.rf = joblib.load(os.path.join(MODELS, f"{name}_rf.joblib"))
        self.rf.n_jobs = 1  # one sample per frame: thread pool start-up cost 100s of ms, single thread is ~10 ms
        self.xgb = XGBClassifier(); self.xgb.load_model(os.path.join(MODELS, f"{name}_xgb.json"))
        self.xgb.set_params(n_jobs=1)
        self.mlp = MLP(63, len(self.classes))
        self.mlp.load_state_dict(torch.load(os.path.join(MODELS, f"{name}_mlp.pt"))); self.mlp.eval()

    def predict(self, f, model):
        x = np.asarray(f, dtype=np.float32).reshape(1, 63)
        out = {}
        if model in ("rf", "ensemble"):
            out["rf"] = self.rf.predict_proba(x)[0]
        if model in ("xgb", "ensemble"):
            out["xgb"] = self.xgb.predict_proba(x)[0]
        if model in ("mlp", "ensemble"):
            with torch.no_grad():
                out["mlp"] = torch.softmax(self.mlp(torch.from_numpy(x)), 1)[0].numpy()
        return np.mean(list(out.values()), axis=0)  # ensemble = soft voting


TASKS = {n: Task(n) for n in ("alphabet", "words") if os.path.exists(os.path.join(MODELS, f"{n}_metrics.json"))}
app = FastAPI(title="Claude Gesture")


@app.middleware("http")
async def no_stale_files(request, call_next):
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-cache"  # always revalidate, so an edited app.js is never served stale
    return resp


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    try:
        while True:
            msg = await sock.receive_json()
            task = TASKS.get(msg.get("task"), next(iter(TASKS.values())))
            f = msg.get("f")
            if not isinstance(f, list) or len(f) != 63:  # trust boundary: reject malformed frames
                await sock.send_json({"error": "need 63 features"}); continue
            t = time.perf_counter()
            p = task.predict(f, msg.get("model", "ensemble"))
            top = np.argsort(p)[::-1][:5]
            await sock.send_json({"top": [[task.classes[i], round(float(p[i]), 4)] for i in top],
                                  "ms": round((time.perf_counter() - t) * 1000, 2), "id": msg.get("id")})
    except WebSocketDisconnect:
        pass


# Natural offline voice: Kokoro-82M (Hugging Face hexgrad/Kokoro-82M, Apache-2.0), int8 ONNX on CPU, ~1x real time.
TTS_DIR = os.path.join(MODELS, "tts")
VOICES = {"heart": ("af_heart", "en-us"), "michael": ("am_michael", "en-us"), "hindi_f": ("hf_alpha", "hi"), "hindi_m": ("hm_omega", "hi")}
_tts, _tts_cache, _tts_lock = None, {}, threading.Lock()


def tts_wav(text, voice):
    global _tts
    key = (text, voice)
    with _tts_lock:  # one synthesis at a time: they share the CPU anyway
        if key not in _tts_cache:
            if _tts is None:
                from kokoro_onnx import Kokoro
                _tts = Kokoro(os.path.join(TTS_DIR, "kokoro-v1.0.int8.onnx"), os.path.join(TTS_DIR, "voices-v1.0.bin"))
            name, lang = VOICES[voice]
            audio, sr = _tts.create(text, voice=name, speed=1.0, lang=lang)
            buf = io.BytesIO(); sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
            if len(_tts_cache) < 300:
                _tts_cache[key] = buf.getvalue()
            return buf.getvalue()
        return _tts_cache[key]


@app.get("/api/tts")
async def tts(text: str, voice: str = "heart"):
    text = text.strip()[:300]  # trust boundary: short text, known voice only
    if not text or voice not in VOICES:
        return Response(status_code=400)
    try:
        data = await asyncio.to_thread(tts_wav, text, voice)
    except Exception as e:  # browser falls back to its own voice
        return Response(str(e), status_code=503)
    return Response(data, media_type="audio/wav")


@app.get("/api/metrics")
def metrics():
    return {n: t.metrics for n, t in TASKS.items()}


class ComposeIn(BaseModel):
    tokens: str
    context: str = ""


SYSTEM = ("You help a deaf or speech-impaired person talk. You get raw output of a sign-language recognizer: "
          "fingerspelled letters (may contain small spelling mistakes or missing letters) and whole-word signs in CAPS. "
          "Rewrite it as ONE short, natural, polite English sentence the person most likely meant. "
          "Fix spelling of fingerspelled words. Infer the intent from keywords (it is telegraphic, like a text message). "
          "A bare object (water, food, doctor) usually means the person wants or needs it. "
          "Do not add facts that are not implied. Reply with the sentence only.\n"
          "Examples:\nHELLO BATHROOM -> Hello, where is the bathroom?\nHELO MY NAM RAGHAV -> Hello, my name is Raghav.\n"
          "NO WATR -> No, I don't want water.\nYES THANK YOU -> Yes, thank you.\nMOM SICK -> My mom is sick.\nTHIRSTY DRINK -> I'm thirsty, can I have a drink?\nHELP DOCTR -> Please help, I need a doctor.")


def llm(system, user, max_tokens=400):
    """One Groq chat call. Free tier allows 10 requests/min: on 429 wait as told (max 6 s) and retry once."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("no GROQ_API_KEY")
    body = json.dumps({"model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"), "temperature": 0.2, "max_tokens": max_tokens,
                       "reasoning_effort": "low",
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", body,
                                 {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "claude-gesture"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.load(r)["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            print(f"Groq HTTP {e.code} (attempt {attempt + 1})", flush=True)
            if e.code != 429 and e.code < 500 or attempt == 1:
                raise
            time.sleep(min(float(e.headers.get("retry-after") or 2), 6))


def llm_list(system, user, n, max_tokens=500):
    """LLM reply that must be a JSON array of n short strings (trust boundary: validate shape and length)."""
    out = json.loads(re.search(r"\[.*\]", llm(system, user, max_tokens), re.S).group(0))
    out = [str(x).strip()[:120] for x in out if str(x).strip()]
    if len(out) < n:
        raise ValueError(f"expected {n} items, got {len(out)}")
    return out[:n]


def groq(tokens, context):
    user = f"Conversation so far:\n{context}\n\nRecognizer output: {tokens}" if context else f"Recognizer output: {tokens}"
    return llm(SYSTEM, user).strip('"')


WORDS = {"YES": "Yes", "NO": "No", "HELLO": "Hello", "BATHROOM": "where is the bathroom"}


def offline(tokens):
    """No-internet fallback so the demo never breaks: simple template rules."""
    parts = [WORDS.get(w, w.lower()) for w in tokens.split()]
    s = " ".join(parts).strip()
    if not s:
        return ""
    s = s[0].upper() + s[1:]
    return s + ("?" if re.search(r"\b(where|what|how|bathroom)\b", s.lower()) else ".")


@app.post("/api/compose")
def compose(inp: ComposeIn):
    tokens = inp.tokens.strip()[:300]
    if not tokens:
        return {"sentence": "", "source": "empty"}
    try:
        return {"sentence": groq(tokens, inp.context[-800:]), "source": "Groq LLM"}
    except Exception as e:
        return {"sentence": offline(tokens), "source": f"offline rules ({type(e).__name__})"}


class SuggestIn(BaseModel):
    prefix: str
    before: str = ""


@app.post("/api/suggest")
def suggest(inp: SuggestIn):
    """Next-word help while fingerspelling: 3 likely words that start with the letters signed so far."""
    prefix = re.sub(r"[^A-Za-z]", "", inp.prefix)[:20].lower()
    if len(prefix) < 2:
        return {"words": []}
    try:
        words = llm_list("You complete words for a deaf person who is fingerspelling slowly. Reply with a JSON array of 3 common "
                         "English words that start with the given letters and fit the sentence so far. Lowercase, no explanations.",
                         f"Sentence so far: {inp.before[-200:] or '(start)'}\nLetters: {prefix}", 3, 300)
        return {"words": [w.lower() for w in words if w.lower().startswith(prefix)][:3]}
    except Exception as e:
        return {"words": [], "error": type(e).__name__}


class RepliesIn(BaseModel):
    heard: str
    context: str = ""


@app.post("/api/replies")
def replies(inp: RepliesIn):
    """The hearing person said something: offer 3 short answers the signer can send with one tap."""
    heard = inp.heard.strip()[:300]
    try:
        return {"replies": llm_list("A deaf person is in a conversation. The other person just spoke. Suggest 3 short, different, natural "
                                    "replies the deaf person might want to give (max 8 words each, first person). "
                                    "Reply with a JSON array of 3 strings only.",
                                    f"Conversation so far:\n{inp.context[-600:]}\n\nThey just said: {heard}", 3), "source": "Groq LLM"}
    except Exception as e:
        return {"replies": ["Yes, please.", "No, thank you.", "Could you repeat that, please?"], "source": f"default ({type(e).__name__})"}


class TranslateIn(BaseModel):
    texts: list[str]


_hi_cache = {}


@app.post("/api/translate")
def translate(inp: TranslateIn):
    """English -> Hindi (Devanagari) for the Hindi voice. One LLM call for the whole list; cached."""
    texts = [t.strip()[:200] for t in inp.texts[:20]]
    todo = [t for t in dict.fromkeys(texts) if t and t not in _hi_cache]
    if todo:
        try:
            out = llm_list("Translate each English sentence into simple, natural spoken Hindi in Devanagari script, the way people "
                           "talk every day. Keep names as they are. Reply with a JSON array of translations in the same order only.",
                           json.dumps(todo, ensure_ascii=False), len(todo), 1200)
            _hi_cache.update(zip(todo, out))
        except Exception as e:
            return {"texts": texts, "error": type(e).__name__}  # caller falls back to English
    return {"texts": [_hi_cache.get(t, t) for t in texts]}


class BoardIn(BaseModel):
    situation: str
    keys: list[str]


@app.post("/api/board")
def board(inp: BoardIn):
    """Write a phrase board for a situation (e.g. hospital visit): one short sentence per sign, most important first."""
    situation, keys = inp.situation.strip()[:120], inp.keys[:20]
    if not situation or not keys:
        return {"error": "need a situation"}
    try:
        return {"phrases": llm_list(f"A deaf person will use a board of {len(keys)} one-sign sentences in this situation. Write the "
                                    f"{len(keys)} most useful short sentences they would need to say (max 9 words each, first person, "
                                    "polite, the most urgent or common first; include a greeting, yes/no style answers and asking for help; no personal facts such as names, allergies or medicines). "
                                    f"Reply with a JSON array of exactly {len(keys)} strings only.",
                                    f"Situation: {situation}", len(keys), 900)}
    except Exception as e:
        return {"error": f"could not write phrases ({type(e).__name__}), try again in a minute"}


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "web", "index.html"))


app.mount("/models", StaticFiles(directory=MODELS), name="models")
app.mount("/", StaticFiles(directory=os.path.join(ROOT, "web")), name="web")
