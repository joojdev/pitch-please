"""Pitch Please - servidor local. Rode com ./run.sh e abra http://localhost:8000"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import threading
import time
import traceback
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

import engine as E

ROOT = Path(__file__).parent
DATA = Path(os.environ.get("PITCH_DATA", ROOT / "projects"))
DATA.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Pitch Please")
HEAVY = threading.Lock()      # um trabalho pesado por vez (cabe em 8 GB)
META_LOCK = threading.Lock()
DEFAULT_OPTS = {"gain_db": 0.0, "autotune": None, "nudge_ms": 0.0, "rescue": False}


class Proj:
    """Um projeto = uma pasta. Guarda em memoria so os arrays do projeto aberto."""
    _open: "Proj | None" = None

    def __init__(self, pid: str):
        if not re.fullmatch(r"[a-z0-9]{6,20}", pid):
            raise HTTPException(404, "Projeto não encontrado")
        self.id, self.dir = pid, DATA / pid
        if not (self.dir / "project.json").exists():
            raise HTTPException(404, "Projeto não encontrado")
        self.meta = json.loads((self.dir / "project.json").read_text())
        self._c: dict = {}

    @classmethod
    def get(cls, pid: str) -> "Proj":
        if cls._open is None or cls._open.id != pid:
            cls._open = Proj(pid)
        return cls._open

    def save(self):
        with META_LOCK:
            tmp = self.dir / "project.json.tmp"
            tmp.write_text(json.dumps(self.meta, ensure_ascii=False))
            tmp.replace(self.dir / "project.json")

    def arr(self, name: str) -> np.ndarray:
        if name not in self._c:
            if name == "vm":
                self._c[name] = sf.read(self.dir / "guide.wav", dtype="float32")[0]
            elif name == "f0":
                self._c[name] = np.load(self.dir / "f0.npy")
            elif name == "notes":
                self._c[name] = E.note_track(self.arr("f0"))
            elif name == "inst":
                self._c[name] = sf.read(self.dir / "instrumental.wav", dtype="float32", always_2d=True)[0]
        return self._c[name]

    def phrase(self, phid: str) -> dict:
        for p in self.meta["phrases"]:
            if p["id"] == phid:
                return p
        raise HTTPException(404, "Frase não encontrada")

    def progress(self, pct: float, msg: str):
        self.meta["progress"] = {"pct": round(float(pct), 1), "msg": msg}
        self.save()


# ------------------------------------------------------------------ trabalhos

def job_analyze(pid: str):
    P = Proj.get(pid)
    try:
        with HEAVY:
            t = time.time()
            P.progress(1, "Lendo o áudio")
            y = E.load_audio(str(P.dir / P.meta["file"]))
            if len(y) < E.SR * 5:
                raise RuntimeError("Áudio curto demais.")
            E.unload_models()
            P.progress(3, "Separando voz e instrumental (a parte demorada)")
            voc, inst = E.separate(y, lambda p: P.progress(3 + 57 * p, f"Separando voz e instrumental ({int(p * 100)}%)"))
            del y
            E.save_wav(str(P.dir / "vocals.wav"), voc)
            E.save_wav(str(P.dir / "guide.wav"), voc.mean(1))
            E.save_wav(str(P.dir / "instrumental.wav"), inst)
            P.progress(61, "Medindo o andamento")
            bpm = E.detect_bpm(inst.mean(1))
            del inst
            an = E.analyze_vocals(voc, lambda p, m: P.progress(62 + 33 * p, m))
            E.unload_models()
            np.save(P.dir / "f0.npy", an.pop("f0"))
            P.progress(96, "Identificando os efeitos da voz")
            fx = E.detect_fx(voc, np.load(P.dir / "f0.npy"), bpm)
            P.meta.update(an)
            P.meta.update({"bpm": bpm, "fx_detected": fx["detected"], "fx_summary": fx["summary"],
                           "fx": fx["preset"], "fx_default": dict(fx["preset"]), "takes": {},
                           "status": "ready", "took_s": int(time.time() - t)})
            P._c.clear()
            P.progress(100, "Pronto")
    except Exception as e:
        traceback.print_exc()
        P.meta["status"] = "error"
        P.meta["error"] = str(e)
        P.save()


def render_take(P: Proj, phid: str):
    tk = P.meta["takes"][phid]
    raw, _ = sf.read(P.dir / "takes" / f"{phid}_raw.wav", dtype="float32")
    y, pos = E.process_take(raw, tk["t0"], P.phrase(phid), tk["eval"], P.arr("vm"), P.arr("notes"),
                            P.meta["key"]["scale"], P.meta["fx"], tk["opts"])
    E.save_wav(str(P.dir / "takes" / f"{phid}.wav"), y)
    tk["pos"], tk["v"] = round(float(pos), 4), tk.get("v", 0) + 1


def job_reprocess(pid: str):
    P = Proj.get(pid)
    try:
        with HEAVY:
            ids = list(P.meta["takes"])
            for i, phid in enumerate(ids):
                P.progress(100 * i / max(len(ids), 1), f"Reaplicando efeitos ({i + 1}/{len(ids)})")
                render_take(P, phid)
            P.meta["status"] = "ready"
            P.progress(100, "Pronto")
    except Exception as e:
        traceback.print_exc()
        P.meta["status"], P.meta["error"] = "ready", str(e)
        P.save()


# ------------------------------------------------------------------------ API

@app.get("/api/projects")
def list_projects():
    out = []
    for d in sorted(DATA.iterdir(), key=lambda p: -p.stat().st_mtime):
        f = d / "project.json"
        if f.exists():
            m = json.loads(f.read_text())
            out.append({"id": d.name, "name": m.get("name"), "status": m.get("status"),
                        "duration": m.get("duration"), "phrases": len(m.get("phrases", [])),
                        "takes": sum(1 for t in m.get("takes", {}).values() if t.get("accepted"))})
    return out


@app.post("/api/projects")
async def create_project(file: UploadFile = File(...)):
    pid = uuid.uuid4().hex[:10]
    d = DATA / pid
    (d / "takes").mkdir(parents=True)
    ext = Path(file.filename or "musica").suffix.lower()
    ext = ext if re.fullmatch(r"\.[a-z0-9]{2,5}", ext) else ".bin"
    with open(d / f"song{ext}", "wb") as out:
        shutil.copyfileobj(file.file, out)
    meta = {"name": Path(file.filename or "musica").stem[:80], "file": f"song{ext}", "status": "analyzing",
            "progress": {"pct": 0, "msg": "Na fila"}, "phrases": [], "takes": {}}
    (d / "project.json").write_text(json.dumps(meta, ensure_ascii=False))
    threading.Thread(target=job_analyze, args=(pid,), daemon=True).start()
    return {"id": pid}


def job_download(pid: str, url: str):
    """Baixa o audio do link com yt-dlp e segue para a analise."""
    P = Proj.get(pid)
    try:
        import yt_dlp

        def hook(d):
            if d.get("status") == "downloading":
                P.progress(0, "Baixando do link " + (d.get("_percent_str") or "").strip())

        opts = {"format": "bestaudio/best", "outtmpl": str(P.dir / "song.%(ext)s"), "noplaylist": True,
                "quiet": True, "no_warnings": True, "progress_hooks": [hook]}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            P.meta["file"] = Path(ydl.prepare_filename(info)).name
            P.meta["name"] = (info.get("title") or "musica")[:80]
        P.save()
    except Exception as e:
        P.meta["status"] = "error"
        P.meta["error"] = "Não consegui baixar desse link: " + str(e)[:300]
        P.save()
        return
    job_analyze(pid)


@app.post("/api/projects/url")
def create_from_url(url: str = Body(..., embed=True)):
    url = url.strip()
    if not re.fullmatch(r"https?://[^\s]{4,500}", url):
        raise HTTPException(400, "Cole um link completo, começando com http.")
    pid = uuid.uuid4().hex[:10]
    d = DATA / pid
    (d / "takes").mkdir(parents=True)
    meta = {"name": "baixando...", "file": "", "status": "analyzing",
            "progress": {"pct": 0, "msg": "Baixando do link"}, "phrases": [], "takes": {}}
    (d / "project.json").write_text(json.dumps(meta, ensure_ascii=False))
    threading.Thread(target=job_download, args=(pid, url), daemon=True).start()
    return {"id": pid}


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    return Proj.get(pid).meta


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    P = Proj.get(pid)
    if P.meta.get("status") == "analyzing":
        raise HTTPException(409, "Espere a análise terminar.")
    shutil.rmtree(P.dir)
    Proj._open = None
    return {"ok": True}


@app.post("/api/step")
def set_step(step: str = Body(..., embed=True)):
    """A tela avisa em que passo esta; fora da gravacao os modelos saem da memoria."""
    if step != "record" and not HEAVY.locked():
        E.unload_models()
    return {"ok": True}


@app.get("/api/projects/{pid}/audio/{name}")
def audio(pid: str, name: str):
    P = Proj.get(pid)
    if not re.fullmatch(r"(instrumental|guide|p\d{3})\.wav", name):
        raise HTTPException(404)
    path = P.dir / name if name[0] != "p" else P.dir / "takes" / name
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.patch("/api/projects/{pid}/phrases/{phid}")
def edit_phrase(pid: str, phid: str, body: dict = Body(...)):
    P = Proj.get(pid)
    p = P.phrase(phid)
    if "text" in body and body["text"].strip() != p["text"]:
        p["text"] = body["text"].strip()[:300]
        p["words"] = []                     # sem tempo por palavra depois de editar
        p["kind"] = "lyric" if p["text"] else "vocalize"
    P.save()
    return p


@app.delete("/api/projects/{pid}/phrases/{phid}")
def delete_phrase(pid: str, phid: str):
    P = Proj.get(pid)
    P.phrase(phid)
    P.meta["phrases"] = [p for p in P.meta["phrases"] if p["id"] != phid]
    P.meta["takes"].pop(phid, None)
    P.save()
    return {"ok": True}


@app.post("/api/projects/{pid}/phrases/{phid}/merge")
def merge_phrase(pid: str, phid: str):
    """Junta a frase com a proxima."""
    P = Proj.get(pid)
    ps = P.meta["phrases"]
    i = ps.index(P.phrase(phid))
    if i + 1 >= len(ps):
        raise HTTPException(400, "Não há próxima frase.")
    a, b = ps[i], ps[i + 1]
    both_timed = (a["words"] or not a["text"]) and (b["words"] or not b["text"])
    a["text"] = (a["text"] + " " + b["text"]).strip()
    a["words"] = a["words"] + b["words"] if both_timed else []
    a["end"] = b["end"]
    a["kind"] = "lyric" if a["text"] else "vocalize"
    a["notes"] = E.notes_from_track(P.arr("notes"), int(a["start"] / E.HOP), int(a["end"] / E.HOP))
    ps.pop(i + 1)
    P.meta["takes"].pop(a["id"], None)
    P.meta["takes"].pop(b["id"], None)
    P.save()
    return a


def _renumber(P: Proj, phrases: list[dict]):
    phrases.sort(key=lambda p: p["start"])
    nt = P.arr("notes")
    for i, p in enumerate(phrases):
        p["id"] = f"p{i + 1:03d}"
        p["notes"] = E.notes_from_track(nt, int(p["start"] / E.HOP), int(p["end"] / E.HOP))
    P.meta["phrases"] = phrases
    P.meta["takes"] = {}
    P._c.pop("takes", None)


def lrclib_search(q: str) -> list[dict]:
    """Busca letras na LRCLIB (API publica, sem chave)."""
    url = "https://lrclib.net/api/search?" + urllib.parse.urlencode({"q": q})
    req = urllib.request.Request(url, headers={"User-Agent": "pitch-please/0.1"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


@app.get("/api/projects/{pid}/lyrics/search")
def search_lyrics(pid: str, q: str):
    """Procura a letra pelo nome; entre as versoes, escolhe a de duracao mais parecida."""
    P = Proj.get(pid)
    q = q.strip()[:120]
    if len(q) < 2:
        raise HTTPException(400, "Escreva o nome da música e do artista.")
    try:
        found = lrclib_search(q)
    except Exception:
        raise HTTPException(502, "Não consegui falar com o serviço de letras (lrclib.net). Confira a internet.")
    found = [d for d in found if isinstance(d, dict) and (d.get("plainLyrics") or "").strip()]
    if not found:
        raise HTTPException(404, "Não achei essa letra. Tente escrever \"nome da música artista\".")
    dur = float(P.meta.get("duration") or 0)
    best = min(found, key=lambda d: abs(float(d.get("duration") or 0) - dur))
    return {"title": best.get("trackName") or "", "artist": best.get("artistName") or "",
            "duration": best.get("duration"), "text": best["plainLyrics"].strip()[:20000]}


@app.post("/api/projects/{pid}/lyrics")
def set_lyrics(pid: str, text: str = Body(..., embed=True)):
    """Refaz as frases seguindo a letra colada (uma frase por linha). Apaga as gravacoes."""
    P = Proj.get(pid)
    if P.meta.get("status") != "ready":
        raise HTTPException(409, "Ocupado.")
    asr = P.meta.get("asr_words") or [w for p in P.meta.get("phrases_auto", P.meta["phrases"]) for w in p["words"]]
    new, stats = E.phrases_from_lyrics(text[:20000], asr, P.arr("vm"), P.arr("f0"))
    if stats["used"] < 2 or stats["matched"] < 0.25:
        raise HTTPException(400, "Essa letra não bate com o que ouvi na música "
                                 f"({int(stats['matched'] * 100)}% das palavras). Confira se é a letra certa.")
    P.meta.setdefault("phrases_auto", P.meta["phrases"])
    # trechos cantados que a letra nao cobriu (ooh, refrao repetido a mais) ficam como estavam
    keep = [p for p in P.meta["phrases_auto"]
            if not any(min(p["end"], q["end"]) - max(p["start"], q["start"]) > 0.2 for q in new)]
    _renumber(P, new + [dict(p) for p in keep])
    stats["kept"] = len(keep)
    P.meta["lyrics"], P.meta["lyrics_stats"] = text[:20000], stats
    P.save()
    return stats


@app.delete("/api/projects/{pid}/lyrics")
def reset_lyrics(pid: str):
    """Volta para as frases detectadas automaticamente."""
    P = Proj.get(pid)
    if "phrases_auto" in P.meta:
        _renumber(P, [dict(p) for p in P.meta.pop("phrases_auto")])
        P.meta.pop("lyrics", None)
        P.meta.pop("lyrics_stats", None)
        P.save()
    return {"ok": True}


@app.post("/api/projects/{pid}/phrases/{phid}/split")
def split_phrase(pid: str, phid: str, word: int = Body(..., embed=True)):
    """Divide a frase antes da palavra `word` (para vocais emendados sem respiro)."""
    P = Proj.get(pid)
    ps = P.meta["phrases"]
    a = P.phrase(phid)
    i = ps.index(a)
    timed = bool(a["words"])
    ws = a["words"] if timed else [{"w": t} for t in a["text"].split()]
    if not 0 < word < len(ws):
        raise HTTPException(400, "Escolha uma palavra do meio da frase.")
    if timed:
        cut = round((ws[word - 1]["e"] + ws[word]["s"]) / 2, 3)
    else:
        n1 = sum(len(w["w"]) + 1 for w in ws[:word])
        n = sum(len(w["w"]) + 1 for w in ws)
        cut = round(a["start"] + (a["end"] - a["start"]) * n1 / n, 3)
    nid = "p%03d" % (max(int(p["id"][1:]) for p in ps) + 1)
    b = {"id": nid, "start": cut, "end": a["end"], "kind": "lyric", "text": " ".join(w["w"] for w in ws[word:]),
         "words": ws[word:] if timed else []}
    a["end"], a["text"], a["words"] = cut, " ".join(w["w"] for w in ws[:word]), ws[:word] if timed else []
    for x in (a, b):
        x["notes"] = E.notes_from_track(P.arr("notes"), int(x["start"] / E.HOP), int(x["end"] / E.HOP))
    ps.insert(i + 1, b)
    P.meta["takes"].pop(phid, None)
    P.save()
    return {"ok": True}


@app.post("/api/projects/{pid}/phrases/{phid}/take")
async def upload_take(pid: str, phid: str, request: Request, sr: int, t0: float):
    """Corpo = Float32 cru (mono). Amostra 0 = instante t0 da musica."""
    P = Proj.get(pid)
    p = P.phrase(phid)
    raw = np.frombuffer(await request.body(), dtype="<f4")
    if len(raw) < sr * 0.3 or not 8000 <= sr <= 192000:
        raise HTTPException(400, "Gravação vazia.")
    take = E.resample(raw, sr, E.SR)
    with HEAVY:
        ev = E.evaluate_take(take, t0, p, P.arr("vm"), P.arr("f0"), P.meta.get("language", "en"),
                             check_lyrics=bool(p["text"]))
        sf.write(P.dir / "takes" / f"{phid}_raw.wav", take, E.SR, subtype="FLOAT")
        old = P.meta["takes"].get(phid, {})
        opts = dict(DEFAULT_OPTS, rescue=bool(ev.get("auto_rescue")))
        P.meta["takes"][phid] = {"t0": t0, "eval": ev, "opts": opts, "v": old.get("v", 0),
                                 "accepted": ev["verdict"] != "redo"}
        render_take(P, phid)
    P.save()
    return P.meta["takes"][phid]


@app.patch("/api/projects/{pid}/phrases/{phid}/take")
def update_take(pid: str, phid: str, body: dict = Body(...)):
    P = Proj.get(pid)
    tk = P.meta["takes"].get(phid)
    if not tk:
        raise HTTPException(404, "Sem gravação nessa frase.")
    if "accepted" in body:
        tk["accepted"] = bool(body["accepted"])
    changed = False
    for k in DEFAULT_OPTS:
        if k in body.get("opts", {}) and body["opts"][k] != tk["opts"].get(k):
            tk["opts"][k] = body["opts"][k]
            changed = True
    if changed:
        with HEAVY:
            render_take(P, phid)
    P.save()
    return tk


@app.delete("/api/projects/{pid}/phrases/{phid}/take")
def delete_take(pid: str, phid: str):
    P = Proj.get(pid)
    P.meta["takes"].pop(phid, None)
    P.save()
    return {"ok": True}


@app.put("/api/projects/{pid}/fx")
def set_fx(pid: str, body: dict = Body(...)):
    P = Proj.get(pid)
    if P.meta.get("status") != "ready":
        raise HTTPException(409, "Ocupado.")
    for k, v in body.items():
        if k in P.meta["fx"]:
            P.meta["fx"][k] = v
    if P.meta["takes"]:
        P.meta["status"] = "reprocessing"
        P.save()
        threading.Thread(target=job_reprocess, args=(pid,), daemon=True).start()
    else:
        P.save()
    return P.meta


@app.get("/api/projects/{pid}/export")
def export(pid: str, fmt: str = "wav"):
    P = Proj.get(pid)
    takes = []
    for phid, tk in P.meta["takes"].items():
        if tk.get("accepted") and (P.dir / "takes" / f"{phid}.wav").exists():
            takes.append((sf.read(P.dir / "takes" / f"{phid}.wav", dtype="float32", always_2d=True)[0], tk["pos"]))
    inst = P.arr("inst")
    if fmt == "vocals":
        mix = E.mixdown(np.zeros_like(inst), takes)
    else:
        mix = E.mixdown(inst, takes, float(P.meta["fx"].get("inst_db", 0)))
    name = re.sub(r"[^\w\- ]", "", P.meta["name"]) or "cover"
    if fmt == "mp3":
        return Response(E.encode_mp3(mix), media_type="audio/mpeg",
                        headers={"Content-Disposition": f'attachment; filename="{name} (cover).mp3"'})
    buf = io.BytesIO()
    sf.write(buf, mix, E.SR, format="WAV", subtype="PCM_16")
    suffix = "voz" if fmt == "vocals" else "cover"
    return Response(buf.getvalue(), media_type="audio/wav",
                    headers={"Content-Disposition": f'attachment; filename="{name} ({suffix}).wav"'})


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
