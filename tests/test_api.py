import json

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import app as A
import engine as E
from conftest import voice

PID = "testproj01"
WORDS = [("hold", 1.0, 1.3), ("me", 1.3, 1.5), ("close", 1.5, 2.0), ("never", 2.0, 2.5), ("go", 2.5, 3.0)]


@pytest.fixture()
def client():
    """Projeto ja 'preparado', montado na mao (sem rodar Demucs/Whisper)."""
    d = A.DATA / PID
    (d / "takes").mkdir(parents=True, exist_ok=True)
    vm = voice([(60, 0.5), (62, 0.5), (64, 0.5), (65, 0.5)], start=1.0, total=8.0) \
        + voice([(67, 1.0)], start=5.0, total=8.0)
    sf.write(d / "guide.wav", vm, E.SR)
    sf.write(d / "instrumental.wav", np.zeros((len(vm), 2), np.float32), E.SR)
    f0 = E.pitch_track(vm)
    np.save(d / "f0.npy", f0)
    nt = E.note_track(f0)
    phrases = [
        {"id": "p001", "start": 1.0, "end": 3.0, "kind": "lyric", "text": " ".join(w for w, _, _ in WORDS),
         "words": [{"w": w, "s": s, "e": e} for w, s, e in WORDS], "notes": E.notes_from_track(nt, 100, 300)},
        {"id": "p002", "start": 5.0, "end": 6.0, "kind": "vocalize", "text": "", "words": [],
         "notes": E.notes_from_track(nt, 500, 600)},
    ]
    fx = {"mode": "melody", "autotune": 0.7, "retune_ms": 40, "comp": 0.5, "presence_db": 2.0, "air_db": 3.0,
          "reverb": 0.2, "reverb_size": 0.4, "delay": 0.0, "delay_ms": 250, "doubler": 0.0, "vocal_db": 0.0, "inst_db": 0.0}
    meta = {"name": "teste", "file": "song.wav", "status": "ready", "progress": {"pct": 100, "msg": "Pronto"},
            "duration": 8.0, "language": "en", "bpm": 120.0, "peaks": [0.1] * 10,
            "key": {"name": "C maior", "tonic": 0, "mode": "major", "scale": [0, 2, 4, 5, 7, 9, 11]},
            "phrases": phrases, "takes": {}, "fx": fx, "fx_default": dict(fx), "fx_summary": [], "fx_detected": {}}
    (d / "project.json").write_text(json.dumps(meta))
    A.Proj._open = None
    return TestClient(A.app)


def take_bytes():
    """Gravacao da frase p002 a 48 kHz, comecando 2 s antes dela (t0 = 3.0)."""
    y = voice([(67, 1.0)], start=2.05, total=3.6)
    return E.resample(y, E.SR, 48000).astype("<f4").tobytes()


def test_page_and_project_list(client):
    assert "Pitch" in client.get("/").text
    assert any(p["id"] == PID and p["phrases"] == 2 for p in client.get("/api/projects").json())
    assert client.get("/api/projects/naoexiste1").status_code == 404
    assert client.get("/api/projects/..%2Fetc").status_code == 404


def test_edit_split_merge_delete_phrase(client):
    base = f"/api/projects/{PID}/phrases"
    assert client.post(f"{base}/p001/split", json={"word": 0}).status_code == 400
    assert client.post(f"{base}/p001/split", json={"word": 3}).status_code == 200
    ps = client.get(f"/api/projects/{PID}").json()["phrases"]
    assert [p["text"] for p in ps] == ["hold me close", "never go", ""]
    assert ps[0]["end"] == ps[1]["start"] == 2.0            # emendadas: sem respiro
    assert len({p["id"] for p in ps}) == 3

    merged = client.post(f"{base}/p001/merge").json()
    assert merged["text"] == "hold me close never go" and merged["end"] == 3.0 and len(merged["words"]) == 5

    edited = client.patch(f"{base}/p001", json={"text": "outra letra"}).json()
    assert edited["text"] == "outra letra" and edited["words"] == []
    assert client.delete(f"{base}/p002").status_code == 200
    assert len(client.get(f"/api/projects/{PID}").json()["phrases"]) == 1


def test_record_adjust_and_export(client):
    url = f"/api/projects/{PID}/phrases/p002/take"
    assert client.post(url + "?sr=48000&t0=3.0", content=b"\0" * 400).status_code == 400

    tk = client.post(url + "?sr=48000&t0=3.0", content=take_bytes()).json()
    assert tk["accepted"] and tk["eval"]["verdict"] in ("ok", "warn")
    assert abs(tk["pos"] - 5.0) < 0.15 and tk["v"] == 1
    wav = client.get(f"/api/projects/{PID}/audio/p002.wav")
    assert wav.status_code == 200 and wav.content[:4] == b"RIFF"

    tk2 = client.patch(url, json={"opts": {"gain_db": -6, "rescue": True}}).json()
    assert tk2["v"] == 2 and tk2["opts"]["rescue"] is True and tk2["opts"]["gain_db"] == -6

    for fmt, magic in (("wav", b"RIFF"), ("vocals", b"RIFF"), ("mp3", None)):
        r = client.get(f"/api/projects/{PID}/export?fmt={fmt}")
        assert r.status_code == 200 and len(r.content) > 5000
        assert magic is None or r.content[:4] == magic
        assert "attachment" in r.headers["content-disposition"]

    assert client.delete(url).status_code == 200
    assert client.get(f"/api/projects/{PID}").json()["takes"] == {}


def test_bad_inputs(client):
    assert client.post("/api/projects/url", json={"url": "nao e link"}).status_code == 400
    assert client.get(f"/api/projects/{PID}/audio/project.json").status_code == 404
    assert client.patch(f"/api/projects/{PID}/phrases/p002/take", json={"accepted": True}).status_code == 404
    assert client.post("/api/step", json={"step": "mix"}).json() == {"ok": True}


def test_paste_lyrics_and_undo(client):
    base = f"/api/projects/{PID}"
    assert client.post(f"{base}/lyrics", json={"text": "nada a ver com a musica\noutra coisa"}).status_code == 400
    st = client.post(f"{base}/lyrics", json={"text": "[Verso]\nHold me close\nNever go"}).json()
    assert st["used"] == 2 and st["matched"] == 1.0
    m = client.get(base).json()
    assert [p["text"] for p in m["phrases"]] == ["Hold me close", "Never go", ""]      # mantem o trecho sem letra
    assert [p["id"] for p in m["phrases"]] == ["p001", "p002", "p003"] and m["takes"] == {}
    assert m["phrases"][0]["end"] <= m["phrases"][1]["start"] and len(m["phrases"][1]["notes"]) > 0
    assert client.delete(f"{base}/lyrics").status_code == 200
    m = client.get(base).json()
    assert len(m["phrases"]) == 2 and "phrases_auto" not in m and "lyrics" not in m


def test_search_lyrics_picks_closest_duration(client, monkeypatch):
    fake = [{"trackName": "Ao vivo", "artistName": "X", "duration": 300, "plainLyrics": "versao longa"},
            {"trackName": "Estudio", "artistName": "X", "duration": 8.2, "plainLyrics": "Hold me close\nNever go"},
            {"trackName": "Instrumental", "artistName": "X", "duration": 8.0, "plainLyrics": ""}]
    monkeypatch.setattr(A, "lrclib_search", lambda q: fake)
    r = client.get(f"/api/projects/{PID}/lyrics/search?q=teste").json()
    assert r["title"] == "Estudio" and r["text"].startswith("Hold me close")
    monkeypatch.setattr(A, "lrclib_search", lambda q: [])
    assert client.get(f"/api/projects/{PID}/lyrics/search?q=teste").status_code == 404

    def offline(q):
        raise OSError("sem rede")
    monkeypatch.setattr(A, "lrclib_search", offline)
    assert client.get(f"/api/projects/{PID}/lyrics/search?q=teste").status_code == 502
    assert client.get(f"/api/projects/{PID}/lyrics/search?q=+").status_code == 400
