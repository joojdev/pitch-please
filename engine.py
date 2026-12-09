"""Pitch Please - motor de audio.

Tudo roda em CPU:
  - Demucs (htdemucs)      -> separa voz / instrumental
  - faster-whisper         -> letra com tempo por palavra
  - Praat (parselmouth)    -> melodia (f0) e autotune por PSOLA
  - pedalboard             -> compressor, EQ, delay, reverb, limiter
"""
from __future__ import annotations

import gc
import math
import os
import re
import subprocess
import unicodedata
from math import gcd

import numpy as np
import soundfile as sf
from scipy import signal

SR = 44100          # taxa interna de tudo
HOP = 0.01          # passo (s) das curvas de f0 / atividade
DEMUCS_MODEL = os.environ.get("PITCH_DEMUCS", "htdemucs")
WHISPER_MODEL = os.environ.get("PITCH_WHISPER", "small")

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# --------------------------------------------------------------------------- IO

def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return y.astype(np.float32, copy=False)
    g = gcd(int(sr_in), int(sr_out))
    return signal.resample_poly(y, sr_out // g, sr_in // g, axis=0).astype(np.float32)


def load_audio(path: str) -> np.ndarray:
    """Le qualquer audio e devolve float32 estereo [n, 2] em SR."""
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "2",
               "-ar", str(SR), "-"]
        try:
            raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        except FileNotFoundError:
            raise RuntimeError("Formato não suportado sem ffmpeg. Instale com: sudo pacman -S ffmpeg")
        except subprocess.CalledProcessError as e:
            raise RuntimeError("Não consegui ler o audio: " + e.stderr.decode(errors="ignore")[:300])
        y, sr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy(), SR
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    elif y.shape[1] > 2:
        y = y[:, :2]
    return resample(y, sr, SR)


def save_wav(path: str, y: np.ndarray, subtype: str = "PCM_16") -> None:
    sf.write(path, np.clip(y, -1.0, 1.0), SR, subtype=subtype)


def encode_mp3(y: np.ndarray, bitrate: int = 256) -> bytes:
    import lameenc
    enc = lameenc.Encoder()
    enc.set_bit_rate(bitrate)
    enc.set_in_sample_rate(SR)
    enc.set_channels(2)
    enc.set_quality(2)
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    return bytes(enc.encode(pcm.tobytes()) + enc.flush())


# ------------------------------------------------------------------ separacao

def separate(y: np.ndarray, progress=lambda p: None) -> tuple[np.ndarray, np.ndarray]:
    """y [n,2] -> (vocais [n,2], instrumental [n,2])."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model(DEMUCS_MODEL)
    model.eval()
    vi = model.sources.index("vocals")
    wav = torch.from_numpy(np.ascontiguousarray(y.T))
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std

    n = wav.shape[1]
    chunk, ov = 30 * SR, 2 * SR
    voc = np.zeros((n, 2), np.float32)
    inst = np.zeros((n, 2), np.float32)
    wsum = np.zeros(n, np.float32)
    pos = 0
    with torch.no_grad():
        while pos < n:
            a, b = pos, min(n, pos + chunk)
            out = apply_model(model, wav[None, :, a:b], split=True, overlap=0.25,
                              shifts=0, progress=False, device="cpu")[0]
            out = out * std + mean
            v = out[vi].numpy().T
            o = (out.sum(0) - out[vi]).numpy().T
            w = np.ones(b - a, np.float32)
            if a > 0:
                w[:ov] = np.linspace(0, 1, ov, dtype=np.float32)[: b - a]
            if b < n:
                w[-ov:] = np.minimum(w[-ov:], np.linspace(1, 0, ov, dtype=np.float32))
            w = np.maximum(w, 1e-4)
            voc[a:b] += v * w[:, None]
            inst[a:b] += o * w[:, None]
            wsum[a:b] += w
            progress(b / n)
            if b >= n:
                break
            pos = b - ov
    del model
    gc.collect()
    wsum = np.maximum(wsum, 1e-4)[:, None]
    return voc / wsum, inst / wsum


# ------------------------------------------------------------ curvas basicas

def frame_rms(y: np.ndarray, hop: float = HOP, win: float = 0.03) -> np.ndarray:
    h, w = int(SR * hop), int(SR * win)
    n = max(1, len(y) // h)
    c = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    idx = np.arange(n) * h
    a = np.clip(idx - w // 2, 0, len(y))
    b = np.clip(idx + w // 2, 0, len(y))
    return np.sqrt(np.maximum(c[b] - c[a], 0) / np.maximum(b - a, 1)).astype(np.float32)


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-7))


def activity(y: np.ndarray, rel_db: float = -32.0, floor_db: float = -58.0) -> np.ndarray:
    """Mascara booleana (passo HOP) de onde ha som de verdade."""
    d = db(frame_rms(y))
    top = np.percentile(d, 95)
    # sobe o limiar acima do chiado do microfone, sem passar de 12 dB abaixo da voz
    thr = min(max(top + rel_db, floor_db, np.percentile(d, 5) + 8), top - 12)
    act = d > thr
    return _clean_mask(act, fill=0.18, drop=0.08)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.concatenate([[False], mask, [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _clean_mask(mask: np.ndarray, fill: float, drop: float) -> np.ndarray:
    mask = mask.copy()
    for a, b in _runs(~mask):
        if a > 0 and b < len(mask) and (b - a) * HOP < fill:
            mask[a:b] = True
    for a, b in _runs(mask):
        if (b - a) * HOP < drop:
            mask[a:b] = False
    return mask


def pitch_track(y: np.ndarray, fmin: float = 75, fmax: float = 900) -> np.ndarray:
    """f0 em Hz a cada HOP (0 = sem voz)."""
    import parselmouth
    n = int(len(y) / SR / HOP) + 1
    out = np.zeros(n, np.float32)
    if len(y) < SR * 0.1:
        return out
    snd = parselmouth.Sound(y.astype(np.float64), SR)
    p = snd.to_pitch_ac(time_step=HOP, pitch_floor=fmin, pitch_ceiling=fmax,
                        voicing_threshold=0.5, silence_threshold=0.05)
    f = p.selected_array["frequency"]
    idx = np.round(p.xs() / HOP).astype(int)
    ok = (idx >= 0) & (idx < n)
    out[idx[ok]] = f[ok]
    return out


def hz_to_midi(f):
    f = np.asarray(f, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = 69 + 12 * np.log2(f / 440.0)
    return np.where(f > 0, m, np.nan)


def midi_to_hz(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=np.float64) - 69) / 12)


def note_track(f0: np.ndarray) -> np.ndarray:
    """Melodia quantizada em semitons (NaN onde não ha voz)."""
    m = hz_to_midi(f0)
    out = np.full(len(m), np.nan)
    for a, b in _runs(~np.isnan(m)):
        seg = m[a:b]
        if b - a >= 7:
            seg = signal.medfilt(seg, 7)
            seg[:3], seg[-3:] = m[a:a + 3], m[b - 3:b]
        out[a:b] = np.round(seg)
    return out


def notes_from_track(nt: np.ndarray, a: int, b: int) -> list[dict]:
    """Lista de notas {t, d, midi} relativa ao frame a."""
    notes = []
    seg = nt[a:b]
    i = 0
    while i < len(seg):
        if np.isnan(seg[i]):
            i += 1
            continue
        j = i
        while j < len(seg) and seg[j] == seg[i]:
            j += 1
        if (j - i) * HOP >= 0.06:
            notes.append({"t": round(i * HOP, 3), "d": round((j - i) * HOP, 3), "midi": int(seg[i])})
        i = j
    return notes


def fold(x):
    """Diferenca em semitons ignorando oitava: [-6, 6)."""
    return (np.asarray(x) + 6) % 12 - 6


# -------------------------------------------------------------- tom e andamento

_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def detect_key(nt: np.ndarray) -> dict:
    v = nt[~np.isnan(nt)].astype(int) % 12
    hist = np.bincount(v, minlength=12).astype(float)
    if hist.sum() == 0:
        return {"name": "C maior", "tonic": 0, "mode": "major", "scale": [0, 2, 4, 5, 7, 9, 11]}
    best = (-2, 0, "major")
    for t in range(12):
        for mode, prof in (("major", _MAJ), ("minor", _MIN)):
            c = np.corrcoef(np.roll(prof, t), hist)[0, 1]
            if c > best[0]:
                best = (c, t, mode)
    _, t, mode = best
    steps = [0, 2, 4, 5, 7, 9, 11] if mode == "major" else [0, 2, 3, 5, 7, 8, 10]
    return {"name": f"{NOTE_NAMES[t]} {'maior' if mode == 'major' else 'menor'}", "tonic": int(t),
            "mode": mode, "scale": sorted((t + s) % 12 for s in steps)}


def detect_bpm(y_mono: np.ndarray) -> float:
    y = signal.resample_poly(y_mono, 1, 4)
    sr = SR // 4
    _, _, Z = signal.stft(y, sr, nperseg=512, noverlap=512 - 128)
    S = np.log1p(50 * np.abs(Z))
    flux = np.maximum(np.diff(S, axis=1), 0).sum(0)
    flux = flux - signal.medfilt(flux, 31)
    flux = np.maximum(flux, 0)
    fps = sr / 128
    ac = signal.correlate(flux, flux, mode="full")[len(flux) - 1:]
    best, best_s = 120.0, -1
    for bpm in np.arange(60, 180.5, 0.5):
        lag = 60 / bpm * fps
        s = sum(np.interp(lag * k, np.arange(len(ac)), ac) / k for k in (1, 2, 4))
        s *= math.exp(-0.5 * (math.log2(bpm / 110) / 0.9) ** 2)
        if s > best_s:
            best, best_s = float(bpm), s
    return round(best, 1)


# --------------------------------------------------------------- transcricao

_whisper = None


def whisper_model():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8",
                                cpu_threads=max(1, (os.cpu_count() or 2)))
    return _whisper


def unload_models():
    """Tira o Whisper da memoria (usado ao sair do passo de gravação)."""
    global _whisper
    _whisper = None
    gc.collect()


def _to16k(y: np.ndarray) -> np.ndarray:
    return signal.resample_poly(y, 160, 441).astype(np.float32)


def transcribe(y_mono: np.ndarray, language: str | None = None, beam: int = 5):
    """-> (palavras [{w, s, e, seg}], idioma)."""
    model = whisper_model()
    segs, info = model.transcribe(_to16k(y_mono), language=language, word_timestamps=True,
                                  vad_filter=False, condition_on_previous_text=False,
                                  beam_size=beam, temperature=0.0)
    words = []
    for si, s in enumerate(segs):
        if s.no_speech_prob > 0.85 and s.avg_logprob < -1.0:
            continue
        for w in (s.words or []):
            t = w.word.strip()
            if t:
                words.append({"w": t, "s": float(w.start), "e": float(w.end), "seg": si})
    return words, info.language


def norm_word(w: str) -> str:
    w = unicodedata.normalize("NFKD", w.lower())
    w = "".join(c for c in w if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", w)


def split_text(text: str) -> list[str]:
    return [t for t in text.split() if norm_word(t)]


# ------------------------------------------------------- analise da musica

def analyze_vocals(voc: np.ndarray, progress=lambda p, m: None) -> dict:
    """Recebe o stem de voz [n,2]; devolve frases, melodia, tom, idioma."""
    vm = voc.mean(1)
    dur = len(vm) / SR
    progress(0.0, "Extraindo a melodia da voz")
    f0 = pitch_track(vm)
    act = activity(vm)
    n = min(len(f0), len(act))
    f0, act = f0[:n], act[:n]
    f0[~act] = 0
    nt = note_track(f0)
    key = detect_key(nt)

    # regioes com voz -> transcreve cada uma (evita alucinacao no silencio)
    regions = []
    for a, b in _runs(act):
        if regions and a * HOP - regions[-1][1] < 1.0:
            regions[-1][1] = b * HOP
        else:
            regions.append([a * HOP, b * HOP])
    regions = [(max(0, a - 0.25), min(dur, b + 0.25)) for a, b in regions if b - a > 0.3]
    total = sum(b - a for a, b in regions) or 1
    words, lang, done, seg_base = [], None, 0.0, 0
    order = sorted(range(len(regions)), key=lambda i: regions[i][0])
    if regions:
        longest = max(range(len(regions)), key=lambda i: regions[i][1] - regions[i][0])
        order = [longest] + [i for i in order if i != longest]
    for i in order:
        a, b = regions[i]
        ws, lg = transcribe(vm[int(a * SR):int(b * SR)], language=lang)
        lang = lang or lg
        for w in ws:
            words.append({"w": w["w"], "s": w["s"] + a, "e": min(w["e"] + a, b), "seg": seg_base + w["seg"]})
        seg_base += 1000
        done += b - a
        progress(done / total, f"Transcrevendo a letra ({int(100 * done / total)}%)")
    words.sort(key=lambda w: w["s"])

    # agrupa palavras em frases: corta onde a voz para
    groups, cur = [], []
    for w in words:
        if cur:
            gap = w["s"] - cur[-1]["e"]
            length = w["e"] - cur[0]["s"]
            # corta onde a voz para; e tambem na virada de verso mesmo sem respiro
            # (dois vocais emendados sao gravados separados e sobrepostos no mix)
            new_line = w["seg"] != cur[-1]["seg"]
            punct = cur[-1]["w"][-1:] in ".?!;,"
            if gap > 0.45 or (new_line and (gap > 0.12 or length > 2.5)) or \
               (punct and length > 5) or (length > 7 and gap > 0.1) or length > 9:
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)

    phrases = []
    for gi, g in enumerate(groups):
        prev_end = phrases[-1]["end"] if phrases else 0.0
        next_start = groups[gi + 1][0]["s"] if gi + 1 < len(groups) else dur
        s, e = g[0]["s"], g[-1]["e"]
        k = int(s / HOP)
        while k > 0 and k < n and act[k - 1] and s > prev_end + 0.03 and g[0]["s"] - s < 0.35:
            k -= 1
            s = k * HOP
        # o Whisper costuma marcar a 1a palavra cedo demais: avanca ate a voz comecar
        while k < n - 1 and not act[k] and s < g[0]["e"] - 0.05:
            k += 1
            s = k * HOP
        g[0]["s"] = max(g[0]["s"], s)
        k = int(e / HOP)
        while k < n and act[k] and e < next_start - 0.06 and e - g[-1]["e"] < 3.0:
            k += 1
            e = k * HOP
        while k > 1 and k <= n and not act[k - 1] and e > g[-1]["s"] + 0.15:
            k -= 1
            e = k * HOP
        phrases.append({"start": round(max(s, 0), 3), "end": round(min(e, dur), 3),
                        "text": " ".join(w["w"] for w in g), "kind": "lyric",
                        "words": [{"w": w["w"], "s": round(w["s"], 3), "e": round(w["e"], 3)} for w in g]})

    # o Whisper inventa texto em cima de ruido ("Thank you for watching"):
    # descarta "frases" onde quase nao ha voz com nota
    phrases = [p for p in phrases
               if np.mean(f0[int(p["start"] / HOP):int(p["end"] / HOP) + 1] > 0) >= 0.15]

    # trechos cantados sem letra reconhecida (oohs, ad-libs)
    for a, b in _runs(act):
        s, e = a * HOP, b * HOP
        if e - s < 0.7:
            continue
        covered = sum(max(0, min(e, p["end"]) - max(s, p["start"])) for p in phrases)
        voiced = np.mean(f0[a:b] > 0)
        if covered < 0.3 * (e - s) and voiced > 0.5:
            phrases.append({"start": round(s, 3), "end": round(e, 3), "text": "", "kind": "vocalize", "words": []})
    phrases.sort(key=lambda p: p["start"])
    for i, p in enumerate(phrases):
        p["id"] = f"p{i + 1:03d}"
        p["notes"] = notes_from_track(nt, int(p["start"] / HOP), int(p["end"] / HOP))

    peaks = np.abs(vm[: len(vm) // 1500 * 1500].reshape(1500, -1)).max(1) if len(vm) >= 1500 else np.abs(vm)
    asr = [{"w": w["w"], "s": round(w["s"], 3), "e": round(w["e"], 3)} for w in words]
    return {"duration": round(dur, 3), "language": lang or "en", "key": key, "phrases": phrases, "asr_words": asr,
            "f0": f0, "peaks": [round(float(x), 3) for x in peaks]}


def _similar(x: str, y: str) -> bool:
    if x == y:
        return True
    if len(x) < 3 or len(y) < 3 or x[0] != y[0]:
        return False
    from difflib import SequenceMatcher
    return SequenceMatcher(None, x, y).ratio() >= 0.72


def _lcs_pairs(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """Maior alinhamento em ordem entre duas listas de palavras (tolerante a erro)."""
    n, m = len(a), len(b)
    eq = [[_similar(x, y) for y in b] for x in a]
    dp = np.zeros((n + 1, m + 1), np.int32)
    for i in range(n - 1, -1, -1):
        row, nxt, e = dp[i], dp[i + 1], eq[i]
        for j in range(m - 1, -1, -1):
            row[j] = nxt[j + 1] + 1 if e[j] else max(nxt[j], row[j + 1])
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        if eq[i][j]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1, j] >= dp[i, j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def phrases_from_lyrics(text: str, asr_words: list[dict], vm: np.ndarray, f0: np.ndarray) -> tuple[list[dict], dict]:
    """Refaz as frases a partir da letra colada: uma frase por linha.

    O tempo vem das palavras que o Whisper ouviu; as que ele errou ou pulou sao
    encaixadas entre as vizinhas. Linhas que nao aparecem no audio sao ignoradas.
    """
    lines = []
    for raw in text.splitlines():
        line = re.sub(r"\[[^\]]*\]", " ", raw)                      # [Refrao], [Verse 1]
        line = re.sub(r"\(?\b(?:x\s?\d+|\d+\s?x)\b\)?", " ", line, flags=re.I)   # (x2)
        toks = split_text(line.replace("(", " ").replace(")", " "))
        if toks:
            lines.append(toks)
    flat = [(li, t) for li, toks in enumerate(lines) for t in toks]
    if not flat or not asr_words:
        return [], {"lines": len(lines), "used": 0, "skipped": len(lines), "matched": 0.0}
    pairs = _lcs_pairs([norm_word(t) for _, t in flat], [norm_word(w["w"]) for w in asr_words])
    N = len(flat)
    ts, te = [None] * N, [None] * N
    for i, j in pairs:
        ts[i], te[i] = asr_words[j]["s"], asr_words[j]["e"]
    anchored = {flat[i][0] for i, _ in pairs}                           # linhas com pelo menos 1 palavra ouvida

    # encaixa as palavras sem tempo entre as ancoras vizinhas
    i = 0
    while i < N:
        if ts[i] is not None:
            i += 1
            continue
        j = i
        while j < N and ts[j] is None:
            j += 1
        left = te[i - 1] if i > 0 else None
        right = ts[j] if j < N else None
        cnt = j - i
        if left is not None and right is not None and (right - left) / cnt <= 0.8:
            step = max(right - left, 0.0) / cnt                         # cabe certinho no buraco
            for k in range(cnt):
                ts[i + k], te[i + k] = left + k * step, left + (k + 1) * step
        else:
            t, k = left, i                                              # gruda na ancora da mesma linha
            while t is not None and k < j and flat[k][0] == flat[i - 1][0]:
                ts[k], te[k] = t, t + 0.32
                t += 0.32
                k += 1
            t, k = right, j - 1
            while t is not None and k >= i and ts[k] is None and flat[k][0] == flat[j][0]:
                ts[k], te[k] = t - 0.32, t
                t -= 0.32
                k -= 1
        i = j

    act = activity(vm)
    n, dur = len(act), len(vm) / SR
    out, idx = [], 0
    for li, toks in enumerate(lines):
        rng = range(idx, idx + len(toks))
        idx += len(toks)
        placed = [k for k in rng if ts[k] is not None]
        if li not in anchored or not placed:
            continue
        s, e = ts[placed[0]], te[placed[-1]]
        words = []
        for k in rng:                                                   # pontas da linha sem tempo: encosta
            if ts[k] is None:
                ts[k], te[k] = (s, s) if k < placed[0] else (e, e)
            words.append({"w": flat[k][1], "s": round(max(ts[k], 0), 3), "e": round(max(te[k], ts[k]), 3)})
        out.append({"start": max(s, 0.0), "end": min(max(e, s + 0.2), dur), "text": " ".join(toks),
                    "kind": "lyric", "words": words})
    out.sort(key=lambda p: p["start"])
    for a, b in zip(out, out[1:]):                                      # sem sobreposicao entre linhas
        if a["end"] > b["start"]:
            a["end"] = max(b["start"], a["start"] + 0.2)
            b["start"] = max(b["start"], a["end"])
    for k, p in enumerate(out):                                         # encosta as pontas onde a voz comeca/para
        prev_end = out[k - 1]["end"] if k else 0.0
        next_start = out[k + 1]["start"] if k + 1 < len(out) else dur
        f = int(p["start"] / HOP)
        while 0 < f < n and act[f - 1] and p["start"] > prev_end + 0.03 and p["words"][0]["s"] - p["start"] < 0.35:
            f -= 1
            p["start"] = f * HOP
        while f < n - 1 and not act[f] and p["start"] < p["words"][0]["e"] - 0.05:
            f += 1
            p["start"] = f * HOP
        last = p["end"]
        f = int(p["end"] / HOP)
        while f < n and act[f] and p["end"] < next_start - 0.06 and p["end"] - last < 3.0:
            f += 1
            p["end"] = f * HOP
        p["start"], p["end"] = round(p["start"], 3), round(max(p["end"], p["start"] + 0.2), 3)
        for w in p["words"]:
            w["s"] = min(max(w["s"], p["start"]), p["end"])
            w["e"] = min(max(w["e"], w["s"]), p["end"])
    out = [p for p in out if np.mean(f0[int(p["start"] / HOP):int(p["end"] / HOP) + 1] > 0) >= 0.15]
    stats = {"lines": len(lines), "used": len(out), "skipped": len(lines) - len(out),
             "matched": round(len(pairs) / N, 2)}
    return out, stats


def detect_fx(voc: np.ndarray, f0: np.ndarray, bpm: float) -> dict:
    """Estima, a partir da voz isolada, os efeitos usados. Heuristico!"""
    vm = voc.mean(1)
    rms = frame_rms(vm)
    n = min(len(rms), len(f0))
    rms, f0 = rms[:n], f0[:n]
    d = db(rms)
    voiced = f0 > 0
    found, notes = {}, []

    # --- autotune: quao "cravada" no semitom a voz esta
    m = hz_to_midi(f0)
    devs, flats = [], []
    for a, b in _runs(voiced):
        if b - a < 15:
            continue
        seg = m[a:b]
        smooth = signal.medfilt(seg, 9)
        stable = np.abs(seg - smooth) < 0.3
        stable[:4] = stable[-4:] = False
        if stable.sum() > 5:
            devs.extend(np.abs(seg[stable] - np.round(seg[stable])) * 100)
        for i in range(4, b - a - 14, 10):
            w = seg[i:i + 10]
            if np.ptp(np.round(w)) == 0:
                flats.append(np.std(w) * 100)
    mad = float(np.median(devs)) if devs else 25.0
    flat = float(np.median(flats)) if flats else 20.0
    at = float(np.clip((24 - mad) / 16, 0, 1) * 0.6 + np.clip((16 - flat) / 12, 0, 1) * 0.4)
    found["autotune"] = {"valor": round(at, 2), "medida": f"desvio medio {mad:.0f} cents, oscilacao {flat:.0f} cents"}
    notes.append(("Autotune", "forte (voz cravada na nota)" if at > 0.7 else "moderado" if at > 0.4 else "leve/natural"))

    # --- reverb e delay: o que sobra depois que a voz para
    tails = []
    L = int(1.6 / HOP)
    for a, b in _runs(voiced):
        if b - a < 25 or b + L >= n:
            continue
        if voiced[b + 3:b + L].mean() > 0.05:
            continue
        lvl = d[b - 8:b].max()
        if lvl < np.percentile(d[voiced], 40):
            continue
        tails.append(d[b:b + L] - lvl)
    rt60, delay_ms, delay_amt = 0.5, 0, 0.0
    if len(tails) >= 3:
        tail = np.median(np.array(tails), axis=0)
        t = np.arange(L) * HOP
        sel = (tail < -5) & (tail > -28) & (t < 1.3)
        first = np.argmax(tail < -28) if (tail < -28).any() else L
        sel &= np.arange(L) < first
        if sel.sum() >= 5:
            slope = np.polyfit(t[sel], tail[sel], 1)[0]
            if slope < -5:
                rt60 = float(np.clip(-60 / slope, 0.15, 4.0))
        # eco: ressalto no decaimento
        lin = 10 ** (tail / 20)
        base = signal.medfilt(lin, 21)
        bump = lin - base
        lo, hi = int(0.12 / HOP), int(0.8 / HOP)
        k = lo + int(np.argmax(bump[lo:hi]))
        if bump[k] > 0.04 and bump[k] > 0.35 * base[k]:
            delay_ms = int(k * HOP * 1000)
            delay_amt = float(np.clip(bump[k] * 3, 0.1, 0.5))
    rev = float(np.clip((rt60 - 0.25) / 1.6, 0.05, 1) * 0.55)
    found["reverb"] = {"valor": round(rev, 2), "medida": f"cauda ~{rt60:.1f}s (RT60 estimado em {len(tails)} finais de frase)"}
    notes.append(("Reverb", f"{'longo' if rt60 > 1.4 else 'médio' if rt60 > 0.7 else 'curto'} (~{rt60:.1f}s)"))
    beat = 60000 / bpm
    if delay_ms:
        options = [beat / 4, beat / 2, beat * 0.75, beat, beat / 3]
        snapped = min(options, key=lambda o: abs(o - delay_ms))
        if abs(snapped - delay_ms) < 45:
            delay_ms = int(snapped)
        notes.append(("Delay/eco", f"detectado ~{delay_ms} ms"))
    else:
        notes.append(("Delay/eco", "não detectado com clareza"))
    found["delay"] = {"valor": round(delay_amt, 2), "medida": f"{delay_ms} ms" if delay_ms else "sem eco claro"}

    # --- compressao: faixa dinamica das partes cantadas
    rng = float(np.percentile(d[voiced], 95) - np.percentile(d[voiced], 20)) if voiced.sum() > 50 else 18.0
    comp = float(np.clip((22 - rng) / 13, 0.15, 1))
    found["compressao"] = {"valor": round(comp, 2), "medida": f"faixa dinamica {rng:.0f} dB"}
    notes.append(("Compressão", "pesada" if comp > 0.7 else "média" if comp > 0.4 else "leve"))

    # --- largura estereo: dobra / chorus
    act = np.repeat(voiced, int(SR * HOP))[: len(voc)]
    vv = voc[: len(act)][act]
    width = 0.0
    if len(vv) > SR:
        mid, side = (vv[:, 0] + vv[:, 1]) / 2, (vv[:, 0] - vv[:, 1]) / 2
        width = float(np.sqrt(np.mean(side ** 2)) / (np.sqrt(np.mean(mid ** 2)) + 1e-9))
    dbl = float(np.clip((width - 0.12) / 0.45, 0, 0.8))
    found["dobra"] = {"valor": round(dbl, 2), "medida": f"lateral/centro = {width:.2f}"}
    notes.append(("Dobra/estéreo", "voz dobrada/aberta" if dbl > 0.35 else "um pouco aberta" if dbl > 0.1 else "voz centralizada"))

    # --- brilho
    air = 3.0
    if len(vv) > SR:
        f, pxx = signal.welch(vv.mean(1), SR, nperseg=4096)
        hi = 10 * np.log10(pxx[(f > 8000) & (f < 15000)].mean() + 1e-12)
        md = 10 * np.log10(pxx[(f > 1000) & (f < 4000)].mean() + 1e-12)
        air = float(np.clip((hi - md + 30) / 4, 0, 6))
        found["brilho"] = {"valor": round(air, 1), "medida": f"agudos {hi - md:+.0f} dB em relacao aos medios"}
        notes.append(("Brilho (agudos)", "bem brilhante" if air > 4 else "moderado" if air > 2 else "suave"))

    preset = {
        "mode": "melody",                 # melody = segue a melodia original | scale = so a escala
        "autotune": round(max(at, 0.5), 2),
        "retune_ms": int(round(np.interp(at, [0, 0.5, 1], [90, 45, 12]))),
        "comp": round(comp, 2),
        "presence_db": 2.0,
        "air_db": round(air, 1),
        "reverb": round(rev, 2),
        "reverb_size": round(float(np.clip(rt60 / 2.5, 0.15, 0.9)), 2),
        "delay": round(delay_amt, 2),
        "delay_ms": int(delay_ms or round(beat / 2)),
        "doubler": round(dbl, 2),
        "vocal_db": 0.0,
        "inst_db": 0.0,
    }
    return {"detected": found, "summary": [{"fx": a, "txt": b} for a, b in notes], "preset": preset}


# ------------------------------------------------------- avaliar uma gravacao

def estimate_lag(take: np.ndarray, ref: np.ndarray, max_lag: float = 0.4) -> tuple[float, float]:
    """Quanto a gravação esta atrasada (+) em relacao a voz original."""
    hop = 0.005

    def env(x):
        r = frame_rms(x, hop=hop, win=0.02)
        e = np.log1p(100 * r / (np.percentile(r, 99) + 1e-7))
        return e - e.mean()

    a, b = env(take), env(ref)
    n = min(len(a), len(b))
    if n < 40:
        return 0.0, 0.0
    a, b = a[:n], b[:n]
    K = int(max_lag / hop)
    c = signal.correlate(a, b, mode="full")
    mid = n - 1
    win = c[mid - K: mid + K + 1] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    k = int(np.argmax(win))
    return (k - K) * hop, float(win[k])


def match_words(expected: list[str], got: list[str]) -> list[bool]:
    """Alinha as palavras esperadas com as ouvidas (tolerante a erro)."""
    from difflib import SequenceMatcher
    E, G = [norm_word(w) for w in expected], [norm_word(w) for w in got if norm_word(w)]

    def sim(x, y):
        return x == y or (len(x) > 2 and SequenceMatcher(None, x, y).ratio() >= 0.7)

    n, m = len(E), len(G)
    dp = np.zeros((n + 1, m + 1), int)
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i, j] = dp[i + 1, j + 1] + 1 if sim(E[i], G[j]) else max(dp[i + 1, j], dp[i, j + 1])
    ok, i, j = [False] * n, 0, 0
    while i < n and j < m:
        if sim(E[i], G[j]):
            ok[i] = True
            i += 1
            j += 1
        elif dp[i + 1, j] >= dp[i, j + 1]:
            i += 1
        else:
            j += 1
    return ok


def evaluate_take(take: np.ndarray, t0: float, phrase: dict, ref_vm: np.ndarray, ref_f0: np.ndarray,
                  language: str, check_lyrics: bool = True) -> dict:
    """take: mono, amostra 0 = instante t0 da música. Devolve nota + motivos."""
    ps, pe = phrase["start"], phrase["end"]
    reasons, warns = [], []

    # janela da frase dentro da gravacao
    wa = max(0, int((ps - 0.5 - t0) * SR))
    wb = min(len(take), int((pe + 0.6 - t0) * SR))
    seg = take[wa:wb]
    ra = int((t0 * SR) + wa)
    ref = ref_vm[ra: ra + len(seg)]
    seg = seg[: len(ref)]
    if len(seg) < SR * 0.3:
        return {"verdict": "redo", "score": 0, "reasons": ["Gravação curta demais ou vazia."], "warnings": [],
                "lag_ms": 0, "words": [], "pitch": {}}

    # 1) tecnica
    peak = float(np.abs(seg).max())
    clipped = int((np.abs(seg) > 0.985).sum())
    r = db(frame_rms(seg))
    loud, floor = float(np.percentile(r, 90)), float(np.percentile(r, 10))
    if loud < -48:
        return {"verdict": "redo", "score": 0, "lag_ms": 0, "words": [], "pitch": {}, "warnings": [],
                "reasons": ["Não ouvi sua voz. Confira o microfone e a permissão do navegador."]}
    if clipped > 40:
        reasons.append("O áudio estourou (clipou). Afaste-se do microfone ou baixe o ganho de entrada.")
    elif clipped > 5:
        warns.append("Alguns picos estouraram de leve.")
    if loud < -36:
        warns.append("Gravação bem baixa; chegue mais perto do microfone.")
    if loud - floor < 14:
        warns.append("Muito ruído de fundo (ou som vazando do alto-falante). Use fone de ouvido.")

    # 2) alinhamento no tempo
    lag, conf = estimate_lag(seg, ref)
    if conf < 0.3:
        lag = 0.0
    sh = int(lag * SR)
    al = np.roll(seg, -sh)
    if sh > 0:
        al[-sh:] = 0
    elif sh < 0:
        al[:-sh] = 0
    win_t0 = t0 + wa / SR      # instante da musica na amostra 0 de `al`

    # 3) cobertura: cantou a frase toda?
    act_t = activity(al, rel_db=-30)
    f0_t = pitch_track(al)
    k0 = int(win_t0 / HOP)
    f0_r = ref_f0[k0: k0 + len(f0_t)]
    f0_t = f0_t[: len(f0_r)]
    act_t = act_t[: len(f0_r)]
    a_i, b_i = int((ps - win_t0) / HOP), int((pe - win_t0) / HOP)
    ref_voiced = f0_r > 0
    need = ref_voiced[a_i:b_i].sum()
    have = (ref_voiced[a_i:b_i] & (act_t[a_i:b_i])).sum()
    coverage = float(have / need) if need > 10 else 1.0

    # 4) afinacao (ignorando oitava)
    mt, mr = hz_to_midi(f0_t), note_track(f0_r)
    both = ~np.isnan(mt) & ~np.isnan(mr)
    err = np.full(len(mt), np.nan)
    err[both] = fold(mt[both] - mr[both])
    e = err[a_i:b_i]
    e = e[~np.isnan(e)]
    pitch_ok = float(np.mean(np.abs(e) <= 1.0)) if len(e) > 10 else None
    pitch_off = float(np.median(e)) if len(e) > 10 else 0.0

    # 5) letra
    words_out, lyric_score, heard = [], None, ""
    exp = [w["w"] for w in phrase.get("words", [])] or split_text(phrase.get("text", ""))
    exp_times = phrase.get("words") if phrase.get("words") and len(phrase["words"]) == len(exp) else None
    if exp and check_lyrics:
        got, _ = transcribe(al, language=language, beam=3)
        heard = " ".join(w["w"] for w in got)
        ok = match_words(exp, [w["w"] for w in got])
        lyric_score = float(np.mean(ok))
    else:
        ok = [True] * len(exp)
    for i, w in enumerate(exp):
        item = {"w": w, "ok": bool(ok[i]), "sung": True, "pitch": None}
        if exp_times:
            x, y = int((exp_times[i]["s"] - win_t0) / HOP), int((exp_times[i]["e"] - win_t0) / HOP) + 1
            x, y = max(x, 0), min(y, len(err))
            if y > x:
                item["sung"] = bool(act_t[x:y].mean() > 0.3)
                we = err[x:y]
                we = we[~np.isnan(we)]
                if len(we) >= 4:
                    item["pitch"] = round(float(np.median(we)), 2)
        words_out.append(item)

    # veredito (em linguagem simples, com o que fazer)
    def q(ws):
        return "\"" + " ".join(ws[:6]) + "\""

    missing = [w["w"] for w in words_out if not w["sung"]]
    wrong = [w["w"] for w in words_out if w["sung"] and not w["ok"]]
    low = [w["w"] for w in words_out if w["pitch"] is not None and w["pitch"] < -1.5]
    high = [w["w"] for w in words_out if w["pitch"] is not None and w["pitch"] > 1.5]
    tips, auto_rescue = [], False
    if coverage < 0.55:
        reasons.append("Faltou cantar um pedaço da frase" + (f": {q(missing)}." if missing else "."))
        tips.append("Ouça a frase original mais uma vez e acompanhe as palavras acendendo na tela.")
    elif coverage < 0.8:
        warns.append("Um trechinho ficou sem voz" + (f": {q(missing)}." if missing else "."))
    if lyric_score is not None:
        if lyric_score < 0.5:
            reasons.append("Não consegui entender boa parte das palavras" + (f", principalmente {q(wrong)}." if wrong else "."))
            tips.append("Cante um pouco mais perto do microfone e pronuncie com calma. Se a letra na tela estiver errada, corrija o texto da frase.")
        elif lyric_score < 0.8 and wrong:
            warns.append(f"Estas palavras não ficaram muito claras: {q(wrong)}.")
    if pitch_ok is not None:
        where = []
        if low:
            where.append(f"mais grave (voz mais grossa) do que a música em {q(low)}")
        if high:
            where.append(f"mais agudo (voz mais fina) do que a música em {q(high)}")
        if pitch_ok < 0.45:
            auto_rescue = True
            warns.append("A melodia saiu diferente da música" + (": você cantou " + " e ".join(where) if where else "")
                         + ". Já puxei sua voz para as notas certas com autotune forte; ouça para ver se gostou.")
            tips.append("Se quiser tentar de novo sem depender do autotune: ouça a frase original e siga a bolinha na tela, "
                        "ela mostra se é para subir (voz mais fina) ou descer (voz mais grossa).")
        elif pitch_ok < 0.7:
            warns.append("Algumas notas saíram fora" + (": " + " e ".join(where) if where else "") + ". O autotune ja corrigiu; ouça para ver se ficou natural.")
    if abs(lag) > 0.25:
        warns.append(f"Você entrou um pouco {'atrasado' if lag > 0 else 'adiantado'}. Já encaixei no tempo certo.")

    parts = [coverage]
    if lyric_score is not None:
        parts.append(lyric_score)
    if pitch_ok is not None:
        parts.append(pitch_ok)
    score = int(round(100 * float(np.mean(parts))))
    verdict = "redo" if reasons else "warn" if warns else "ok"

    step = 2
    curve_t = np.where(np.isnan(mt), None, np.round(mt, 2)).tolist()[::step]
    curve_r = np.where(np.isnan(mr), None, mr).tolist()[::step]
    # traz a curva cantada para a oitava da referencia, para o grafico
    shift = 0.0
    if both.any():
        shift = float(12 * np.round(np.median(mt[both] - mr[both]) / 12))
        curve_t = [None if v is None else round(v - shift, 2) for v in curve_t]
    return {"verdict": verdict, "score": score, "reasons": reasons, "warnings": warns,
            "lag_ms": int(round(lag * 1000)), "lag_conf": round(conf, 2), "heard": heard,
            "coverage": round(coverage, 2), "lyric": None if lyric_score is None else round(lyric_score, 2),
            "pitch_ok": None if pitch_ok is None else round(pitch_ok, 2), "peak": round(peak, 3),
            "words": words_out, "tips": tips, "auto_rescue": auto_rescue,
            "pitch": {"t0": round(win_t0 - ps, 3), "step": HOP * step, "sung": curve_t, "ref": curve_r,
                      "octave": int(shift / 12)}}


# ------------------------------------------------------- processar a gravacao

def autotune(y: np.ndarray, t_song: float, ref_notes: np.ndarray, scale: list[int],
             strength: float, retune_ms: float, mode: str, max_jump: float = 3.5) -> np.ndarray:
    """Afinacao por PSOLA (Praat). t_song = instante da música na amostra 0."""
    if strength <= 0.01 or len(y) < SR * 0.15:
        return y
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(y.astype(np.float64), SR)
    manip = call(snd, "To Manipulation", 0.01, 75, 900)
    tier = call(manip, "Extract pitch tier")
    npts = int(call(tier, "Get number of points"))
    if npts < 3:
        return y
    ts = np.array([call(tier, "Get time from index", i + 1) for i in range(npts)])
    hz = np.array([call(tier, "Get value at index", i + 1) for i in range(npts)])
    m = hz_to_midi(hz)
    scale_set = set(scale)

    def snap_scale(v):
        c = [x for x in range(int(v) - 2, int(v) + 4) if x % 12 in scale_set]
        return min(c, key=lambda x: abs(x - v)) if c else round(v)

    tgt = np.empty(npts)
    offs = [int(round(o / HOP)) for o in (-0.12, -0.09, -0.06, -0.03, 0, 0.03, 0.06, 0.09, 0.12)]
    for i in range(npts):
        target = None
        if mode == "melody":
            k = int(round((t_song + ts[i]) / HOP))
            best = None
            for o in offs:
                j = k + o
                if 0 <= j < len(ref_notes) and not np.isnan(ref_notes[j]):
                    cand = ref_notes[j] + 12 * np.round((m[i] - ref_notes[j]) / 12)
                    cost = abs(cand - m[i]) + abs(o) * 0.02
                    if best is None or cost < best[0]:
                        best = (cost, cand)
            if best and abs(best[1] - m[i]) <= max_jump:
                target = best[1]
        tgt[i] = target if target is not None else snap_scale(m[i])
    corr = tgt - m
    # velocidade de correcao: suaviza a correcao dentro de cada trecho continuo
    out = np.empty(npts)
    tau = max(retune_ms, 1) / 1000
    prev = None
    for i in range(npts):
        if prev is None or ts[i] - ts[i - 1] > 0.05:
            sm = corr[i]
        else:
            a = 1 - math.exp(-(ts[i] - ts[i - 1]) / tau)
            sm = prev + a * (corr[i] - prev)
        prev = sm
        out[i] = m[i] + strength * sm
    call(tier, "Remove points between", 0, snd.duration)
    for t, v in zip(ts, midi_to_hz(out)):
        call(tier, "Add point", float(t), float(v))
    call([tier, manip], "Replace pitch tier")
    res = call(manip, "Get resynthesis (overlap-add)")
    o = res.values[0].astype(np.float32)
    if len(o) < len(y):
        o = np.pad(o, (0, len(y) - len(o)))
    return o[: len(y)]


def apply_fx(dry: np.ndarray, fx: dict, tail: float = 2.5) -> np.ndarray:
    """Voz mono seca -> estereo com a cadeia de efeitos (+ cauda)."""
    from pedalboard import (Compressor, Delay, HighpassFilter, HighShelfFilter, LowpassFilter,
                            NoiseGate, PeakFilter, Pedalboard, PitchShift, Reverb)
    comp = float(fx.get("comp", 0.5))
    chain = Pedalboard([
        HighpassFilter(90),
        NoiseGate(threshold_db=-52, ratio=2.0, attack_ms=2, release_ms=120),
        Compressor(threshold_db=-16 - 12 * comp, ratio=2 + 6 * comp, attack_ms=6, release_ms=140),
        PeakFilter(cutoff_frequency_hz=3200, gain_db=float(fx.get("presence_db", 2)), q=0.9),
        HighShelfFilter(cutoff_frequency_hz=9000, gain_db=float(fx.get("air_db", 3)), q=0.7),
    ])
    x = np.concatenate([dry, np.zeros(int(tail * SR), np.float32)]).astype(np.float32)
    v = chain(x[None, :], SR, reset=True)[0]
    out = np.stack([v, v])

    dbl = float(fx.get("doubler", 0))
    if dbl > 0.02:
        for ch, (cents, ms) in enumerate(((12, 14), (-12, 23))):
            s = Pedalboard([PitchShift(semitones=cents / 100)])(v[None, :], SR, reset=True)[0]
            s = np.concatenate([np.zeros(int(ms / 1000 * SR), np.float32), s])[: len(v)]
            out[ch] += s * dbl * 0.7

    dl = float(fx.get("delay", 0))
    if dl > 0.02:
        d = Pedalboard([Delay(delay_seconds=float(fx.get("delay_ms", 300)) / 1000, feedback=0.32, mix=1.0),
                        HighpassFilter(300), LowpassFilter(4500)])(v[None, :], SR, reset=True)[0]
        out += d[None, :] * dl * 0.6

    rv = float(fx.get("reverb", 0))
    if rv > 0.02:
        pre = np.concatenate([np.zeros(int(0.03 * SR), np.float32), v])[: len(v)]
        r = Pedalboard([Reverb(room_size=float(fx.get("reverb_size", 0.5)), damping=0.45, wet_level=1.0,
                               dry_level=0.0, width=1.0), HighpassFilter(180)])(np.stack([pre, pre]), SR, reset=True)
        out += r * rv * 0.55
    return out.astype(np.float32), v


def process_take(take: np.ndarray, t0: float, phrase: dict, ev: dict, ref_vm: np.ndarray,
                 ref_notes: np.ndarray, scale: list[int], fx: dict, opts: dict) -> tuple[np.ndarray, float]:
    """Corta, alinha, afina, aplica efeitos e nivela. -> (estereo, posicao em s na música)."""
    ps, pe = phrase["start"], phrase["end"]
    shift = (ev.get("lag_ms", 0) + float(opts.get("nudge_ms", 0)) * -1) / 1000.0
    # amostra i da gravacao <-> instante t0 + i/SR - shift
    a = int((ps - 0.35 - t0 + shift) * SR)
    b = int((pe + 0.5 - t0 + shift) * SR)
    a, b = max(a, 0), min(b, len(take))
    seg = take[a:b].astype(np.float32).copy()
    seg_t = t0 + a / SR - shift
    if len(seg) < 256:
        return np.zeros((256, 2), np.float32), max(ps, 0)

    # corte: fica so onde tem voz (com folga para respiracao e final)
    act = activity(seg, rel_db=-34)
    idx = np.where(act)[0]
    if len(idx):
        ca = max(0, int((idx[0] * HOP - 0.08) * SR))
        cb = min(len(seg), int((idx[-1] * HOP + 0.2) * SR))
        seg, seg_t = seg[ca:cb], seg_t + ca / SR
    fi, fo = min(int(0.012 * SR), len(seg) // 4), min(int(0.08 * SR), len(seg) // 4)
    if fi:
        seg[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    if fo:
        seg[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)

    strength = float(opts["autotune"]) if opts.get("autotune") is not None else float(fx.get("autotune", 0.7))
    if opts.get("rescue"):      # "so mete autotune": gruda na melodia original
        seg = autotune(seg, seg_t, ref_notes, scale, 1.0, 15, "melody", max_jump=6.0)
    else:
        seg = autotune(seg, seg_t, ref_notes, scale, strength, float(fx.get("retune_ms", 40)), fx.get("mode", "melody"))
    wet, dry = apply_fx(seg, fx)

    # nivela pela voz original daquele trecho
    ra, rb = int(ps * SR), int(pe * SR)
    r_ref = frame_rms(ref_vm[ra:rb])
    r_dry = frame_rms(dry[: len(seg)])
    lr = db(np.sqrt(np.mean(r_ref[r_ref > r_ref.max() * 0.1] ** 2))) if r_ref.size and r_ref.max() > 1e-5 else -20
    ld = db(np.sqrt(np.mean(r_dry[r_dry > r_dry.max() * 0.1] ** 2))) if r_dry.size and r_dry.max() > 1e-6 else -20
    gain = float(np.clip(lr - ld, -18, 36)) + float(fx.get("vocal_db", 0)) + float(opts.get("gain_db", 0))
    wet *= 10 ** (gain / 20)
    return wet.T.copy(), seg_t


def mixdown(inst: np.ndarray, takes: list[tuple[np.ndarray, float]], inst_db: float = 0.0) -> np.ndarray:
    from pedalboard import Limiter, Pedalboard
    mix = inst.astype(np.float32) * 10 ** (inst_db / 20)
    for y, pos in takes:
        a = int(pos * SR)
        if a < 0:
            y, a = y[-a:], 0
        b = min(len(mix), a + len(y))
        if b > a:
            mix[a:b] += y[: b - a]
    out = Pedalboard([Limiter(threshold_db=-1.0, release_ms=120)])(mix.T, SR, reset=True).T
    return np.clip(out, -1, 1)
