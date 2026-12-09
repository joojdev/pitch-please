import numpy as np
import pytest

import engine as E
from conftest import voice

MELODY = [(60, 0.5), (62, 0.5), (64, 0.5)]
PHRASE = {"id": "p001", "start": 1.0, "end": 2.5, "text": "", "words": [], "kind": "vocalize"}


@pytest.fixture(scope="module")
def ref():
    vm = voice(MELODY, start=1.0, total=4.0)
    return vm, E.pitch_track(vm)


def test_resample_keeps_duration():
    y = np.zeros(48000, np.float32)
    assert abs(len(E.resample(y, 48000, E.SR)) - E.SR) <= 1


def test_fold_ignores_octaves():
    assert E.fold(12) == 0 and E.fold(-11) == 1 and E.fold(7) == -5


def test_pitch_track_finds_the_note():
    f0 = E.pitch_track(voice([(69, 1.0)]))
    voiced = f0[f0 > 0]
    assert len(voiced) > 60
    assert abs(np.median(voiced) - 440) < 3


def test_activity_ignores_mic_hiss():
    y = voice([(60, 1.0)], start=1.0, total=3.0) + 0.002 * np.random.default_rng(0).standard_normal(3 * E.SR).astype(np.float32)
    act = E.activity(y)
    on = np.where(act)[0] * E.HOP
    assert 0.9 < on[0] < 1.1 and 1.9 < on[-1] < 2.15


def test_note_track_and_notes(ref):
    nt = E.note_track(ref[1])
    notes = E.notes_from_track(nt, 100, 250)
    assert [n["midi"] for n in notes] == [60, 62, 64]


def test_detect_key_c_major():
    scale = [60, 62, 64, 65, 67, 69, 71, 72, 67, 64, 60, 60, 67]
    nt = np.repeat(np.array(scale, float), 30)
    key = E.detect_key(nt)
    assert key["tonic"] == 0 and key["mode"] == "major"


def test_detect_bpm_click_track():
    y = np.zeros(20 * E.SR, np.float32)
    for k in np.arange(0, 20, 0.5):          # 120 BPM
        a = int(k * E.SR)
        y[a:a + 400] += np.hanning(400) * np.sin(np.arange(400) * 0.3)
    assert E.detect_bpm(y) in (60.0, 120.0)


def test_match_words_tolerates_small_errors():
    ok = E.match_words(["Baby,", "baby", "oh", "yeah"], ["baby", "babe", "yeah"])
    assert ok == [True, True, False, True]
    assert E.norm_word("Coração!") == "coracao"


def test_estimate_lag(ref):
    vm, _ = ref
    late = np.roll(vm, int(0.12 * E.SR))
    lag, conf = E.estimate_lag(late, vm)
    assert abs(lag - 0.12) < 0.02 and conf > 0.8


def test_good_take_is_accepted_and_aligned(ref):
    vm, f0 = ref
    take = voice(MELODY, start=1.1, total=4.0)                    # 100 ms atrasado
    ev = E.evaluate_take(take, 0.0, PHRASE, vm, f0, "en", check_lyrics=False)
    assert ev["verdict"] != "redo"
    assert abs(ev["lag_ms"] - 100) <= 25
    assert ev["pitch_ok"] > 0.8 and ev["coverage"] > 0.8 and not ev["auto_rescue"]


def test_off_key_take_gets_autotune_instead_of_redo(ref):
    vm, f0 = ref
    take = voice([(m + 3, d) for m, d in MELODY], start=1.0, total=4.0)
    ev = E.evaluate_take(take, 0.0, PHRASE, vm, f0, "en", check_lyrics=False)
    assert ev["verdict"] == "warn" and ev["auto_rescue"]
    assert ev["pitch_ok"] < 0.45


def test_silent_and_incomplete_takes_ask_for_redo(ref):
    vm, f0 = ref
    silent = np.zeros(4 * E.SR, np.float32)
    assert E.evaluate_take(silent, 0.0, PHRASE, vm, f0, "en", check_lyrics=False)["verdict"] == "redo"
    half = voice(MELODY[:1], start=1.0, total=4.0)                # cantou so 1/3
    ev = E.evaluate_take(half, 0.0, PHRASE, vm, f0, "en", check_lyrics=False)
    assert ev["verdict"] == "redo" and ev["coverage"] < 0.55


def test_autotune_snaps_to_scale():
    y = voice([(60.4, 1.0)])                                       # 40 cents acima do Do
    out = E.autotune(y, 0.0, np.full(200, np.nan), [0, 2, 4, 5, 7, 9, 11], 1.0, 10, "scale")
    f0 = E.pitch_track(out)
    midi = E.hz_to_midi(f0[f0 > 0])
    assert abs(np.median(midi) - 60) < 0.15


def test_autotune_follows_melody(ref):
    vm, f0 = ref
    y = voice([(61, 0.5), (63, 0.5), (65, 0.5)])                   # 1 semitom acima
    out = E.autotune(y, 1.0, E.note_track(f0), [0, 2, 4, 5, 7, 9, 11], 1.0, 10, "melody")
    got = E.hz_to_midi(E.pitch_track(out))
    assert abs(np.nanmedian(got[5:45]) - 60) < 0.3 and abs(np.nanmedian(got[105:145]) - 64) < 0.3


def test_process_take_places_it_on_the_phrase(ref):
    vm, f0 = ref
    take = voice(MELODY, start=1.1, total=4.0)
    ev = E.evaluate_take(take, 0.0, PHRASE, vm, f0, "en", check_lyrics=False)
    fx = {"mode": "melody", "autotune": 0.8, "retune_ms": 30, "comp": 0.5, "presence_db": 2, "air_db": 3,
          "reverb": 0.2, "reverb_size": 0.4, "delay": 0.1, "delay_ms": 250, "doubler": 0.3, "vocal_db": 0}
    out, pos = E.process_take(take, 0.0, PHRASE, ev, vm, E.note_track(f0), [0, 2, 4, 5, 7, 9, 11], fx,
                              {"gain_db": 0, "autotune": None, "nudge_ms": 0, "rescue": False})
    assert out.ndim == 2 and out.shape[1] == 2 and np.isfinite(out).all()
    assert abs(pos - 1.0) < 0.12                                    # atraso corrigido
    assert len(out) / E.SR > 1.5 + 2.0                              # frase + cauda do reverb
    lvl = E.db(np.sqrt(np.mean(out[int(.2 * E.SR):int(1.4 * E.SR)].mean(1) ** 2)))
    ref_lvl = E.db(np.sqrt(np.mean(vm[int(1.1 * E.SR):int(2.4 * E.SR)] ** 2)))
    assert abs(lvl - ref_lvl) < 6                                   # volume igualado ao original


def test_mixdown_and_mp3():
    inst = np.zeros((2 * E.SR, 2), np.float32)
    take = np.stack([voice([(60, 0.5)])] * 2, axis=1)
    mix = E.mixdown(inst, [(take, 1.0)])
    assert mix.shape == inst.shape and np.abs(mix).max() <= 1.0
    assert np.abs(mix[: int(0.9 * E.SR)]).max() < 1e-3 and np.abs(mix[int(1.1 * E.SR):int(1.4 * E.SR)]).max() > 0.05
    assert len(E.encode_mp3(mix)) > 1000


def test_phrases_from_pasted_lyrics():
    # 3 "versos" cantados, com uma pausa instrumental antes do terceiro
    vm = voice([(60, 0.4)] * 5, start=1.0, total=12.0) + voice([(62, 0.4)] * 5, start=3.0, total=12.0) \
        + voice([(64, 0.4)] * 4, start=8.0, total=12.0)
    f0 = E.pitch_track(vm)
    heard = ["we", "wurk", "hard", "every", "day", "then", "we", "play", "all", "night", "keep", "it", "going", "on"]
    starts = [1.0 + 0.4 * i for i in range(5)] + [3.0 + 0.4 * i for i in range(5)] + [8.0 + 0.4 * i for i in range(4)]
    asr = [{"w": w, "s": s, "e": s + 0.38} for w, s in zip(heard, starts)]
    text = "[Verso 1]\nWe work hard every day\nThen we play all night (x2)\nessa linha nao esta na musica\nKeep it going on"
    out, st = E.phrases_from_lyrics(text, asr, vm, f0)
    assert [p["text"] for p in out] == ["We work hard every day", "Then we play all night", "Keep it going on"]
    assert st["used"] == 3 and st["skipped"] == 1 and st["matched"] > 0.6
    assert [round(p["start"]) for p in out] == [1, 3, 8]
    assert abs(out[0]["end"] - 3.0) < 0.15 and abs(out[1]["end"] - 5.0) < 0.3      # emenda / para onde a voz para
    assert out[0]["words"][1]["w"] == "work" and abs(out[0]["words"][1]["s"] - 1.4) < 0.05   # texto certo, tempo ouvido
    assert all(a["end"] <= b["start"] for a, b in zip(out, out[1:]))


def test_lyrics_that_do_not_match_are_rejected():
    vm = voice([(60, 0.4)] * 5, start=1.0, total=4.0)
    asr = [{"w": w, "s": 1.0 + 0.4 * i, "e": 1.38 + 0.4 * i} for i, w in enumerate(["we", "work", "hard", "every", "day"])]
    out, st = E.phrases_from_lyrics("outra musica completamente\ndiferente desta aqui", asr, vm, E.pitch_track(vm))
    assert out == [] and st["matched"] == 0
