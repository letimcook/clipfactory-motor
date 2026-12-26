"""ClipFactory: selecção de momentos SEM IA externa, pensada para streams IRL/streamers.

Ideia: um clip bom de streamer é um ARCO — preparação → pico → reacção. Encontra-se o pico pelos sinais
(saltos de volume face ao nível local, gritos, risos e aclamação do CED-tiny, palavras de hype, chat,
"most replayed"), e as fronteiras pela fala: começa no início da frase que levou ao pico e acaba quando
a energia volta ao normal, sempre numa fronteira de frase ou silêncio.

Entradas (as mesmas pastas que o Mocdew prepara): transcript.json, signals.json, loudness.json.
Saída: lista de momentos no formato do moments.json do Mocdew (start, end, title, score 0-10, reason,
captions), pronta para `clipper render`.

Uso local:  python seleccao.py <pasta_preparada> [--n 3] [--min 20] [--max 60] [--piso 6.5]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HYPE = re.compile(r"\b(no+ ?way|oh my god|omg|what+|wait|bro+|let'?s go+|holy|insane|crazy|yo+|wtf|dude|look|nah+|"
                  r"run+|go+ go+|oh+|ah+|yes+|chat|speed|crazy|bruh|hell|damn|stop|help|fight|police|security)\b", re.I)
PALAVRAO = re.compile(r"\b(fuck\w*|shit\w*|bitch\w*)\b", re.I)
FIM_FRASE = re.compile(r"[.!?…]$")

# pesos de cada sinal na "energia de momento" (unidades: desvios robustos)
PESOS = {"salto_volume": 1.0, "energia": 0.6, "tom": 0.5, "riso": 1.4, "aclamacao": 1.4, "hype": 0.8,
         "ritmo": 0.25, "movimento": 0.25, "chat": 1.5, "replay": 2.0}


# ------------------------------------------------------------------ utilitários
def _z(a):
    """Desvio robusto (mediana/MAD): um streamer que grita sempre não fica 'sempre em pico'."""
    a = np.asarray(a, float)
    med = np.median(a)
    mad = np.median(np.abs(a - med)) * 1.4826
    return (a - med) / (mad if mad > 1e-6 else (a.std() + 1e-6))


def _suave(a, k):
    k = max(1, int(k))
    return np.convolve(a, np.ones(k) / k, mode="same")


def _mediana_movel(a, k):
    k = max(3, int(k) | 1)
    pad = np.pad(a, k // 2, mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view
    return np.median(sliding_window_view(pad, k), axis=1)


def _ler(p: Path, nome, omissao=None):
    f = p / nome
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else omissao


def palavras(transcript: dict) -> list[dict]:
    ws = [w for s in transcript.get("segments", []) for w in (s.get("words") or [])]
    return [w for w in ws if str(w.get("word", "")).strip()]


def frases(ws: list[dict], pausa=0.6) -> list[dict]:
    """Agrupa palavras em frases: pontuação final OU pausa >= `pausa` s."""
    out, cur = [], []
    for i, w in enumerate(ws):
        cur.append(w)
        prox = ws[i + 1] if i + 1 < len(ws) else None
        if prox is None or FIM_FRASE.search(w["word"].strip()) or prox["start"] - w["end"] >= pausa:
            out.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                        "text": " ".join(x["word"].strip() for x in cur),
                        "pausa_antes": cur[0]["start"] - (out[-1]["end"] if out else cur[0]["start"] - 9)})
            cur = []
    return out


# ------------------------------------------------------------------ curva de energia
def curva(sig: dict, loud: dict, ws: list[dict], extra: dict | None = None):
    """Energia de momento por segundo (eixo: segundos desde sig['start']) e componentes, para o porquê."""
    s = sig["series"]
    n = int(sig["seconds"])
    t0 = float(sig["start"])
    cut = lambda k: np.asarray((s.get(k) or [0] * n)[:n], float)
    db = np.asarray((loud or {}).get("db") or [0] * n, float)[:n]
    if len(db) < n:
        db = np.pad(db, (0, n - len(db)), mode="edge")
    comp = {
        # salto face ao nível dos últimos ~60 s: é o "aconteceu alguma coisa"
        "salto_volume": np.clip(_z(db - _mediana_movel(db, 61)), 0, 6),
        "energia": np.clip(cut("energy_z"), 0, 6),
        "tom": np.clip(cut("pitch_z"), 0, 6),
        "riso": np.clip(_z(cut("laughter")), 0, 8) * (cut("laughter") > 0.15),
        "aclamacao": np.clip(_z(cut("cheer") + cut("applause")), 0, 8) * ((cut("cheer") + cut("applause")) > 0.15),
        "ritmo": np.clip(cut("speech_rate_z"), 0, 4),
        "movimento": np.clip(_z(cut("motion")), 0, 4),
    }
    hype = np.zeros(n)
    for w in ws:
        i = int(w["start"] - t0)
        if 0 <= i < n:
            hype[i] += 1.0 * bool(HYPE.search(w["word"])) + 0.5 * bool(PALAVRAO.search(w["word"]))
            if w["word"].strip().endswith("!") or (w["word"].strip().isupper() and len(w["word"].strip()) > 2):
                hype[i] += 0.5
    comp["hype"] = np.clip(_z(_suave(hype, 4)), 0, 5)
    for k in ("chat", "replay"):                      # opcionais: picos de chat, "most replayed" do YouTube
        if extra and extra.get(k) is not None:
            comp[k] = np.clip(_z(np.asarray(extra[k], float)[:n]), 0, 6)
    total = sum(PESOS[k] * v for k, v in comp.items())
    # música sem fala: aborrecido e risco de direitos de autor -> penaliza
    fala = np.zeros(n)
    for w in ws:
        a, b = int(w["start"] - t0), int(w["end"] - t0) + 1
        fala[max(0, a):max(0, min(n, b))] = 1
    total = total - 1.5 * cut("music") * (1 - _suave(fala, 5))
    return _suave(total, 3), comp, fala


# ------------------------------------------------------------------ arco
def arco(pico: int, e: np.ndarray, fr: list[dict], t0: float, mn: float, mx: float, base: float):
    """Início = início da frase que prepara o pico; fim = quando a energia volta à base, em fronteira de frase."""
    n = len(e)
    tp = t0 + pico
    # fim: primeiro ponto depois do pico em que a energia fica 3 s abaixo da base, + 1,5 s
    fim_i = pico
    abaixo = 0
    for i in range(pico, min(n, pico + int(mx))):
        abaixo = abaixo + 1 if e[i] < base else 0
        fim_i = i
        if abaixo >= 6:                                # só acaba quando a calma dura 6 s
            fim_i = i - 5
            break
    fim = t0 + max(fim_i + 3.0, pico + 10)         # a reacção inteira, mais uma folga
    # se uma frase está a meio no fim, termina-a (se couber)
    for f in fr:
        if f["start"] < fim < f["end"]:
            fim = f["end"] + 0.4
            break
    # início: frase que começa 10-40 s antes do pico; prefere a que vem depois de uma pausa (mudança de assunto)
    cand = [f for f in fr if 10 <= tp - f["start"] <= 40]
    if cand:
        ini = max(cand, key=lambda f: (min(f["pausa_antes"], 2.0), -abs(tp - f["start"] - 20) / 10))["start"] - 0.25
    else:
        antes = [f for f in fr if f["start"] <= tp - 2]
        ini = (antes[-1]["start"] - 0.25) if antes else tp - 8
    # duração: estica a preparação frase a frase, depois o fim; corta o excesso pelo fim e depois pelo início
    # falta duração: alonga a reacção (frase a frase) até 25 s depois do pico, depois a preparação até 45 s antes
    seg = [f for f in fr if f["end"] > fim]
    while fim - ini < mn and seg and seg[0]["end"] - tp <= 35:
        fim = seg.pop(0)["end"] + 0.4
    prev = [f for f in fr if f["start"] < ini - 0.3]
    while fim - ini < mn and prev and tp - prev[-1]["start"] <= 50:
        ini = prev.pop()["start"] - 0.25
    if fim - ini < mn:
        fim = min(t0 + n, ini + mn)
    if fim - ini > mx:
        fim = max(tp + 3, ini + mx)
        if fim - ini > mx:
            ini = fim - mx
        # recorta o fim para a última frase completa
        fins = [f["end"] for f in fr if ini < f["end"] <= fim]
        if fins and fins[-1] - ini >= mn:
            fim = fins[-1] + 0.4
    return max(t0, ini), min(t0 + n, fim)


# ------------------------------------------------------------------ selecção
def escolher(transcript: dict, sig: dict, loud: dict, n=3, mn=50.0, mx=120.0, piso=6.5, extra=None, todos=False) -> list[dict]:
    ws = palavras(transcript)
    fr = frases(ws)
    t0 = float(sig["start"])
    e, comp, fala = curva(sig, loud, ws, extra)
    med = float(np.median(e))
    mad = float(np.median(np.abs(e - med)) * 1.4826) or 1.0
    base = med + 0.3 * mad
    # picos locais (±15 s), dos mais fortes para os mais fracos
    picos = [i for i in range(len(e)) if e[i] == e[max(0, i - 15):i + 16].max() and e[i] > med + 2 * mad]
    picos.sort(key=lambda i: -e[i])
    escolhidos: list[dict] = []
    for p in picos[:60]:
        ini, fim = arco(p, e, fr, t0, mn, mx, base)
        if any(ini < c["end"] + 8 and c["start"] < fim + 8 for c in escolhidos):
            continue
        if fim - (t0 + p) < 6 or (t0 + p) - ini > 55:     # sem reacção visível ou preparação a mais: não é um arco
            continue
        a, b = int(ini - t0), int(fim - t0)
        seg = e[a:b]
        if len(seg) < 5:
            continue
        # nota: força do pico + intensidade sustentada, em desvios face à janela inteira
        z_pico = (e[p] - med) / mad
        z_topo = (np.mean(np.sort(seg)[-max(3, len(seg) // 4):]) - med) / mad
        morto = float(np.mean((fala[a:b] == 0) & (seg < base)))        # silêncio sem acção
        # escala logarítmica: z 3 ~ 5/10, z 8 ~ 7/10, z 15 ~ 9/10; bónus se vários sinais coincidem
        nota = 0.5 + 1.6 * np.log1p(max(z_pico, 0)) + 1.6 * np.log1p(max(z_topo, 0)) - 4.0 * max(0.0, morto - 0.35)
        nota = float(np.clip(nota, 0, 10))
        texto = " ".join(w["word"].strip() for w in ws if ini <= w["start"] < fim)
        porque = [k for k, v in sorted(((k, float(v[max(0, p - 3):p + 4].max() * PESOS[k])) for k, v in comp.items()),
                                       key=lambda x: -x[1]) if v > 1.0][:3]
        nota = min(10.0, nota + 0.3 * max(0, len(porque) - 1))
        escolhidos.append({"start": round(ini, 2), "end": round(fim, 2), "pico": round(t0 + p, 1),
                           "score": round(nota, 1), "texto": texto, "porque": porque, "morto": round(morto, 2)})
        if len(escolhidos) >= n * 3:
            break
    escolhidos.sort(key=lambda c: -c["score"])
    bons = [c for c in escolhidos if c["score"] >= piso]
    if not todos:                                   # todos=True: candidatos a mais, para a IA escolher (decidir.py)
        bons = bons[:n]
    for c in bons:
        c["title"], c["captions"] = titulo(c["texto"], c["pico"], ws)
        c["reason"] = f"sem IA: pico em {c['pico']:.0f}s ({', '.join(c['porque']) or 'energia'})"
    return bons


def titulo(texto: str, pico: float, ws: list[dict]):
    """Título sem IA: a frase mais 'quente' perto do pico, curta e em maiúsculas de gancho."""
    perto = [w for w in ws if pico - 6 <= w["start"] <= pico + 4]
    frase = " ".join(w["word"].strip() for w in perto) or texto[:80]
    partes = [p.strip() for p in re.split(r"(?<=[.!?])\s+", frase) if len(p.split()) >= 2] or [frase]
    gancho = max(partes, key=lambda s: len(HYPE.findall(s)) * 2 + ("!" in s) + ("?" in s) - abs(len(s.split()) - 6) * 0.2)
    gancho = PALAVRAO.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), gancho)
    t = " ".join(re.sub(r"[^\w\s'?!*]", "", gancho).split()[:8]).strip()
    t = (t[:1].upper() + t[1:]) if t else "Speed moment"
    return t, [t, "Wait for it 😳", "Speed is unreal 💀"]


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pasta")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--min", type=float, default=50)
    ap.add_argument("--max", type=float, default=120)
    ap.add_argument("--piso", type=float, default=6.5)
    ap.add_argument("--saida")
    a = ap.parse_args()
    p = Path(a.pasta)
    r = escolher(_ler(p, "transcript.json"), _ler(p, "signals.json"), _ler(p, "loudness.json", {}),
                 a.n, a.min, a.max, a.piso)
    js = json.dumps(r, ensure_ascii=False, indent=1)
    if a.saida:
        Path(a.saida).write_text(js, encoding="utf-8")
    print(js)


if __name__ == "__main__":
    main()
