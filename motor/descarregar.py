"""Descarrega só uma janela de um VOD HLS (Twitch), em paralelo, sem passar pelo ffmpeg sequencial.

Medido a 11 Dez 2026: o --download-sections do yt-dlp (ffmpeg) levou 8,5 min para 10 min de VOD num runner.
Aqui: yt-dlp só resolve a playlist m3u8 (metadados), os segmentos da janela são pedidos em paralelo e
juntados com ffmpeg (cópia, sem recodificar). Devolve o caminho do MP4 e o deslocamento real do início.

uso: python descarregar.py <url> <inicio_s> <fim_s> <saida.mp4> [altura_max]
"""
import concurrent.futures as cf
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path


def _get(url, tentativas=4):
    for k in range(tentativas):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                return r.read()
        except OSError:
            if k == tentativas - 1:
                raise
    return b""


def formato_hls(url, altura_max):
    info = json.loads(subprocess.run(["yt-dlp", "--no-warnings", "-J", url], capture_output=True, text=True,
                                     check=True).stdout)
    hls = [f for f in info.get("formats", []) if "m3u8" in (f.get("protocol") or "") and f.get("vcodec") != "none"
           and (f.get("height") or 0) <= altura_max]
    if not hls:
        return None, info
    hls.sort(key=lambda f: ((f.get("height") or 0), (f.get("fps") or 0), (f.get("tbr") or 0)))
    return hls[-1], info


def segmentos(m3u8_url):
    """[(inicio_s, duracao_s, url)] de uma media playlist."""
    txt = _get(m3u8_url).decode("utf-8", errors="replace")
    t, dur, out = 0.0, None, []
    for linha in txt.splitlines():
        linha = linha.strip()
        if linha.startswith("#EXTINF:"):
            dur = float(linha[8:].split(",")[0])
        elif linha and not linha.startswith("#") and dur is not None:
            out.append((t, dur, urllib.parse.urljoin(m3u8_url, linha)))
            t += dur
            dur = None
    return out


def descarregar(url, inicio, fim, saida, altura_max=1080, fios=16):
    saida = Path(saida)
    fmt, info = formato_hls(url, altura_max)
    if fmt is None:                      # não é HLS: o yt-dlp normal (ficheiros directos, releases)
        subprocess.run(["yt-dlp", "--no-warnings", "-f", f"bv*[height<={altura_max}]+ba/b", "--download-sections",
                        f"*{inicio}-{fim}", "-o", str(saida), url], check=True)
        return saida, float(inicio)
    segs = [s for s in segmentos(fmt["url"]) if s[0] + s[1] > inicio and s[0] < fim]
    if not segs:
        raise SystemExit("a janela está fora do VOD")
    pasta = saida.parent / "_segs"
    pasta.mkdir(parents=True, exist_ok=True)

    def baixar(i_s):
        i, (_, _, u) = i_s
        f = pasta / f"{i:05d}.ts"
        f.write_bytes(_get(u))
        return f

    with cf.ThreadPoolExecutor(fios) as ex:
        ficheiros = list(ex.map(baixar, enumerate(segs)))
    lista = pasta / "lista.txt"
    lista.write_text("".join(f"file '{f.name}'\n" for f in ficheiros), encoding="utf-8")
    desloc = segs[0][0]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lista), "-c", "copy",
                    "-bsf:a", "aac_adtstoasc", "-movflags", "+faststart", str(saida)], check=True)
    for f in ficheiros:
        f.unlink()
    return saida, desloc


if __name__ == "__main__":
    s, d = descarregar(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4],
                       int(sys.argv[5]) if len(sys.argv) > 5 else 1080)
    print(json.dumps({"ficheiro": str(s), "deslocamento": d}))
