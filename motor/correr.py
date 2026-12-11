"""ClipFactory: executa um trabalho de clipping no runner público.

Entrada: CF_PACOTE (base64) = JSON comprimido e cifrado (AES-256-CBC, PBKDF2, chave CF_CHAVE), com
    {"trabalho": "...", "fonte": "<url ou url de release>", "inicio": "1:00:00", "fim": "1:10:00",
     "clips": 3, "ia": "heuristic|groq|gemini", "perfil": "gaming", "idioma": "en",
     "min_s": 20, "max_s": 60, "reframe": "face|blur|split", "facecam": "x,y,w,h", "gameplay": "x,y,w,h",
     "campanha": {... formato campaigns/<nome>.yaml do Mocdew ...}}
Saída: saida.bin = tar cifrado com os clips, os JSON de análise, o registo e tempos.json.

Os registos públicos mostram apenas o código de saída e a duração: o motor escreve para um ficheiro.
"""
import base64
import gzip
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
MOCDEW = RAIZ / "vendor" / "mocdew" / "scripts"
TRAB = RAIZ / "_trabalho"
SAIDA = TRAB / "saida"
PERFIS = RAIZ / "perfis"


def openssl(args, dados):
    r = subprocess.run(["openssl", "enc", *args, "-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-pass", "env:CF_CHAVE"],
                       input=dados, capture_output=True)
    if r.returncode:
        sys.exit("openssl falhou (chave errada ou pacote corrompido)")
    return r.stdout


def segundos_de(v):
    if isinstance(v, (int, float)):
        return float(v)
    return float(sum(float(x) * 60 ** i for i, x in enumerate(reversed(str(v).split(":")))))


def hms(s):
    s = max(0, int(round(s)))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def perfil(nome):
    """Valores por omissão do perfil de edição (perfis/<nome>.json); o pacote sobrepõe-se."""
    f = PERFIS / f"{nome or 'auto'}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def argumentos(p, pasta):
    a = ["run", p["fonte"], "--out", str(pasta), "--clips", str(p.get("clips", 3)), "--ai", p.get("ia", "heuristic")]
    for chave, opc in (("inicio", "--start"), ("fim", "--end"), ("idioma", "--language"), ("min_s", "--min-seconds"),
                       ("max_s", "--max-seconds"), ("reframe", "--reframe"), ("facecam", "--facecam-box"),
                       ("gameplay", "--gameplay-box"), ("modelo", "--model"), ("desempenho", "--performance"),
                       ("titulo_topo", "--headline"), ("zoom", "--zoom-punch")):
        if p.get(chave) not in (None, ""):
            a += [opc, str(p[chave])]
    if p.get("campanha"):
        a += ["--campaign", "campanha"]
    return a


def previas(pasta):
    """Prévia 720p (< 48 MB) de cada clip para o Telegram, que recusa vídeos de bots acima de 50 MB."""
    for mp4 in list(pasta.rglob("*.mp4")) if pasta.exists() else []:
        if mp4.name.startswith("previa_"):
            continue
        prev = mp4.with_name("previa_" + mp4.name)
        for crf in (26, 30, 34):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf", "scale=720:-2", "-c:v", "libx264",
                            "-crf", str(crf), "-preset", "veryfast", "-c:a", "aac", "-b:a", "128k",
                            "-movflags", "+faststart", str(prev)])
            if prev.exists() and prev.stat().st_size < 48 * 1024 * 1024:
                break


def main():
    if not os.environ.get("CF_CHAVE"):
        sys.exit("falta o segredo CF_CHAVE")
    TRAB.mkdir(exist_ok=True)
    SAIDA.mkdir(exist_ok=True)
    pacote = json.loads(gzip.decompress(openssl(["-d"], base64.b64decode(os.environ["CF_PACOTE"]))))
    p = {"desempenho": "normal", **perfil(pacote.get("perfil")), **pacote}
    if not str(p.get("fonte", "")).startswith("tg:"):
        p.pop("tg", None)                                      # credenciais só servem à fonte do Telegram
    # o Mocdew lê ./campaigns/<nome>.yaml a partir da pasta corrente: escreve-se em JSON (YAML válido)
    if p.get("campanha"):
        (TRAB / "campaigns").mkdir(exist_ok=True)
        (TRAB / "campaigns" / "campanha.yaml").write_text(json.dumps(p["campanha"], ensure_ascii=False), encoding="utf-8")
    # definições finas do Mocdew (aperto de pausas, piso de qualidade): ./clipper.yaml, escrito em JSON
    if p.get("clipper"):
        (TRAB / "clipper.yaml").write_text(json.dumps(p["clipper"], ensure_ascii=False), encoding="utf-8")
    pasta = TRAB / "clips"
    t0 = time.time()
    tempos = {}
    desloc = 0.0
    if str(p.get("fonte", "")).startswith("tg:"):
        # vídeo reencaminhado no Telegram: descarrega o ficheiro inteiro; inicio/fim já são do próprio ficheiro
        sys.path.insert(0, str(Path(__file__).parent))
        from telegrama import descarregar_tg
        try:
            p["fonte"] = str(descarregar_tg(p.pop("tg", {}), p["fonte"], TRAB / "fonte.mp4"))
        except Exception as e:  # noqa: BLE001
            (SAIDA / "descarga_erro.txt").write_text(repr(e)[:2000], encoding="utf-8")
            p["fonte"] = ""
        if segundos_de(p.get("fim") or 0) <= 0:          # duração desconhecida: o vídeo inteiro
            p.pop("inicio", None)
            p.pop("fim", None)
    elif p.get("fonte", "").startswith("http") and p.get("inicio") not in (None, ""):
        # só a janela, segmentos HLS em paralelo (motor/descarregar.py); o Mocdew trabalha sobre o ficheiro local
        sys.path.insert(0, str(Path(__file__).parent))
        from descarregar import descarregar
        ini, fim = segundos_de(p["inicio"]), segundos_de(p["fim"])
        try:
            local, desloc = descarregar(p["fonte"], ini, fim, TRAB / "fonte.mp4", int(p.get("altura_max", 1080)))
            p["fonte"], p["inicio"], p["fim"] = str(local), hms(ini - desloc), hms(fim - desloc)
        except Exception as e:  # noqa: BLE001 — sem o atalho, o Mocdew descarrega pelo caminho normal
            (SAIDA / "descarga_erro.txt").write_text(repr(e)[:2000], encoding="utf-8")
            desloc = 0.0
    tempos["descarga_s"] = round(time.time() - t0)
    if p.get("selecao") == "local":          # perfil com selecção sem IA: a IA externa só dá os títulos
        p["ia"] = "local"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(MOCDEW), str(Path(__file__).parent)]),
           "PYTHONUNBUFFERED": "1"}
    blocos = p.pop("blocos", None)
    if not blocos:                                   # um só bloco: saída na raiz, como sempre
        codigo = processar(p, pasta, SAIDA, env, tempos, desloc)
        empacotar([(SAIDA, pasta, "")])
        print(f"trabalho terminou com código {codigo} em {round(time.time() - t0)} s")  # só isto no registo público
        return 0 if codigo == 0 else 1
    # vários blocos do MESMO ficheiro (live reencaminhada): uma descarga, os blocos um a seguir ao outro.
    # Saída por bloco em b<i>/ (nuvem.json, motor.log, clips/); um bloco que falha não pára os outros.
    partes, codigos = [], []
    for i, b in enumerate(blocos):
        sub, pasta_b = SAIDA / f"b{i}", TRAB / f"b{i}" / "clips"
        sub.mkdir(parents=True, exist_ok=True)
        pb = {**p, "inicio": hms(b["inicio"]), "fim": hms(b["fim"])}
        tb = {"descarga_s": tempos["descarga_s"] if i == 0 else 0}
        codigos.append(processar(pb, pasta_b, sub, env, tb, desloc))
        partes.append((sub, pasta_b, f"b{i}/"))
        for lixo in ("source.mp4", "audio.wav"):      # poupa disco do runner entre blocos
            for f in pasta_b.rglob(lixo):
                f.unlink(missing_ok=True)
    empacotar(partes)
    ok = sum(1 for c in codigos if c == 0)
    print(f"trabalho terminou: {ok}/{len(codigos)} blocos bem em {round(time.time() - t0)} s")
    return 0 if ok else 1


def processar(p, pasta, saida, env, tempos, desloc):
    """Um bloco: Mocdew (selecção + corte) → acabamento @ceejaro → prévias → nuvem.json. Devolve o código."""
    t0 = time.time()
    with open(saida / "motor.log", "w", encoding="utf-8") as log:
        r = subprocess.run([sys.executable, "-c", "import sys; from clipper.cli import main; sys.exit(main(sys.argv[1:]))",
                            *argumentos(p, pasta)], cwd=TRAB, env=env, stdout=log, stderr=subprocess.STDOUT)
    tempos["mocdew_s"] = round(time.time() - t0)
    t1 = time.time()
    # acabamento @ceejaro (caixa de contexto, legendas palavra a palavra, faixa central, crédito); nunca bloqueia
    if r.returncode == 0 and p.get("acabamento", "ceejaro") and (pasta / "clips.json").exists():
        try:
            sys.path.insert(0, str(Path(__file__).parent))
            from acabamento import acabar
            with open(saida / "acabamento.log", "w", encoding="utf-8") as lg:
                import contextlib
                with contextlib.redirect_stdout(lg):
                    acabar(pasta, p.get("canal") or "", p.get("titulo_fonte") or "")
        except Exception as e:  # noqa: BLE001
            (saida / "acabamento_erro.txt").write_text(repr(e)[:2000], encoding="utf-8")
    tempos["acabamento_s"] = round(time.time() - t1)
    t1 = time.time()
    previas(pasta)
    tempos["previas_s"] = round(time.time() - t1)
    segundos = sum(v for v in tempos.values() if isinstance(v, (int, float)))
    (saida / "nuvem.json").write_text(json.dumps({"codigo": r.returncode, "segundos": segundos, "tempos": tempos,
                                                  "deslocamento": desloc, "trabalho": p.get("trabalho", "")}),
                                      encoding="utf-8")
    return r.returncode


def empacotar(partes):
    """partes: [(pasta de saída, pasta dos clips, prefixo no tar)] → saida.bin cifrado."""
    with tarfile.open(TRAB / "saida.tar", "w") as t:
        for saida, pasta, pre in partes:
            for f in saida.iterdir():
                if f.is_file():
                    t.add(f, arcname=pre + f.name)
            if pasta.exists():
                for f in pasta.rglob("*"):
                    if f.is_file() and f.suffix in (".mp4", ".json", ".csv", ".txt", ".srt", ".ass", ".jpg", ".png", ".log") \
                            and f.name not in ("audio.wav", "source.mp4") and f.stat().st_size < 400 * 1024 * 1024:
                        t.add(f, arcname=pre + "clips/" + str(f.relative_to(pasta)).replace("\\", "/"))
    (RAIZ / "saida.bin").write_bytes(openssl(["-e", "-salt"], (TRAB / "saida.tar").read_bytes()))


if __name__ == "__main__":
    sys.exit(main())
