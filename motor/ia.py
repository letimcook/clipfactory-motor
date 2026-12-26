"""ClipFactory: as mesmas IAs grátis do GlobeShift (Groq, Cloudflare, Gemini).

pedir() usa a primeira que responder com JSON que sirva. Uma IA sem chave é saltada; uma que falha fica de fora
durante o resto do trabalho. Se nenhuma responder, devolve (None, None) e quem chamou segue pelas regras.
CF_SEM_IA=1 desliga tudo; CF_PRAZO_IA é o tempo máximo gasto em IAs por processo (segundos).
"""
import json
import os
import re
import time

FORNECEDORES = {
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions", "chave": "GROQ_API_KEY",
             "modelo": "openai/gpt-oss-120b", "json": True, "max_tokens": 2500, "extra": {"reasoning_effort": "low"}},
    "cloudflare": {"url": "https://api.cloudflare.com/client/v4/accounts/{conta}/ai/v1/chat/completions",
                   "chave": "CLOUDFLARE_AI_TOKEN", "precisa": "CLOUDFLARE_ACCOUNT_ID",
                   "modelo": "@cf/openai/gpt-oss-120b", "json": True, "extra": {"reasoning_effort": "low"}},
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
               "chave": "GEMINI_API_KEY", "modelo": "gemini-3.8-flash", "json": True,
               "extra": {"reasoning_effort": "low"}},
}
# Só as que respondem no GlobeShift (visto nos registos de 14 a 26 Dez). Fora: NVIDIA (0 respostas),
# OpenRouter (nada desde 19 Dez) e DeepSeek (sem respostas).
ORDEM = ("groq", "cloudflare", "gemini")
_FORA: dict[str, str] = {}          # IAs que falharam neste processo → motivo
_gasto = 0.0


def _log(t):
    print(f"ia: {t}", flush=True)


def disponiveis():
    if os.environ.get("CF_SEM_IA", "").strip() in ("1", "true", "sim"):
        return []
    return [n for n in ORDEM if n not in _FORA and os.environ.get(FORNECEDORES[n]["chave"])
            and (not FORNECEDORES[n].get("precisa") or os.environ.get(FORNECEDORES[n]["precisa"]))]


def _json(texto):
    m = re.search(r"```(?:json)?\s*(.*?)```", texto, re.S)
    texto = m.group(1) if m else texto
    a, b = texto.find("{"), texto.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("sem JSON")
    d = json.loads(re.sub(r",\s*([}\]])", r"\1", texto[a:b + 1]))
    if not isinstance(d, dict):
        raise ValueError("JSON não é um objecto")
    return d


def _chamar(nome, pedido, temperatura, max_tokens, resta):
    import requests
    p = FORNECEDORES[nome]
    extra = dict(p.get("extra", {}))
    if p.get("json"):
        extra["response_format"] = {"type": "json_object"}
    corpo = {"model": os.environ.get(f"{nome.upper()}_MODELO") or p["modelo"], "temperature": temperatura,
             "max_tokens": max(min(max_tokens, p.get("max_tokens", max_tokens)), p.get("min_tokens", 0)),
             "messages": [{"role": "system", "content": "You return only one valid JSON object."},
                          {"role": "user", "content": pedido}]}
    url = p["url"].format(conta=os.environ.get("CLOUDFLARE_ACCOUNT_ID", ""))
    fim = time.time() + resta
    esperou = False
    while True:
        lim = min(p.get("timeout", 120), fim - time.time())
        if lim < 5:
            raise RuntimeError("prazo esgotado")
        r = requests.post(url, headers={"Authorization": f"Bearer {os.environ[p['chave']]}"},
                          json={**corpo, **extra}, timeout=lim)
        if r.status_code == 400 and extra:            # não aceita os parâmetros extra: repete sem eles
            extra = {}
            continue
        if r.status_code in (429, 500, 502, 503, 504) and not esperou:      # uma espera curta; depois passa à seguinte
            esperou = True
            try:
                espera = float(r.headers.get("retry-after") or 8)
            except ValueError:
                espera = 8.0
            if espera <= 30:
                time.sleep(espera)
                continue
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        texto = ((r.json()["choices"][0].get("message") or {}).get("content")) or ""
        if not texto.strip():
            raise RuntimeError("resposta vazia")
        return texto


def pedir(tarefa, pedido, validar, temperatura=0.4, max_tokens=2500):
    """validar(dict) devolve o resultado já limpo, ou None se a resposta não serve. Devolve (resultado, nome da IA)."""
    global _gasto
    prazo = float(os.environ.get("CF_PRAZO_IA") or 900)
    for nome in disponiveis():
        if prazo - _gasto < 15:
            _log(f"{tarefa}: prazo das IAs esgotado; seguem as regras")
            return None, None
        t0 = time.time()
        try:
            bruto = _chamar(nome, pedido, temperatura, max_tokens, prazo - _gasto)
        except Exception as e:  # noqa: BLE001 — a IA é uma ajuda; nunca pára o trabalho
            _FORA[nome] = str(e)[:120] if isinstance(e, RuntimeError) else type(e).__name__
            _log(f"{tarefa}: {nome} não respondeu ({_FORA[nome]}); fica de fora neste trabalho")
            continue
        finally:
            _gasto += time.time() - t0
        try:
            r = validar(_json(bruto))
        except Exception as e:  # noqa: BLE001
            r = None
            _log(f"{tarefa}: {nome} deu uma resposta inválida ({type(e).__name__})")
        if r:
            _log(f"{tarefa}: {nome} em {time.time() - t0:.0f} s")
            return r, nome
    _log(f"{tarefa}: nenhuma IA serviu; seguem as regras")
    return None, None
