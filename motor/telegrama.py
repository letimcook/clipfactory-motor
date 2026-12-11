"""Descarrega um vídeo que o utilizador reencaminhou ao seu próprio bot (até 2 GB, pelo MTProto do Telegram).

A Bot API normal só deixa um bot ler ficheiros até 20 MB; com o api_id/api_hash da conta do dono,
o bot entra pelo MTProto e lê o ficheiro inteiro. As credenciais chegam dentro do pacote cifrado.
"""
import asyncio
from pathlib import Path


async def _baixar(cred, msg_id, destino):
    from telethon import TelegramClient
    from telethon.sessions import StringSession
    kw = {"receive_updates": False}          # só lê o ficheiro: não mexe nas mensagens que chegam ao bot
    try:
        c = TelegramClient(StringSession(), int(cred["id"]), cred["hash"], **kw)
    except TypeError:
        c = TelegramClient(StringSession(), int(cred["id"]), cred["hash"])
    await c.start(bot_token=cred["token"])
    try:
        m = await c.get_messages(None, ids=int(msg_id))
        if not m or not m.media:
            raise RuntimeError(f"a mensagem {msg_id} não tem vídeo")
        await c.download_media(m, file=str(destino))
    finally:
        await c.disconnect()
    if not Path(destino).exists() or Path(destino).stat().st_size < 1024:
        raise RuntimeError("o ficheiro descarregado está vazio")
    return Path(destino)


def descarregar_tg(cred, fonte, destino):
    """fonte = "tg:<message_id>". Devolve o caminho local."""
    return asyncio.run(_baixar(cred, fonte.split(":", 1)[1], destino))
