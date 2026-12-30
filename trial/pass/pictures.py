"""pictures.py: stand-ins for what `load` makes, so that B1 to B3 can be asked without a card"""
import struct, zlib
from pathlib import Path
G = Path.home() / "given"; G.mkdir(exist_ok=True); w = h = 512; c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
for i, n in enumerate(("beekeeper", "cellist", "glazier", "scene")):
    raw = b"".join(b"\0" + b"".join(bytes([x // 2, y // 2, 60 * i]) for x in range(w)) for y in range(h))
    (G / f"{n}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(raw)) + c(b"IEND", b""))
