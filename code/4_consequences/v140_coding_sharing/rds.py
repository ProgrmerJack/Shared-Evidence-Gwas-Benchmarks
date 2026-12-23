"""Minimal reader of R's .rds files (XDR serialisation). It decodes data only: nothing is evaluated, language objects and functions are returned as labels. Enough for a glm object and its stored training frame.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Former path: scripts/33_v140/rds.py
End of reproduction notes.
"""
import gzip
import struct

import numpy as np


class Rds:
    def __init__(self, path):
        self.b = gzip.open(path, "rb").read(); self.p = 0; self.refs = []
        if self.b[:2] != b"X\n":
            raise ValueError("not XDR serialisation")
        self.p = 2; v = self.i()
        self.i(); self.i()
        if v == 3:
            k = self.i(); self.p += k
        self.value = self.item()

    def i(self):
        r = struct.unpack_from(">i", self.b, self.p)[0]; self.p += 4; return r

    def n(self):
        k = self.i(); return k if k != -1 else (self.i() << 32) + (self.i() & 0xFFFFFFFF)

    def pairs(self, f):
        """A pairlist as {tag: value}."""
        o, k = {}, 0
        while True:
            t = f & 255
            if t not in (2, 6, 239, 240):
                if t != 254:
                    o[f"_{k}"] = self.item(f)
                return o
            if (f & 512) or t in (239, 240):
                self.item()
            tag = self.item() if f & 1024 else f"_{k}"; o[str(tag)] = self.item(); k += 1; f = self.i()

    def item(self, f=None):
        f = self.i() if f is None else f; t = f & 255; a = bool(f & 512)
        if t in (254, 253, 252, 251, 250, 242, 241):
            return None
        if t == 255:
            return self.refs[(f >> 8 or self.i()) - 1]
        if t == 1:
            s = self.item(); self.refs.append(s); return s
        if t in (249, 248, 247):
            self.i(); r = [self.item() for _ in range(self.i())]; self.refs.append(r); return r
        if t == 4:
            self.i(); self.refs.append("<env>"); [self.item() for _ in range(4)]; return "<env>"
        if t in (2, 6, 239, 240, 5, 3, 17):
            r = self.pairs(f if t in (2, 6, 239, 240) else (f & ~255) | 2) if t != 3 else self.closure(f); return r
        if t == 9:
            k = self.i(); r = None if k == -1 else self.b[self.p:self.p + k].decode("utf8", "replace"); self.p += max(k, 0); return r
        if t == 238:
            info, state, _ = self.item(), self.item(), self.item(); return self.altrep(info, state)
        if t == 21:
            self.reps = {}; self.i(); self.code(); return "<bytecode>" if not a else (self.item(), "<bytecode>")[1]
        if t == 22:
            self.refs.append("<ptr>"); self.item(); self.item(); return (self.item(), "<ptr>")[1] if a else "<ptr>"
        if t == 25:
            return self.item() if a else None
        if t in (7, 8):
            k = self.i(); r = self.b[self.p:self.p + k].decode(); self.p += k; return f"<builtin {r}>"
        k = self.n()
        if t in (10, 13):
            v = np.frombuffer(self.b, ">i4", k, self.p).astype(float); self.p += 4 * k; v[v == -2147483648] = np.nan
        elif t == 14:
            v = np.frombuffer(self.b, ">f8", k, self.p).astype(float); self.p += 8 * k
        elif t == 16:
            v = np.array([self.item() for _ in range(k)], dtype=object)
        elif t in (19, 20):
            v = [self.item() for _ in range(k)]
        else:
            raise ValueError(f"type {t} at {self.p}")
        at = self.item() if a else None
        if at and "levels" in at and isinstance(v, np.ndarray):
            v = np.array([at["levels"][int(x) - 1] if x == x else None for x in v], dtype=object)
        if at and "names" in at and at["names"] is not None:
            return dict(zip([str(x) for x in at["names"]], v)) if isinstance(v, list) else {"names": at["names"], "values": v}
        return v

    def code(self):
        """Byte code: read past it."""
        self.item()
        for _ in range(self.i()):
            t = self.i(); self.code() if t == 21 else self.lang(t) if t in (6, 2, 244, 243, 240, 239) else self.item()

    def lang(self, t):
        if t == 243:
            self.i(); return
        if t in (244, 6, 2, 240, 239):
            if t == 244:
                self.i(); t = self.i()
            if t in (240, 239):
                self.item()
            self.item(); self.lang(self.i()); self.lang(self.i()); return
        self.item()

    def closure(self, f):
        if f & 512:
            self.item()
        self.item(); self.item(); self.item(); return "<function>"

    def altrep(self, info, state):
        n = str(list(info.values())[0]) if isinstance(info, dict) else str(info)
        if "compact_intseq" in n:
            a = state if isinstance(state, np.ndarray) else np.array(state); return np.arange(int(a[0])) * a[2] + a[1]
        if isinstance(state, dict):
            return list(state.values())[0]
        return state[0] if isinstance(state, list) else state
