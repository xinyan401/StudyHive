"""
Small pure-Python Parquet reader, used only as a fallback when neither
pyarrow nor fastparquet is installed. It supports what the GLUE QQP files
need: string and integer columns, Snappy or no compression, PLAIN and
dictionary encodings, data page v1 and v2.
"""
import struct

# ---------- thrift compact protocol ----------
class TC:
    def __init__(self, b, pos=0):
        self.b = b; self.p = pos
    def byte(self):
        v = self.b[self.p]; self.p += 1; return v
    def varint(self):
        r = s = 0
        while True:
            x = self.byte(); r |= (x & 0x7f) << s; s += 7
            if not x & 0x80: return r
    def zz(self):
        v = self.varint(); return (v >> 1) ^ -(v & 1)
    def binary(self):
        n = self.varint(); v = self.b[self.p:self.p + n]; self.p += n; return v
    def value(self, t):
        if t in (1, 2): return t == 1
        if t == 3: v = struct.unpack('b', bytes([self.byte()]))[0]; return v
        if t in (4, 5, 6): return self.zz()
        if t == 7: v = struct.unpack('<d', self.b[self.p:self.p + 8])[0]; self.p += 8; return v
        if t == 8: return self.binary()
        if t in (9, 10):
            h = self.byte(); n = h >> 4; et = h & 0x0f
            if n == 15: n = self.varint()
            return [self.value(et) if et not in (1, 2) else (self.byte() == 1) for _ in range(n)]
        if t == 11:
            n = self.varint(); res = {}
            if n:
                kv = self.byte(); kt, vt = kv >> 4, kv & 0xf
                for _ in range(n): k = self.value(kt); res[k] = self.value(vt)
            return res
        if t == 12: return self.struct()
        raise ValueError(t)
    def struct(self):
        res = {}; last = 0
        while True:
            h = self.byte()
            if h == 0: return res
            t = h & 0x0f; d = h >> 4
            fid = last + d if d else self.zz()
            last = fid
            res[fid] = self.value(t)

# ---------- snappy ----------
def unsnappy(b):
    p = 0; n = 0; s = 0
    while True:
        x = b[p]; p += 1; n |= (x & 0x7f) << s; s += 7
        if not x & 0x80: break
    out = bytearray()
    while p < len(b):
        tag = b[p]; p += 1; t = tag & 3
        if t == 0:
            ln = tag >> 2
            if ln >= 60:
                k = ln - 59; ln = int.from_bytes(b[p:p + k], 'little'); p += k
            ln += 1; out += b[p:p + ln]; p += ln
        else:
            if t == 1:
                ln = ((tag >> 2) & 7) + 4; off = ((tag >> 5) << 8) | b[p]; p += 1
            elif t == 2:
                ln = (tag >> 2) + 1; off = int.from_bytes(b[p:p + 2], 'little'); p += 2
            else:
                ln = (tag >> 2) + 1; off = int.from_bytes(b[p:p + 4], 'little'); p += 4
            st = len(out) - off
            for i in range(ln): out.append(out[st + i])
    assert len(out) == n
    return bytes(out)

# ---------- RLE / bit-packed hybrid ----------
def rle(buf, bw, count):
    out = []; p = 0; bytew = (bw + 7) // 8
    while len(out) < count and p < len(buf):
        h = 0; s = 0
        while True:
            x = buf[p]; p += 1; h |= (x & 0x7f) << s; s += 7
            if not x & 0x80: break
        if h & 1:
            groups = h >> 1; nbytes = groups * bw
            chunk = int.from_bytes(buf[p:p + nbytes], 'little'); p += nbytes
            mask = (1 << bw) - 1
            for i in range(groups * 8): out.append((chunk >> (i * bw)) & mask)
        else:
            rep = h >> 1; v = int.from_bytes(buf[p:p + bytew], 'little'); p += bytew
            out.extend([v] * rep)
    return out[:count]

def plain_strings(buf, n):
    out = []; p = 0
    for _ in range(n):
        ln = struct.unpack('<I', buf[p:p + 4])[0]; p += 4
        out.append(buf[p:p + ln].decode('utf-8')); p += ln
    return out

def plain_ints(buf, n, ptype):
    f, w = ('<%di', 4) if ptype == 1 else ('<%dq', 8)
    return list(struct.unpack(f % n, buf[:w * n]))

def read_columns(path, wanted):
    with open(path, 'rb') as fh:
        data = fh.read()
    flen = struct.unpack('<I', data[-8:-4])[0]
    meta = TC(data, len(data) - 8 - flen).struct()
    schema = meta[2]
    leaves = [s[4].decode() for s in schema[1:]]
    result = {w: [] for w in wanted}
    for rg in meta[4]:
        for ci, cc in enumerate(rg[1]):
            name = leaves[ci]
            if name not in wanted: continue
            cm = cc[3]; codec = cm[4]; ptype = cm[1]
            start = cm.get(11, cm[9]); end = cm[9] + cm[7]
            if 11 in cm: start = min(cm[11], cm[9])
            pos = start; dictionary = None; vals = []
            nvals_total = cm[5]
            while len(vals) < nvals_total and pos < start + cm[7]:
                tc = TC(data, pos); ph = tc.struct(); pos = tc.p
                ptype_pg = ph[1]; usize = ph[2]; csize = ph[3]
                raw = data[pos:pos + csize]; pos += csize
                if ptype_pg == 2:  # dictionary
                    body = unsnappy(raw) if codec == 1 else raw
                    nd = ph[7][1]
                    dictionary = plain_strings(body, nd) if ptype == 6 else plain_ints(body, nd, ptype)
                    continue
                if ptype_pg == 0:  # data page v1
                    body = unsnappy(raw) if codec == 1 else raw
                    h = ph[5]; n = h[1]; enc = h[2]
                    dl = struct.unpack('<I', body[:4])[0]
                    defs = rle(body[4:4 + dl], 1, n); body = body[4 + dl:]
                elif ptype_pg == 3:  # data page v2
                    h = ph[8]; n = h[3]; enc = h[4]; dlen = h[5]; rlen = h[6]
                    compressed = h.get(7, True)
                    lv = raw[:rlen + dlen]; rest = raw[rlen + dlen:]
                    defs = rle(lv[rlen:], 1, n) if dlen else [1] * n
                    body = unsnappy(rest) if (codec == 1 and compressed) else rest
                else:
                    continue
                nn = sum(defs)
                if enc in (8, 2):  # RLE_DICTIONARY / PLAIN_DICTIONARY
                    bw = body[0]; idx = rle(body[1:], bw, nn)
                    present = [dictionary[i] for i in idx]
                else:
                    present = plain_strings(body, nn) if ptype == 6 else plain_ints(body, nn, ptype)
                it = iter(present)
                vals.extend(next(it) if d else None for d in defs)
            result[name].extend(vals)
    return result
