#!/usr/bin/env python3
"""MINI-JPEG, THE PYTHON PART: packs a picture into ivec4 tables for a shader. minijpeg.glsl (the GLSL part) unpacks them.

    python3 jpeg_to_ivec4.py PICTURE OUT.glsl [--size 256] [--kb 9] [--crop X0,Y0,X1,Y1] [--demo IMPORT.json]

  PICTURE   a jpg, png or webp
  OUT.glsl  the picture as GLSL: its size, its colours, its ivec4 tables
  --size    the longer side in pixels (both sides become multiples of 16)
  --kb      how much data it may take (1 KB of data = about 3 KB of GLSL text)
  --crop    the part to use, in shares of the width and height, e.g. .1,.1,.9,.9
  --demo    also a small Shadertoy shader that shows it, as an import file (picture + decoder in Buffer A, unpacked on iFrame 0)

Needs numpy and Pillow. The format is described at the top of minijpeg.glsl."""
import argparse, heapq, json, os, sys
import numpy as np
from PIL import Image

ZZ = sorted(((u, v) for u in range(8) for v in range(8)), key=lambda q: (q[0] + q[1], q[0] if (q[0] + q[1]) % 2 else q[1]))   # (down, across)
DOWN, ACROSS = np.array(ZZ).T
DCT = np.array([[(np.sqrt(1 / 8) if u == 0 else .5) * np.cos(np.pi * (2 * x + 1) * u / 16) for x in range(8)] for u in range(8)])
# How coarse a wave's step is, for each diagonal of a tile (down + across: 0 = the mean ... 14); 16 = as fine as the mean's. Measured, not guessed:
# fitted on 7 photos with SSIMULACRA2 (a meter fitted to what people see), checked on 8 others. minijpeg.glsl holds the same numbers.
QUANT = [[16, 18, 17, 16, 20, 26, 33, 35, 37, 39, 42, 44, 46, 48, 50],   # the brightness
         [16, 14, 17, 21, 24, 28, 33, 35, 37, 39, 41, 43, 45, 47, 50]]   # the two colours
COLOUR = 0.46                                                # the colours' step against the brightness's (half size: an error covers four pixels)
KEEP = 0.077                                                  # how much closer a wave has to bring the picture for each bit it costs
GROUP = 16                                                   # tiles that follow each other without an address
STEPS = [np.array(q)[DOWN + ACROSS] / 16 for q in QUANT]


def tiles(a): h, w = a.shape; return a.reshape(h // 8, 8, w // 8, 8).swapaxes(1, 2).reshape(-1, 8, 8)
def untile(t, h, w, s=8): return t.reshape(h // s, w // s, s, s).swapaxes(1, 2).reshape(h, w)
def half(a): return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def huffman(count):                                          # byte -> how many bits its code gets (at most 15)
    while True:
        h = [(n, b, (b,)) for b, n in count.items()]; L = dict.fromkeys(count, 0 if len(h) > 1 else 1); heapq.heapify(h); i = 256
        while len(h) > 1:
            x, y = heapq.heappop(h), heapq.heappop(h); i += 1
            for b in x[2] + y[2]: L[b] += 1
            heapq.heappush(h, (x[0] + y[0], i, x[2] + y[2]))
        if max(L.values()) <= 15: return L
        count = {b: n // 2 + 1 for b, n in count.items()}


def choose(C, step, weight, bits):                           # which waves to keep and how strong, for all tiles at once: the cheapest way
    T = len(C); A = np.abs(C) / step; lam = weight * KEEP    # through each tile (closeness + KEEP x bits), wave by wave
    J = np.full((64, T), np.inf); J[0] = 0; came = np.zeros((64, T), int); lev = np.zeros((64, T), int); t = np.arange(T)
    for k in range(1, 64):
        x = A[:, k]; top = np.floor(x + .5).astype(int)
        for l in (top, top - 1):
            if l.max() < 1: continue
            d = np.where(l > 0, weight * ((x - l) ** 2 - x * x) + lam * (1 + 10 * (l > 14)), np.inf); size = np.clip(l, 0, 15)
            for r in range(min(k, 45)):                      # r = the waves skipped before this one
                c = J[k - 1 - r] + d + lam * (bits[r % 15 << 4 | size] + r // 15 * bits[0xE0]); b = c < J[k]
                J[k][b] = c[b]; came[k][b] = k - 1 - r; lev[k][b] = l[b]
    J[:63] += lam * bits[0]; k = J.argmin(0); out = np.zeros((T, 64), int)
    while k.any(): m = k > 0; out[t[m], k[m]] = lev[k[m], t[m]]; k = came[k, t]
    out *= np.sign(C).astype(int); out[:, 0] = np.round(C[:, 0] / step); return out


def codes(L):                                                # the levels -> for every tile its (byte, more bits, how many)
    out = []; more = lambda v: (((abs(v) - 15) << 1 | (v < 0), 11) if abs(v) > 14 else (int(v < 0), int(v != 0)))
    for t, q in enumerate(L.tolist()):
        mean = q[0] - (L[t - 1, 0].item() if t % GROUP else 0); s = [(0xF0 | min(abs(mean), 15),) + more(mean)]; last = 0
        for k in range(1, 64):
            if not q[k]: continue
            r = k - last - 1; last = k; s += [(0xE0, 0, 0)] * (r // 15) + [(r % 15 << 4 | min(abs(q[k]), 15),) + more(q[k])]
        out.append(s if last == 63 else s + [(0, 0, 0)])
    return out


def pack(P, budget):
    h, w = P.shape[:2]; q = P.reshape(-1, 3); mid = np.round(q.mean(0), 4)
    ax = np.linalg.svd(q - mid, full_matrices=False)[2]; ax = np.round(ax * np.where(ax.sum(1) < 0, -1, 1)[:, None], 4)   # the picture's own brightness and colour axes
    Q = (P - mid) @ np.linalg.inv(ax); C = [(DCT @ tiles(p) @ DCT.T)[:, DOWN, ACROSS] / STEPS[i > 0] for i, p in enumerate((Q[..., 0], half(Q[..., 1]), half(Q[..., 2])))]
    bits = np.full(256, 7.); bits[0], bits[1::16] = 3, 4; lo, hi, best = .002, .6, None
    for i in range(14):                                      # the finest step that fits; the codes get better with every round
        s = float('%.5f' % np.sqrt(lo * hi)) if i < 11 else best[2][0]; sc = float('%.5f' % (s * COLOUR))
        L = np.concatenate([choose(C[0], s, 1., bits), choose(C[1], sc, (2 * COLOUR) ** 2, bits), choose(C[2], sc, (2 * COLOUR) ** 2, bits)]); S = codes(L); n = {}
        for t in S:
            for b, _, _ in t: n[b] = n.get(b, 0) + 1
        H = huffman(n); bits = np.full(256, 14.); bits[list(H)] = list(H.values())
        order = sorted(H, key=lambda b: (H[b], b)); word, c, l = {}, 0, H[order[0]]
        for b in order: c <<= H[b] - l; l = H[b]; word[b] = format(c, '0%db' % l); c += 1
        G = [''.join(word[b] + (format(v, '0%db' % m) if m else '') for t in S[g:g + GROUP] for b, v, m in t) for g in range(0, len(S), GROUP)]
        G = [int(g + '0' * (-len(g) % 8), 2).to_bytes((len(g) + 7) // 8, 'big') for g in G]; many = [sum(x == k for x in H.values()) for k in range(1, 16)]
        at = 16 + len(H) + 2 * len(G) + np.cumsum([0] + [len(g) for g in G]); size = int(at[-1]) + 3; size += -size % 16
        if size <= max(budget, 0) and size < 65536 and (best is None or i < 11 or size <= len(best[0])):
            best = (bytes(many + [len(H)] + order) + b''.join(int(a).to_bytes(2, 'little') for a in at[:-1]) + b''.join(G), L, (s, sc)); best = (best[0] + bytes(size - len(best[0])),) + best[1:]; hi = s
        elif i < 11: lo = s
        if i == 10 and not best: sys.exit('it does not fit: raise --kb or lower --size')
    b, L, step = best; n = h * w // 64; x = (np.arange(16) + .5) / 2; out = []
    B = np.cos(np.pi * np.outer(x, np.arange(8)) / 8) * np.where(np.arange(8) == 0, np.sqrt(1 / 8), .5)   # the half-size colours, read at full size
    for i, l in enumerate((L[:n], L[n:n + n // 4], L[n + n // 4:])):
        r = np.zeros((len(l), 8, 8)); r[:, DOWN, ACROSS] = l * step[i > 0] * STEPS[i > 0]; out.append(untile(B @ r @ B.T, h, w, 16) if i else untile(DCT.T @ r @ DCT, h, w))
    return np.frombuffer(b, '<i4').reshape(-1, 4), step, mid, ax, np.clip(np.stack(out, 2) @ ax + mid, 0, 1)


num = lambda x: ('%.6f' % x).rstrip('0')
rows = lambda c, k=6: ',\n'.join(','.join('ivec4(%d,%d,%d,%d)' % tuple(r) for r in c[i:i + k]) for i in range(0, len(c), k))
def quant(): return ',\n'.join('ivec4(%s)' % ','.join(map(str, np.frombuffer(bytes(q + q[-1:]), '<i4'))) for q in QUANT)
def zigzag(): return rows(np.frombuffer(np.array([v | u << 3 for u, v in ZZ], np.uint8).tobytes(), '<i4').reshape(-1, 4), 4)


def glsl(name, v, step, mid, ax, h, w):
    f3 = lambda a: 'vec3(' + ', '.join(map(num, a)) + ')'; n = (len(v) + 127) // 128
    return '''// ── MINI-JPEG, THE PICTURE ── %s: %d x %d pixels in %d ivec4 (%.1f KB), written by jpeg_to_ivec4.py. minijpeg.glsl goes below it.
const ivec2 JPG_SIZE = ivec2(%d, %d);
const vec2 JPG_STEP = vec2(%s);             // how strong a mean of level 1 is: the brightness, the colours
const vec3 JPG_MID = %s;                    // the picture's mean colour, its own brightness axis, its two colour axes
const vec3 JPG_LIGHT = %s, JPG_COL1 = %s, JPG_COL2 = %s;
%s
ivec4 jpgData(int i)
{
%s
}
''' % (name, w, h, len(v), v.nbytes / 1000, w, h, ', '.join(map(num, step)), f3(mid), f3(ax[0]), f3(ax[1]), f3(ax[2]),
       '\n'.join('const ivec4 JPG%d[%d] = ivec4[](\n%s);' % (i, len(v[128 * i:128 * i + 128]), rows(v[128 * i:128 * i + 128])) for i in range(n)),
       '\n'.join(('    return JPG%d[i%s];' if i == n - 1 else '    if (i < ' + str(128 * i + 128) + ') return JPG%d[i%s];') % (i, ' - %d' % (128 * i) if i else '') for i in range(n)))


HOLD = '''
// unpacked once, on iFrame 0; after that this buffer carries it along (iChannel0 = this buffer itself)
void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    ivec2 p = ivec2(fragCoord);
    if (iFrame == 0) fragColor = vec4(all(lessThan(p, JPG_SIZE)) ? jpgPixel(ivec2(p.x, JPG_SIZE.y - 1 - p.y)) : vec3(0.), 1.);
    else fragColor = texelFetch(iChannel0, p, 0);
}
'''
SHOW = '''// the picture Buffer A unpacked (iChannel0 = Buffer A), as large as fits, enlarged with a sharp filter (Catmull-Rom: 4 x 4 pixels)
const ivec2 S = ivec2(%d, %d);

vec4 weights(float f) { return .5*vec4(f*(f*(2. - f) - 1.), f*f*(3.*f - 5.) + 2., f*(f*(4. - 3.*f) + 1.), f*f*(f - 1.)); }

void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    vec2 u = (fragCoord - .5*iResolution.xy) / min(iResolution.x/float(S.x), iResolution.y/float(S.y)) + .5*vec2(S);
    fragColor = vec4(0., 0., 0., 1.);
    if (any(lessThan(u, vec2(0.))) || any(greaterThan(u, vec2(S)))) return;
    ivec2 i = ivec2(floor(u - .5));  vec4 X = weights(fract(u.x - .5)), Y = weights(fract(u.y - .5));
    for (int k = 0; k < 16; k++)
        fragColor.rgb += X[k & 3]*Y[k >> 2]*texelFetch(iChannel0, clamp(i + ivec2(k & 3, k >> 2) - 1, ivec2(0), S - 1), 0).rgb;
}
'''


def demo(name, picture, decoder, w, h):
    s = dict(filter='linear', wrap='clamp', vflip='true', srgb='false', internal='byte')
    a = dict(id='4dXGR8', filepath='/media/previz/buffer00.png', previewfilepath='/media/previz/buffer00.png', type='buffer', channel=0, sampler=s, published=1)
    return {'ver': '0.1', 'info': {'id': '-1', 'date': '0', 'viewed': 0, 'name': 'Mini-JPEG in GLSL: ' + name, 'username': '', 'likes': 0, 'published': 0, 'flags': 32,
            'description': 'A picture kept in the code as a small JPEG (8x8 cosine tiles, zigzag, half-size colours, Huffman codes) in ivec4 tables, unpacked once on iFrame 0.',
            'usePreview': 0, 'tags': ['jpeg', 'dct', 'huffman', 'compression'], 'hasliked': 0, 'parentid': '', 'parentname': ''},
            'renderpass': [{'inputs': [a], 'outputs': [{'id': '4dfGRr', 'channel': 0}], 'code': SHOW % (w, h), 'name': 'Image', 'description': '', 'type': 'image'},
                           {'inputs': [a], 'outputs': [{'id': '4dXGR8', 'channel': 0}], 'code': picture + '\n' + decoder + HOLD, 'name': 'Buffer A', 'description': '', 'type': 'buffer'}]}


def load(path, size, crop=(0, 0, 1, 1)):
    im = Image.open(path).convert('RGB'); W, H = im.size
    im = im.crop([int(round(v * (W, H)[i % 2])) for i, v in enumerate(crop)]); W, H = im.size; k = size / max(W, H)
    return np.asarray(im.resize([max(16, 16 * int(round(v * k / 16))) for v in (W, H)], Image.LANCZOS), float) / 255


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('picture'); ap.add_argument('out'); ap.add_argument('--size', type=int, default=256); ap.add_argument('--kb', type=float, default=9.)
    ap.add_argument('--crop', default='0,0,1,1'); ap.add_argument('--demo'); o = ap.parse_args()
    P = load(o.picture, o.size, [float(x) for x in o.crop.split(',')]); h, w = P.shape[:2]
    v, step, mid, ax, img = pack(P, o.kb * 1000); name = os.path.splitext(os.path.basename(o.picture))[0]
    text = glsl(name, v, step, mid, ax, h, w); open(o.out, 'w', encoding='utf-8').write(text)
    print('%s: %d x %d, %d ivec4 = %.1f KB of data (%.0f : 1), %.1f KB of GLSL, %.1f dB against the picture' % (o.out, w, h, len(v), v.nbytes / 1000, w * h * 3 / v.nbytes, len(text) / 1000, 10 * np.log10(1 / max(np.mean((img - P) ** 2), 1e-12))))
    if o.demo:
        dec = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'minijpeg.glsl'), encoding='utf-8').read()
        json.dump(demo(name, text, dec, w, h), open(o.demo, 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print(o.demo + ': a Shadertoy import file that shows it')
    if os.environ.get('MINIJPEG_CHECK'): np.save(os.environ['MINIJPEG_CHECK'], img)
