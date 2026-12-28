"""Bakes the ASCII eye into sprite sheets and writes the Mermaid block into README.md.

    python3 eye/build.py          best compression, about 1.5 minutes
    python3 eye/build.py --fast   a few seconds, bigger files

GitHub renders Mermaid in a live frame and lets a diagram carry its own CSS, so an
invisible grid of cells with :hover can pick the gaze frame under the cursor. No JS.
"""
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import eye as E

ROOT = Path(__file__).resolve().parent.parent
URL = 'https://raw.githubusercontent.com/sannder01/sannder01/main/assets'
ENC = dict(lossless=True, quality=20, method=1) if '--fast' in sys.argv else dict(lossless=True, quality=100, method=6)

W, H, CW, CH = 846, 440, 6, 8      # panel and character cell, px (846 = README width on a profile)
NX, NY = 13, 7                     # baked gaze directions
HX, HY = 39, 21                    # hover grid
YAW, PITCH, LID = .56, .44, .70
BLINK = [.52, .30, .12, .02]       # lid opening while the eye closes
PAGE = '#0d1117'                   # GitHub dark background
BG = np.array([int(PAGE[i:i + 2], 16) for i in (1, 3, 5)])
M = 2                              # largest whole-character nudge between two baked frames


class Look(E.Cfg):
    scale = .92
    env, iris, vein = (.96, .42, .54), (1., .40, .54), (.80, .26, .40)
    seal_col, seal_in, pat_col, sclera = (1., .95, .965), (.93, .45, .57), (1., .72, .79), (.98, .92, .94)
    fade = .95
    iris_lo, pupil_gain, iris_gain, prox_gain = .60, 1.02, 1.05, .16
    seal_size, seal_glow = .106, .35


def kmeans(x, k, it=14):
    rng = np.random.default_rng(3)
    x = x[rng.choice(len(x), min(len(x), 24000), False)].astype(np.float32)
    c = x[rng.choice(len(x), k, False)].copy()
    for _ in range(it):
        a = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = x[a == j].mean(0)
    return c[np.argsort(c.sum(1))]


def snap(rgb, pal):
    d = ((rgb.reshape(-1, 1, 3).astype(np.float32) - pal[None]) ** 2).sum(-1).argmin(1)
    return pal[d].reshape(rgb.shape)


def grow(h):
    out = np.zeros_like(h)
    for dy in range(-M, M + 1):
        for dx in range(-M, M + 1):
            out |= np.roll(np.roll(h, dy, 0), dx, 1)
    return out


def big(m):
    return np.repeat(np.repeat(m, CH, 0), CW, 1)


def petals():
    """Seamless tile of falling petals in the palette of sakura-samurai.gif."""
    rng = np.random.default_rng(11)
    tones = [((246, 174, 188), (225, 104, 130), (189, 65, 98)), ((189, 65, 98), (111, 34, 61), (92, 34, 52))]
    tile, spots = np.zeros((H, W, 4), np.uint8), []
    while len(spots) < 17:
        q = rng.uniform((0, 0), (W, H))
        if all(np.hypot((q[0] - o[0] + W / 2) % W - W / 2, (q[1] - o[1] + H / 2) % H - H / 2) > 118 for o in spots):
            spots.append(q)
    for n, (px, py) in enumerate(spots):
        far = n % 3 == 0
        a, ang = (2.6 if far else rng.uniform(3.6, 5.4)), rng.uniform(0, np.pi * 2)
        b = a * rng.uniform(.48, .66)
        for y in range(-8, 9):
            for x in range(-8, 9):
                u, v = x * np.cos(ang) + y * np.sin(ang), -x * np.sin(ang) + y * np.cos(ang)
                notch = u < -a * .55 and abs(v) < .7 and not far
                if (u / a) ** 2 + (v / (b * (1 - .32 * (u / a)))) ** 2 < 1 and not notch:
                    k = 0 if v < -b * .15 else 1 if v < b * .45 else 2
                    tile[(int(py) + y) % H, (int(px) + x) % W] = (*tones[int(far)][k], 255)
    return tile


def bake():
    E.set_cell(CW, CH)
    font = E.load_bdf(Path(__file__).with_name('6x10.bdf'))
    e = E.Eye(W // CW, H // CH, Look)
    yaws = np.arcsin(np.linspace(-np.sin(YAW), np.sin(YAW), NX))
    pits = np.arcsin(np.linspace(-np.sin(PITCH), np.sin(PITCH), NY))

    # Lids: one frame per vertical gaze, then the blink. The eye opening is transparent.
    skins = []
    for p, lid in [(p, LID) for p in pits] + [(0., b) for b in BLINK]:
        rgb, hole, _ = e.skin(p, lid)
        rgb = e.post(rgb)
        idx = e.chars(rgb)
        idx[[0, 1, -2, -1]] = 0     # keeps neighbours from bleeding in when the panel is scaled
        skins.append((idx, rgb, hole, e.shadow(p, lid)))
    hole = np.any([s[2] for s in skins], 0)
    rr, cc = np.where(hole.any(1))[0], np.where(hole.any(0))[0]
    r0, r1 = max(rr[0] - M, 0), min(rr[-1] + M, H // CH - 1)
    c0, c1 = max(cc[0] - M, 0), min(cc[-1] + M, W // CW - 1)
    bw, bh = int(c1 - c0 + 1) * CW, int(r1 - r0 + 1) * CH

    # Eyeball: NX x NY gaze directions, only the characters the lids can reveal.
    balls = []
    for p in pits:
        for y in yaws:
            _, _, pupil, threat = e.gaze(y / YAW, p / PITCH)
            rgb = e.post(e.ball(y, p, pupil, LID, threat * .5, shade_lids=False))
            balls.append((e.chars(rgb)[r0:r1 + 1, c0:c1 + 1], rgb[r0:r1 + 1, c0:c1 + 1]))
    pal_b = kmeans(np.concatenate([b[1][b[0] > 0] for b in balls[::5]]), 20)
    pal_s = kmeans(np.concatenate([s[1][s[0] > 0] for s in skins]), 14)
    seen = [grow(skins[i][2])[r0:r1 + 1, c0:c1 + 1] for i in range(NY)]
    sheet = np.empty((bh * NY, bw * NX, 3), np.uint8)
    for i, (idx, rgb) in enumerate(balls):
        r, c = divmod(i, NX)
        sheet[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw] = E.raster(np.where(seen[r], idx, 0), snap(rgb, pal_b), font, BG)

    strip = []
    for idx, rgb, h, sh in skins:
        im = np.dstack([E.raster(idx, snap(rgb, pal_s), font, BG), np.full((H, W), 255, np.uint8)])
        hb, ab = big(h), big(np.round((1 - (.22 + .78 * sh)) * 5) / 5)
        im[hb] = np.concatenate([np.broadcast_to(BG, (hb.sum(), 3)), (ab[hb] * 255).astype(int)[:, None]], 1)
        im[hb & (ab == 0)] = 0
        strip.append(im)

    jobs = {'eye-gaze': sheet, 'eye-lids': np.concatenate(strip, 0), 'petals': petals()}
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda kv: Image.fromarray(kv[1]).save(ROOT / f'assets/{kv[0]}.webp', **ENC), jobs.items()))

    def axis(n, vmax, angles, step):
        """Hover cell -> nearest baked frame plus a nudge in whole characters."""
        unit, out = H / 2 * Look.scale * 1.18, []
        for h in range(n):
            want, have = unit * np.sin(((h + .5) / n * 2 - 1) * vmax), unit * np.sin(angles)
            f = int(np.abs(have - want).argmin())
            out.append((f, int(round((want - have[f]) / step))))
        return out

    return dict(bw=bw, bh=bh, bx=int(c0) * CW, by=int(r0) * CH, cols=axis(HX, YAW, yaws, CW), rows=axis(HY, PITCH, pits, CH))


# Life without a cursor: (seconds, gaze column, gaze row, nudge x, nudge y)
IDLE = [(1.5, 6, 3), (.35, 6, 3, 1, 0), (1.0, 6, 3),
        (.05, 5, 3), (.05, 3, 4), (.05, 2, 4), (1.2, 1, 4), (.3, 1, 4, 1, 0), (.7, 1, 4),
        (.05, 3, 4), (.05, 5, 3), (.05, 8, 3), (.05, 10, 2), (1.4, 11, 2), (.3, 11, 2, -1, 0), (.6, 11, 2),
        (.05, 9, 2), (.05, 7, 3), (1.3, 6, 4), (.05, 6, 3), (.05, 5, 2), (1.1, 4, 1), (.3, 4, 1, 0, 1), (.5, 4, 1),
        (.05, 5, 1), (.05, 7, 1), (1.2, 9, 1), (.05, 8, 2), (.05, 7, 3), (.9, 6, 3)]
BLINK_LOOP, BLINK_AT, BLINK_STEP = 6.4, (2.6, 5.6, 6.0), .032


def block(m):
    """Mermaid source: one text node, two nested divs, HX x HY empty cells."""
    total, t, gaze = sum(k[0] for k in IDLE), 0, ''
    for k in IDLE:
        x, y, u, v = (*k[1:], 0, 0)[:4]
        gaze += f'{100 * t / total:.4g}%{{--x:{x};--y:{y};--u:{u};--v:{v}}}'
        t += k[0]
    n = len(BLINK)
    lids = '0%{--b:initial}'
    for at in BLINK_AT:
        for i, s in enumerate([*range(NY, NY + n), *range(NY + n - 1, NY - 1, -1), 'initial']):
            lids += f'{100 * (at + i * BLINK_STEP) / BLINK_LOOP:.4g}%{{--b:{s}}}'

    css = [
        '.node rect{fill:none;stroke:none;filter:none}',
        'foreignObject{overflow:visible}',
        # .q: lids over eyeball. Idle values come from @keyframes, hover values override them.
        f'.q{{width:{W}px;height:{H}px;margin:-4px;border-radius:6px;--o:0px;background-color:{PAGE};'
        f'background-image:url({URL}/eye-lids.webp),url({URL}/eye-gaze.webp);'
        f'background-position:var(--o) calc(var(--k,var(--b,var(--t,var(--y))))*-{H}px),'
        f'calc({m["bx"]}px + var(--o) + var(--m,var(--u))*{CW}px - var(--l,var(--x))*{m["bw"]}px) '
        f'calc({m["by"]}px + var(--n,var(--v))*{CH}px - var(--t,var(--y))*{m["bh"]}px);'
        f'animation:g {total:g}s step-end infinite,b {BLINK_LOOP}s step-end infinite}}',
        # .w: petals and the hover grid.
        f'.w{{display:grid;grid-template:repeat({HY},1fr)/repeat({HX},1fr);height:{H}px;'
        f'background-image:url({URL}/petals.webp);animation:p 26s steps(282) infinite}}',
        f'@keyframes p{{to{{background-position:-{W}px {2 * H}px}}}}',
        f'.q:active{{--k:{NY + n - 1}}}',
        # Paint-only tweaks: the frame is still narrow while Mermaid measures it, so never resize here.
        '@media (min-width:800px){.q,.w{image-rendering:pixelated}}',
        '@media (max-width:500px){.q{--o:-100px}}',
    ]
    for i, (f, s) in enumerate(m['cols'], 1):
        css.append(f'.q:has(i:nth-child({HX}n+{i}):hover){{--l:{f};--m:{s}}}')
    for r, (f, s) in enumerate(m['rows']):
        css.append(f'.q:has(i:nth-child(n+{r * HX + 1}):nth-child(-n+{(r + 1) * HX}):hover){{--t:{f};--n:{s}}}')
    css += [f'@keyframes g{{{gaze}}}', f'@keyframes b{{{lids}}}']
    rules = '\n'.join('    ' + c for c in css)
    return f'''```mermaid
---
config:
  flowchart:
    padding: 0
    diagramPadding: 0
    wrappingWidth: 900
  themeCSS: |
{rules}
---
flowchart LR
  accDescr: ASCII eye with a sakura blossom in the pupil, it follows the cursor
  e@{{shape: text, label: "<div class='q'><div class='w'>{'<i></i>' * (HX * HY)}</div></div>"}}
```'''


if __name__ == '__main__':
    code = block(bake())
    readme = ROOT / 'README.md'
    text = readme.read_text(encoding='utf-8')
    text = re.sub(r'(<!-- eye:start -->\n).*?(\n<!-- eye:end -->)', lambda m: m[1] + code + m[2], text, flags=re.S)
    readme.write_text(text, encoding='utf-8')
    print('ok,', len(code), 'characters of 50000 allowed by GitHub')
