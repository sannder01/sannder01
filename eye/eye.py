# Procedural ASCII eye. Port of the renderer from excepterr/asciieye (MIT).
import numpy as np

RAMP = " .,:;!/|\\~+-=?*#%@MW&8$"
CELL_W, CELL_H = 6, 10


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-8), 0, 1)
    return t * t * (3 - 2 * t)


def noise(x, y, seed):
    n = (np.sin(x * 2.3 + y * 3.1 + seed) * .45
         + np.cos(x * 5.7 - y * 4.9 + seed * 1.6) * .30
         + np.sin(x * 13.1 + y * 11.7 - seed * 2.1) * .15
         + np.cos(x * 27.3 - y * 23.9 + seed * .7) * .10)
    return .5 + .5 * n


def texture(size=384):
    a = np.arange(size) / (size - 1)
    u, v = np.meshgrid(a, a)
    du, dv = u - .5, v - .5
    rad, ang = np.hypot(du, dv), np.arctan2(dv, du)
    n1, n2, n3 = noise(u * 6.5, v * 6.5, 1.3), noise(u * 14, v * 14, 3.7), noise(u * 29, v * 29, 7.1)
    fbm = .52 * n1 + .32 * n2 + .16 * n3
    rays = (.48 * np.abs(np.sin(ang * 8 + n1 * 1.4)) ** 3
            + .36 * np.abs(np.cos(ang * 15 - rad * 18)) ** 4
            + .28 * np.abs(np.sin(ang * 27 + np.sin(rad * 22) * 1.8)) ** 2)
    ip = np.clip(.28 + .52 * fbm + .42 * rays - .38 * np.exp(-((rad - .17) ** 2) / .008), 0, 1)
    ir, ig, ib = np.clip(.42 + .58 * ip, 0, 1), np.clip((ip - .24) * 1.05, 0, 1), np.clip((ip - .22) * 1.08, 0, 1)
    cheek = np.exp(-((u - .26) ** 2 / .08 + (v - .78) ** 2 / .06)) * .42
    brow = np.exp(-((u - .72) ** 2 / .10 + (v - .22) ** 2 / .05)) * .24
    sv = np.clip(fbm * .88 + cheek + brow - .16, 0, 1)
    sr, sg, sb = np.clip(sv * 1.12, 0, 1), np.clip((sv - .28) * 1.25, 0, 1), np.clip((sv - .26) * 1.25, 0, 1)
    m = smooth(.38, .30, rad)
    return np.stack([ir * m + sr * (1 - m), ig * m + sg * (1 - m), ib * m + sb * (1 - m)], -1)


def blossom(size=256, w0=.335, gap=1.):
    """Five-petal sakura used as the seal inside the pupil: (mask, glow, radius)."""
    a = (np.arange(size) + .5) / size * 2 - 1
    x, y = np.meshgrid(a, a)
    r = np.hypot(x, y)
    th = np.arctan2(x, -y)
    d = th - np.round(th / (2 * np.pi / 5)) * 2 * np.pi / 5
    px, py = r * np.sin(d), r * np.cos(d)
    t = np.clip((py - .10) / .90, 0, 1)
    w = w0 * np.sin(np.pi * t ** 1.35) ** .62
    petal = (np.abs(px) < w * gap) & (py > .13) & (py < 1)
    notch = (py > .80) & (np.abs(px) < (py - .78) * .55)
    m = (petal & ~notch).astype(float)
    g = m.copy()
    k1 = np.ones(23) / 23
    for _ in range(3):
        g = np.apply_along_axis(lambda q: np.convolve(q, k1, 'same'), 0, g)
        g = np.apply_along_axis(lambda q: np.convolve(q, k1, 'same'), 1, g)
    return m, g, r


class Cfg:
    scale = .85
    off = (0., 0.)
    env, iris, vein = (1., .35, .62), (1., .35, .62), (1., .38, .62)
    sclera, seal_col, pat_col = (1., 1., 1.), (1., .90, .95), (1., .60, .80)
    pat_gain, pat_tex, pat_rim = .72, .88, .78
    seal_in = (1., .90, .95)
    seal_size, seal_op, seal_glow = .104, .95, .55
    grain, vignette, fade = 1., .25, 0.
    skin_gain = 1.
    iris_lo, iris_gain, pupil_gain, prox_gain = 1., 1., 1., .46


class Eye:
    def __init__(self, cols, rows, cfg=Cfg):
        self.c, self.cols, self.rows = cfg, cols, rows
        self.tex = texture()
        self.seal, self.glow, self.srad = blossom()
        self.aspect = cols * CELL_W / CELL_H / rows
        gx, gy = np.meshgrid(np.linspace(-1, 1, cols), np.linspace(-1, 1, rows))
        self.gx, self.gy = gx, gy
        self.ax = (gx - cfg.off[0]) * self.aspect / cfg.scale
        self.ay = (gy - cfg.off[1]) / cfg.scale
        rs = 1.18
        self.nx, self.ny = self.ax / rs, self.ay / rs
        self.nz = np.sqrt(np.clip(rs * rs - self.ax ** 2 - self.ay ** 2, 0, None)) / rs
        self.noise = np.random.default_rng(666).uniform(-.06, .06, (rows, cols))

    def _tex(self, u, v):
        m = self.tex.shape[0] - 1
        return self.tex[np.clip((v * m).astype(int), 0, m), np.clip((u * m).astype(int), 0, m)]

    def _seal(self, u, v):
        n = self.seal.shape[0]
        ok = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        i, j = np.clip((v * n).astype(int), 0, n - 1), np.clip((u * n).astype(int), 0, n - 1)
        return np.where(ok, self.seal[i, j], 0), np.where(ok, self.glow[i, j], 0), self.srad[i, j]

    def lids(self, pitch, lid):
        tx = self.ax * .97 + self.ay * .20
        ty = -self.ax * .20 + self.ay * .97
        shift = pitch * .32
        arch = np.clip(1 - (tx / 1.46) ** 2, 0, 1) ** .75
        return tx, ty, -lid * .92 * arch + shift * .62, lid * .80 * arch + shift * .34

    def ball(self, yaw, pitch, pupil, lid, threat, pulse=1., shade_lids=True):
        """Colour of the eyeball for every cell, as if the lids were not there."""
        c, ax, ay = self.c, self.ax, self.ay
        tx, ty, uy, ly = self.lids(pitch, lid)
        cy, sy, cp, sp = np.cos(-yaw), np.sin(-yaw), np.cos(pitch), np.sin(pitch)
        x1 = self.nx * cy + self.nz * sy
        z1 = -self.nx * sy + self.nz * cy
        y2 = self.ny * cp - z1 * sp
        z2 = self.ny * sp + z1 * cp
        proj = .54 / np.maximum(z2 + .50, .35)
        u, v = .5 + x1 * proj, .5 + y2 * proj
        du, dv = u - .5, v - .5
        rad, ang = np.hypot(du, dv), np.arctan2(dv, du)
        outer = .34
        pr, pinv = .135 * pupil, 1 / max(pupil, .48)
        rw = np.where(rad < outer, rad * (1 + smooth(outer, .06, rad) * (pinv - 1) * .52), rad)
        t = self._tex(.5 + np.cos(ang) * rw, .5 + np.sin(ang) * rw)
        rl = t @ np.array([.30, .59, .11])
        veins = np.abs(np.sin(ang * 14 + np.sin(rad * 22) * 2.2)) ** 9 * smooth(outer, outer + .20, rad)
        spl = noise(u * 22, v * 22, 3.1)
        scratch = (np.abs(np.sin(v * 95 + np.cos(u * 12))) > .96) & (spl > .62)
        shade = np.clip(.95 - (rad - outer) * 1.15 - .18 * (1 - self.nz), .22, 1)
        vw = np.clip(veins, 0, 1)
        dark = (spl > .87) | scratch
        out = np.empty(rad.shape + (3,))
        rp = rad
        base = (np.abs(np.sin(ang * 7 + .35)) ** 10 * .85 + np.abs(np.cos(ang * 13 - .8)) ** 14 * .70
                + np.abs(np.sin(ang * 23 + rp * 18)) ** 6 * .45)
        rim = np.exp(-((rad - (outer - .055)) ** 2) / .0022) * (.45 + .85 * noise(ang * 4.5, rad * 20, 1.7))
        iw = np.clip(base * c.pat_gain + (rl > .42) * c.pat_tex + rim * c.pat_rim, 0, 1)
        fib = .42 + .58 * np.abs(np.sin(ang * 28 + np.sin(rad * 25) * 1.6))
        ic = np.clip((.52 + .55 * t[..., 0] + .38 * fib) * (1 + .45 * threat), 0, 1)
        limbal = (rad >= outer - .032) & (rad < outer + .014)
        q = np.clip((rad - pr) / (outer - pr), 0, 1)
        depth = c.iris_gain * (c.iris_lo + (1 - c.iris_lo) * np.exp(-((q - .30) / .34) ** 2))
        depth = depth * (1 - (1 - c.iris_lo) * .55 * (1 - fib) * 1.7)
        g1 = np.exp(-((ax + .18 - yaw * .45) ** 2 + (ay + .16 - pitch * .45) ** 2) / .0055)
        g2 = np.exp(-((ax - .24 - yaw * .35) ** 2 + (ay - .12 - pitch * .35) ** 2) / .0025)
        glint = np.clip(g1 + .85 * g2, 0, 1)
        m, gl, sr = self._seal(du / (2 * c.seal_size) + .5, dv / (2 * c.seal_size) + .5)
        a = m * c.seal_op * pulse
        shadow = self.shadow(pitch, lid) if shade_lids else 1.
        for k in range(3):
            scl = np.where(dark, .02, np.clip(shade * (1 - vw + vw * c.vein[k]), 0, 1) * c.sclera[k])
            irs = np.clip(np.maximum(ic * c.iris[k], iw * c.pat_col[k]), 0, 1) * depth * np.where(limbal, .20, 1)
            p = np.where(rad >= outer, scl, np.where(rad < pr, .01, irs))
            p = np.minimum(p + glint * .98, 1)
            p = p * (1 - a) + (c.seal_in[k] + (c.seal_col[k] - c.seal_in[k]) * smooth(.16, .66, sr)) * a + gl * c.seal_glow * c.env[k] * pulse
            lo = .28 if k == 0 else .16
            out[..., k] = p * (lo + (1 - lo) * shadow)
        return out

    def shadow(self, pitch, lid):
        tx, ty, uy, ly = self.lids(pitch, lid)
        return smooth(0, .14, ty - uy) * smooth(0, .06, ly - ty)

    def skin(self, pitch, lid, threat=0.):
        """Colour of the skin plus lash mask; second value marks the eye opening."""
        c, ax, ay = self.c, self.ax, self.ay
        tx, ty, uy, ly = self.lids(pitch, lid)
        inside = (ty > uy) & (ty < ly) & (np.abs(tx) < 1.46)
        kv = .5 + ay * .45 + (.72 - lid) * .22 * np.sign(ty - (uy + ly) * .5)
        t = self._tex(.5 + ax * .34, kv)
        lum = np.clip(.35 * t[..., 0] + .50 * t[..., 1] + .35 * noise(ax * 7, ay * 8, 2.4), 0, 1) * c.skin_gain
        hi, mid = lum > .62, (lum > .22) & (lum <= .62)
        out = np.empty(lum.shape + (3,))
        bse = np.clip(lum * 1.25 * (1 + .20 * threat), .25, .98)
        for k, (h0, d0) in enumerate(((.92, .03), (.88, .02), (.90, .02))):
            out[..., k] = np.where(hi, h0 * (.5 + .5 * c.env[k]), np.where(mid, bse * c.env[k], d0))
        atx = np.abs(tx)
        black = (atx < 1.46) & ((np.abs(ty - uy) < .048) | (np.abs(ty - ly) < .036))
        lu = np.sin(tx * 24 + np.sin(ty * 15) * 2.1) + .6 * np.cos(tx * 43 - ty * 10)
        black |= (atx < 1.42) & (ty <= uy + .05) & (ty > uy - .40) & (lu > .28 + (uy - ty) * 1.9)
        ll = np.sin(tx * 20 - np.cos(ty * 13) * 1.8) + .55 * np.cos(tx * 39 + ty * 9)
        black |= (atx < 1.40) & (ty >= ly - .04) & (ty < ly + .32) & (ll > .38 + (ty - ly) * 2.2)
        out[black] = (.02, .01, .01)
        return out, inside & ~black, black

    def post(self, rgb):
        c = self.c
        q = (self.gx ** 2 + self.gy ** 2) * .62
        v = 1 - c.vignette * np.clip(q, 0, 1)
        if c.fade:
            v = v * (1 - c.fade * smooth(.42, 1.02, np.hypot(self.gx, self.gy * .92)))
        return np.clip(rgb * v[..., None], 0, 1)

    def chars(self, rgb):
        d = np.clip(rgb.max(-1) + self.noise * self.c.grain * .6, 0, 1)
        n = len(RAMP) - 1
        return np.where(d > .10, np.minimum((d * n).astype(int), n), 0)

    def gaze(self, mx, my, click=0.):
        """Engine rules: cursor position -> yaw, pitch, pupil, threat."""
        yaw, pitch = np.clip(mx * .56, -.62, .62), np.clip(my * .44, -.46, .46)
        prox = np.clip(1 - np.hypot(mx, my) / .85, 0, 1)
        return yaw, pitch, np.clip((1.12 - self.c.prox_gain * prox - .25 * click) * self.c.pupil_gain, .35, 2.2), min(prox * .85 + click * .9, 1.6)


def set_cell(w, h):
    global CELL_W, CELL_H
    CELL_W, CELL_H = w, h


def load_bdf(path, top=0):
    """Glyph bitmaps for RAMP as a (n, CELL_H, CELL_W) boolean array."""
    font, enc, bbx, rows, asc = {}, None, None, None, 8
    for line in open(path, encoding='latin-1'):
        p = line.split()
        if not p:
            continue
        if p[0] == 'FONT_ASCENT':
            asc = int(p[1])
        elif p[0] == 'ENCODING':
            enc = int(p[1])
        elif p[0] == 'BBX':
            bbx = list(map(int, p[1:5]))
        elif p[0] == 'BITMAP':
            rows = []
        elif p[0] == 'ENDCHAR':
            font[enc], rows = (bbx, rows), None
        elif rows is not None:
            rows.append(p[0])
    out = np.zeros((len(RAMP), CELL_H, CELL_W), bool)
    for i, ch in enumerate(RAMP):
        (w, h, x0, y0), bits = font[ord(ch)]
        for r, hx in enumerate(bits):
            val, n = int(hx, 16), len(hx) * 4
            for k in range(w):
                y, x = asc - (y0 + h) + r - top, x0 + k
                if val >> (n - 1 - k) & 1 and 0 <= y < CELL_H and 0 <= x < CELL_W:
                    out[i, y, x] = True
    return out


def raster(idx, rgb, glyphs, bg):
    """Cells -> pixels. rgb is float 0..1, bg is a colour tuple 0..255."""
    rows, cols = idx.shape
    g = glyphs[idx].transpose(0, 2, 1, 3).reshape(rows * CELL_H, cols * CELL_W)
    col = np.repeat(np.repeat((rgb * 255).astype(np.uint8), CELL_H, 0), CELL_W, 1)
    img = np.empty(col.shape, np.uint8)
    img[:] = bg
    img[g] = col[g]
    return img
