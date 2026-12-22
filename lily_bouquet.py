"""باقة ليلي وورد ثلاثية الأبعاد مع فراشة
التشغيل: python3 lily_bouquet.py    (ESC خروج ، R إعادة)"""
import math, os, sys
import numpy as np
import pygame

W, ART_H, CODE_H, CELL = 540, 660, 220, 3
GOLDEN = math.pi*(3 - math.sqrt(5))
rng = np.random.default_rng(5)
P, C = [], []


def smooth(a, b, x):
    t = np.clip((x - a)/(b - a), 0, 1)
    return t*t*(3 - 2*t)


def mix(a, b, f):
    f = np.asarray(f, dtype=float)[..., None]
    return np.asarray(a, float)*(1 - f) + np.asarray(b, float)*f


def add(pos, color):
    pos = np.asarray(pos, float).reshape(-1, 3)
    P.append(pos)
    C.append(np.broadcast_to(np.asarray(color, float).reshape(-1, 3), pos.shape).copy())


def frame(axis):
    """ثلاثة محاور متعامدة، الأخير باتجاه الزهرة"""
    z = axis/np.linalg.norm(axis)
    x = np.cross([0.0, 0.0, 1.0] if abs(z[2]) < .9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def lily(center, axis, size, spin):
    f = frame(axis)
    s, u = np.meshgrid(np.linspace(0, 1, 90), np.linspace(-1, 1, 46))
    for k in range(6):
        a = spin + k*math.tau/6
        wide = (.30 if k % 2 else .22)*np.sin(np.pi*s**.8)**.9
        r = size*(.04 + s*.96)
        side = size*u*wide
        h = size*(.55*np.sin(s*2.2) - .42*s**3 + .13*u*u*(1 - s) + (.04 if k % 2 else 0))
        local = np.stack([r*np.cos(a) - side*np.sin(a), r*np.sin(a) + side*np.cos(a), h], -1)
        col = mix((168, 16, 78), (228, 82, 134), smooth(.1, .6, s))
        col = mix(col, (255, 232, 236), np.maximum(smooth(.5, 1.0, np.abs(u)), smooth(.82, 1, s)))
        col = mix(col, (255, 205, 215), (np.abs(u) < .07)*(1 - s))
        spots = (rng.random(s.shape) < .08) & (s > .12) & (s < .62) & (np.abs(u) < .65)
        col[spots] = (96, 0, 42)
        col = col*(.78 + .22*s + .05*np.sin(u*14))[..., None]
        add(center + local @ f, col)
    for k in range(6):                                       # الأسدية
        a = spin + k*math.tau/6 + .5
        t = np.linspace(0, 1, 70)[:, None]
        end = np.array([math.cos(a)*.34, math.sin(a)*.34, .78])*size
        path = t*end + np.array([0, 0, .25*size])*np.sin(t*math.pi)
        for off in (0, .012):
            add(center + (path + off) @ f, (216, 232, 160))
        tip = end + rng.normal(0, 1, (90, 3))*size*np.array([.045, .018, .018])
        add(center + tip @ f, (178, 66, 14))


def rose(center, axis, size, light, dark):
    f = frame(axis)
    s, u = np.meshgrid(np.linspace(.15, 1, 40), np.linspace(-1, 1, 44))
    for k in range(17):
        q = k/16
        a = GOLDEN*k + u*(1.25 - .45*q)
        lean = .12 + 1.0*q**1.2
        reach = size*(.45 + .65*q)*s*(1 - .18*u*u*s)
        r = size*.04 + reach*np.sin(lean) + size*.12*q*s**6
        h = reach*np.cos(lean) - size*.25*q
        local = np.stack([r*np.cos(a), r*np.sin(a), h], -1)
        col = mix(dark, light, smooth(.3, 1, s)*(.6 + .4*q))*(.8 + .2*s)[..., None]
        add(center + local @ f, col)


def leaf(center, axis, size):
    f = frame(axis)
    s, u = np.meshgrid(np.linspace(0, 1, 50), np.linspace(-1, 1, 24))
    local = np.stack([u*np.sin(np.pi*s)*.22, s - .2, .18*s*s + .05*np.abs(u)], -1)*size
    add(center + local @ f, mix((24, 62, 34), (76, 124, 62), s*(1 - .5*np.abs(u))))


DOME = np.array([0.0, .25, 0.0])


def build():
    n = 34
    kinds = ["lily" if i % 4 == 0 else "rose" for i in range(n)]
    for i in range(n):
        y = 1 - (i + .5)/n*.93                               # قبة فيبوناتشي
        a = i*GOLDEN
        d = np.array([math.cos(a)*math.sqrt(1 - y*y), y, math.sin(a)*math.sqrt(1 - y*y)])
        pos = DOME + d*np.array([1.3, 1.05, 1.3])
        if kinds[i] == "lily":
            lily(pos + d*.14, d + [0, .15, 0], .66, rng.random()*6)
        else:
            light, dark = [((232, 130, 140), (128, 30, 58)), ((236, 208, 170), (150, 98, 72)),
                           ((214, 110, 112), (110, 36, 46))][i % 3]
            rose(pos - d*.08, d + [0, .2, 0], .37, light, dark)
        leaf(pos - d*.3, rng.normal(0, 1, 3)*.6 + d, .7)

    a, q = np.meshgrid(np.linspace(0, math.tau, 620), np.linspace(0, 1, 230))   # ورق التغليف
    wave = np.abs((a/math.tau*11) % 1*2 - 1)
    r = .2 + 1.4*q**.85 + .07*q*np.sin(a*22)
    y = -1.75 + 1.95*q + .34*q**6*wave
    col = mix((132, 62, 84), (226, 156, 170), .25 + .5*q + .25*wave)
    col = mix(col, (255, 224, 230), smooth(.965, 1, q))
    add(np.stack([r*np.sin(a), y, r*np.cos(a)], -1), col)
    a, q = np.meshgrid(np.linspace(0, math.tau, 360), np.linspace(0, 1, 90))    # الذيل السفلي
    r = .2 + .55*q + .05*q*np.sin(a*14)
    add(np.stack([r*np.sin(a), -1.75 - .7*q, r*np.cos(a)], -1),
        mix((150, 76, 96), (222, 150, 166), .5 + .5*np.sin(a*14)))

    t, w = np.meshgrid(np.linspace(0, math.tau, 260), np.linspace(-1, 1, 22))   # الشريطة
    white = (240, 232, 218)
    for front in (1, -1):
        for side in (-1, 1):
            x = side*.3*(1 - np.cos(t))
            y = -1.75 + side*0 + .17*np.sin(t) + w*.07
            z = front*(.3 + .03*np.sin(t))
            add(np.stack([x, y, np.broadcast_to(z, x.shape)], -1),
                mix((168, 154, 140), white, .6 + .4*np.cos(t)))
            v = np.linspace(0, 1, 260)[None, :]*np.ones((22, 1))
            add(np.stack([side*(.06 + .36*v) + w*.08, -1.8 - .72*v, front*(.34 + .18*v)*np.ones_like(v)], -1),
                mix(white, (182, 166, 150), v*.6))
    pos, col = np.concatenate(P), np.concatenate(C)
    pos += rng.normal(0, .004, pos.shape)
    keep = rng.random(len(pos)) < .22                         # تخفيف النقاط = سرعة
    pos, col = pos[keep].astype(np.float32), col[keep].astype(np.float32)
    delay = np.clip((pos[:, 1] + 2.5)/4.6, 0, 1)*2.6 + rng.random(len(pos))*.6
    scatter = rng.normal(0, 1, pos.shape)*[1.2, .5, 1.2] + [-2.5, -.6, 0]
    return pos, col, delay.astype(np.float32), scatter.astype(np.float32)


def butterfly(t):
    s, u = np.meshgrid(np.linspace(0, 1, 34), np.linspace(0, 1, 34))
    flap = .25 + 1.0*abs(math.sin(t*7))
    center = np.array([math.sin(t*.55)*1.7, 1.25 + .35*math.sin(t*1.3), 1.0 + math.cos(t*.55)*.6])
    pts, cols = [], []
    for side in (-1, 1):
        ang = -1.0 + u*2.2
        r = s*(.30 + .22*np.abs(np.cos(ang*1.7)))
        x = side*r*np.cos(ang)*math.cos(flap)
        y = r*np.sin(ang)
        z = r*np.cos(ang)*math.sin(flap)
        col = mix((20, 60, 190), (80, 190, 255), s)
        col = mix(col, (8, 10, 30), smooth(.82, .95, s))
        col[(s > .9) & (np.sin(u*40) > .7)] = (245, 250, 255)
        pts.append((center + np.stack([x, y, z], -1)).reshape(-1, 3))
        cols.append(col.reshape(-1, 3))
    return np.concatenate(pts), np.concatenate(cols)


def render(scene, t):
    pos, col, delay, scatter = scene
    k = smooth(0, 1.4, t - delay)
    p = pos + scatter*(1 - k)[:, None]
    shown = k > .02
    bp, bc = butterfly(t)
    p = np.concatenate([p[shown], bp.astype(np.float32)])
    c = np.concatenate([col[shown], bc.astype(np.float32)])

    yaw, tilt = t*.35, .38
    x = p[:, 0]*math.cos(yaw) + p[:, 2]*math.sin(yaw)
    z = -p[:, 0]*math.sin(yaw) + p[:, 2]*math.cos(yaw)
    y = p[:, 1]*math.cos(tilt) - z*math.sin(tilt)
    z = p[:, 1]*math.sin(tilt) + z*math.cos(tilt)

    close = float(smooth(6, 8, t)*(1 - smooth(11, 13, t)))       # تقريب الكاميرا
    gw, gh = W//CELL, ART_H//CELL
    per = 7/(7 - z)
    scale = gw/3.9*(1 + .45*close)
    sx = (gw/2 + x*per*scale).astype(int)
    sy = (gh*.46 - (y + .1 - .45*close)*per*scale).astype(int)
    ok = (sx >= 0) & (sx < gw - 3) & (sy >= 0) & (sy < gh - 3)
    depth = ((z[ok] + 8)*4000).astype(np.uint16)
    order = np.argsort(depth, kind="stable")                                    # البعيد أولاً
    sx, sy = sx[ok][order], sy[ok][order]
    c = np.clip(c[ok][order]*np.clip(.76 + .17*z[ok][order], .4, 1.12)[:, None], 0, 255)

    # مفتاح = العمق ثم اللون ، وأكبر قيمة هي الأقرب للكاميرا
    rgb = c.astype(np.int64)
    key = (depth[order].astype(np.int64) << 24) | (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    buf = np.zeros(gw*gh, np.int64)
    buf[sx*gh + sy] = key
    buf = buf.reshape(gw, gh)
    for _ in range(2 if close > .4 else 1):                     # تكبير النقاط لسد الفراغات
        for axis in (0, 1):
            buf = np.maximum(buf, np.roll(buf, 1, axis))
    img = np.stack([(buf >> 16) & 255, (buf >> 8) & 255, buf & 255], -1).astype(np.uint8)
    big = img.repeat(CELL, 0).repeat(CELL, 1)
    big[1::4, 1::2] = (big[1::4, 1::2]*.6).astype(np.uint8)      # ملمس الغرز
    big[3::4, 0::2] = (big[3::4, 0::2]*.6).astype(np.uint8)
    return pygame.surfarray.make_surface(big)


def draw_code(screen, font, lines, t):
    screen.fill((4, 4, 6), (0, ART_H, W, CODE_H))
    screen.blit(font.render("lily_bouquet.py", True, (232, 232, 232)), (20, ART_H + 6))
    total = int(t*5) + 14
    for i in range(12):
        n = (total - 12 + i) % len(lines)
        text = lines[n]
        if i == 11:
            text = text[:int((t*5 % 1)*len(text))] + "|"
        screen.blit(font.render(f"{n+1:4}", True, (90, 90, 96)), (10, ART_H + 28 + i*15))
        screen.blit(font.render(text[:66], True, (195, 195, 195)), (50, ART_H + 28 + i*15))


def start_sound():
    """يشغل sound.ogg من نفس مجلد الكود ويكرره"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sound.ogg")
    try:
        pygame.mixer.music.load(path)
        pygame.mixer.music.play(-1)
    except pygame.error as err:
        print("sound not playing:", err)


def main():
    pygame.init()
    screen = pygame.display.set_mode((W, ART_H + CODE_H), pygame.SCALED)
    pygame.display.set_caption("Lily Bouquet")
    font = pygame.font.SysFont("menlo,consolas,dejavusansmono", 11)
    with open(__file__, encoding="utf-8") as fh:
        lines = [l.split("#")[0].rstrip() for l in fh]
    lines = [l for l in lines if l and l.isascii()]
    scene, clock, t = build(), pygame.time.Clock(), 0.0
    if "--shot" in sys.argv:
        t = float(sys.argv[-1])
    start_sound()
    clock.tick()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                t = 0.0
                start_sound()
        screen.blit(render(scene, t), (0, 0))
        draw_code(screen, font, lines, t)
        pygame.display.flip()
        if "--shot" in sys.argv:
            pygame.image.save(screen, f"g{sys.argv[-1]}.png")
            return
        t += min(clock.tick(30)/1000, .1)


if __name__ == "__main__":
    main()
