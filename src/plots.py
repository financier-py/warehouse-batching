from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from batching import greedy
from orders import make_orders, make_slots
from warehouse import best_route, dist, sshape

AISLES, D, W = 10, 30, 3
DOCS = Path(__file__).resolve().parent.parent / "docs"


def best_order(picks):
    # тот же Хелд-Карп, что в best_route, только запоминаем, откуда пришли, чтобы восстановить обход
    pts = [(0, 0)] + sorted(set(picks))
    n = len(pts)
    d = [[dist(p, q) for q in pts] for p in pts]
    dp, par = {}, {}
    for j in range(1, n):
        dp[1 << j, j] = d[0][j]
    for mask in range(1, 1 << n):
        if mask & 1:
            continue
        for j in range(1, n):
            if not mask >> j & 1 or (mask, j) in dp:
                continue
            prev = mask ^ (1 << j)
            i = min((i for i in range(1, n) if prev >> i & 1), key=lambda i: dp[prev, i] + d[i][j])
            dp[mask, j] = dp[prev, i] + d[i][j]
            par[mask, j] = i
    full = (1 << n) - 2
    j = min(range(1, n), key=lambda j: dp[full, j] + d[j][0])
    order, mask = [], full
    while j:
        order.append(pts[j])
        i = par.get((mask, j), 0)
        mask ^= 1 << j
        j = i
    return [(0, 0)] + order[::-1] + [(0, 0)]


def leg(a, b):
    # отрезок пути между двумя точками: внутри прохода прямо, иначе через ближний коридор
    (a1, y1), (a2, y2) = a, b
    if a1 == a2:
        return [(a1 * W, y1), (a2 * W, y2)]
    yc = 0 if y1 + y2 <= 2 * (D + 1) - y1 - y2 else D + 1
    return [(a1 * W, y1), (a1 * W, yc), (a2 * W, yc), (a2 * W, y2)]


def sshape_path(picks):
    deep = {}
    for a, y in picks:
        deep[a] = max(deep.get(a, 0), y)
    aisles = sorted(deep)
    pts, y = [(0, 0)], 0
    for k, a in enumerate(aisles):
        x = a * W
        pts.append((x, y))
        if k == len(aisles) - 1 and len(aisles) % 2:
            pts += [(x, deep[a]), (x, 0)]
        else:
            y = D + 1 - y
            pts.append((x, y))
    pts.append((pts[-1][0], 0))
    pts.append((0, 0))
    return pts


def draw(ax, picks, path, title):
    # стеллажи стоят между проходами, плюс по одному у стен
    for x0 in [-2.5] + [a * W + 0.5 for a in range(AISLES)]:
        ax.add_patch(Rectangle((x0, 0.5), 2, D, color="lightgray"))
    xs, ys = zip(*path)
    ax.plot(xs, ys, lw=2)
    ax.plot([a * W for a, _ in picks], [y for _, y in picks], "ko")
    ax.plot(0, 0, "ks", ms=10)
    ax.text(1, -2.5, "депо")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")


slots = make_slots()
orders = make_orders(1000, slots, seed=0)
pool = [o for o in orders if o.arrival <= 15]
# берем батч с типичным разрывом между s-shape и точным обходом, а не самый эффектный
batches = [b for b in greedy(pool, 8) if len({p for o in b for p in o.items}) >= 5]
batches.sort(key=lambda b: sshape([p for o in b for p in o.items]) / best_route([p for o in b for p in o.items]))
b = batches[len(batches) // 2]
picks = [p for o in b for p in o.items]

path = [p for a, c in zip(best_order(picks), best_order(picks)[1:]) for p in leg(a, c)]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
draw(axes[0], picks, sshape_path(picks), f"s-shape: {sshape(picks)} м")
draw(axes[1], picks, path, f"Хелд-Карп: {best_route(picks)} м")
fig.tight_layout()
fig.savefig(DOCS / "route.png", dpi=150)
print(len(picks), sshape(picks), best_route(picks))
