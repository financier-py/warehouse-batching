from functools import lru_cache

from ortools.sat.python import cp_model

from batching import greedy
from warehouse import SETUP_M, best_route, sshape

# SETUP_M - штраф за каждую тележку в метрах. без него solver не видит
# смысла объединять заказы, если по метрам выигрыша почти нет


@lru_cache(maxsize=None)
def route_cost(cells):
    return best_route(cells)


def cells(batch):
    return tuple(sorted({p for o in batch for p in o.items}))


def ids(batch):
    return frozenset(o.id for o in batch)


def candidates(pool, cap, beam=10):
    # beam search от каждого заказа: на каждом шаге докидываем заказ на ту же машину
    # и держим beam батчей с максимальной экономией по сравнению с отдельными ходками.
    # ранжируем по s-shape, best_route считаем только для отобранных
    alone = {o.id: sshape(o.items) + SETUP_M for o in pool}

    def saving(b):
        return sum(alone[o.id] for o in b) - sshape(cells(b)) - SETUP_M

    found = {}
    for seed in pool:
        same = [o for o in pool if o.deadline == seed.deadline and o.id != seed.id]
        layer = [[seed]]
        while layer:
            for b in layer:
                found[ids(b)] = b
            grown = {}
            for b in layer:
                size = sum(len(o.items) for o in b)
                have = ids(b)
                for o in same:
                    if o.id not in have and size + len(o.items) <= cap:
                        grown.setdefault(have | {o.id}, b + [o])
            layer = sorted(grown.values(), key=saving, reverse=True)[:beam]
    return found


def cpsat(pool, cap, seconds=2):
    if not pool:
        return []
    start = greedy(pool, cap)
    found = candidates(pool, cap)
    for b in start:
        found.setdefault(ids(b), b)
    keys = list(found)
    cands = [found[k] for k in keys]

    model = cp_model.CpModel()
    x = [model.new_bool_var("") for _ in cands]
    by_order = {o.id: [] for o in pool}
    for i, b in enumerate(cands):
        for o in b:
            by_order[o.id].append(x[i])
    for xs in by_order.values():
        model.add_exactly_one(xs)
    model.minimize(sum((route_cost(cells(b)) + SETUP_M) * x[i] for i, b in enumerate(cands)))

    # решение greedy как warm start
    chosen = {ids(b) for b in start}
    for i, k in enumerate(keys):
        model.add_hint(x[i], k in chosen)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 8
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return start
    return [b for i, b in enumerate(cands) if solver.value(x[i])]
