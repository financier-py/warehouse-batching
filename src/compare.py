import time

from orders import make_slots, make_orders
from batching import one_by_one, by_deadline, greedy
from cpsat import cpsat, route_cost
from shift import run_shift

slots = make_slots()
methods = [("по одному", one_by_one), ("по сроку", by_deadline), ("greedy", greedy), ("cp-sat", cpsat)]

print(f"{'смена':>5} {'способ':>10} {'заданий':>8} {'км, s-shape':>12} {'км, Хелд-Карп':>14} {'опоздали':>9} {'сек':>6}")
for seed in range(3):
    orders = make_orders(1000, slots, seed=seed)
    for name, f in methods:
        route_cost.cache_clear()
        t = time.perf_counter()
        m, m_s, late, tasks = run_shift(orders, f)
        print(f"{seed:>5} {name:>10} {tasks:>8} {m_s / 1000:>12.1f} {m / 1000:>14.1f} {late:>9} {time.perf_counter() - t:>6.1f}")
