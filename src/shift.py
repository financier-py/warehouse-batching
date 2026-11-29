import heapq

from warehouse import SETUP, SPEED, best_route, sshape


def run_shift(orders, method, cap=8, pickers=3, wave=15, pick=0.25):
    # раз в wave минут пришедшие заказы бьем на батчи и кладем в общую очередь по сроку.
    # сборщику, который освобождается до следующей волны, выдаем самый срочный батч из очереди.
    # если раздать всю волну сразу, длинные батчи займут людей, и срочный заказ из следующей
    # волны встанет за ними. pick - мин на товар
    free = [0.0] * pickers
    queue, seq = [], 0
    meters, meters_s, late, tasks = 0, 0, 0, 0
    i, t = 0, wave
    while i < len(orders) or queue:
        pool = []
        while i < len(orders) and orders[i].arrival <= t:
            pool.append(orders[i])
            i += 1
        for b in method(pool, cap):
            heapq.heappush(queue, (min(o.deadline for o in b), seq, b))
            seq += 1
        last = i == len(orders)
        while queue and (last or free[0] < t + wave):
            _, _, b = heapq.heappop(queue)
            picks = [p for o in b for p in o.items]
            length = best_route(picks)
            start = max(heapq.heappop(free), t)
            end = start + SETUP + length / SPEED + len(picks) * pick
            heapq.heappush(free, end)
            meters += length
            meters_s += sshape(picks)
            late += sum(end > o.deadline for o in b)
            tasks += 1
        t += wave
    return meters, meters_s, late, tasks
