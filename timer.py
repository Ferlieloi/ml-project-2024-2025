import time

class Timer:
    def __init__(self):
        self.times = {}

    def __call__(self, name):
        class _Context:
            def __init__(self, timer, name):
                self.timer = timer
                self.name = name
            def __enter__(self):
                self.start = time.perf_counter()
            def __exit__(self, *args):
                elapsed = (time.perf_counter() - self.start) * 1000  # ms
                self.timer.times.setdefault(self.name, []).append(elapsed)
        return _Context(self, name)

    def print_summary(self, every_n_steps=500):
        for name, values in self.times.items():
            if len(values) >= every_n_steps:
                avg = sum(values) / len(values)
                p95 = sorted(values)[int(len(values) * 0.95)]
                print(f"[{name}] Avg: {avg:.2f}ms | P95: {p95:.2f}ms (over {len(values)} calls)")
                self.times[name].clear()