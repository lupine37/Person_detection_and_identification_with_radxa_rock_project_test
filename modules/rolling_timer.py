class RollingTimer:
    def __init__(self, name, report_every=100):
        self.name = name
        self.report_every = report_every
        self.total_time = 0.0
        self.count = 0

    def add(self, dt):
        self.total_time += dt
        self.count += 1
        if self.count % self.report_every == 0:
            avg = (self.total_time / self.count) * 1000
            print(f"[BENCH] {self.name}: {avg:.3f} ms over {self.count} runs")