"""Update-to-data ratio (upstream runners/supermimic_runner.py:205-221), phase 12r Part 2 T10."""


class Ratio:
    def __init__(self, ratio: float = 4096 / 10 / 2048 / 8 * 16):
        self.ratio = ratio
        self.prev = None

    def __call__(self, step: int) -> int:
        step = int(step)
        if self.prev is None:
            self.prev = step
            return 1
        repeats = int((step - self.prev) * self.ratio)
        self.prev += repeats / self.ratio
        return repeats

    def state_dict(self) -> dict:
        return {"ratio": self.ratio, "prev": self.prev}

    def load_state_dict(self, d: dict) -> None:
        self.ratio = d["ratio"]
        self.prev = d["prev"]
