from dataclasses import dataclass
from math import isfinite

import httpx


@dataclass(frozen=True, slots=True)
class TimeoutPolicy:
    connect: float = 5.0
    read: float = 30.0
    write: float = 10.0
    pool: float = 5.0

    def __post_init__(self) -> None:
        timeout_values = {
            "connect": self.connect,
            "read": self.read,
            "write": self.write,
            "pool": self.pool,
        }

        for name, value in timeout_values.items():
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} timeout must be a finite positive number.")

    def to_httpx_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(connect=self.connect, read=self.read, write=self.write, pool=self.pool)
