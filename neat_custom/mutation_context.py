"""Explicit runtime context passed into genome mutation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class MutationContext:
    generation: int = 0
    rejuvenated: bool = False
    rejuvenation_start_generation: Optional[int] = None
    rejuvenation_until_generation: Optional[int] = None

    @property
    def in_rejuvenation_window(self) -> bool:
        if not self.rejuvenated or self.rejuvenation_start_generation is None:
            return False
        if self.rejuvenation_until_generation is None:
            return self.generation >= self.rejuvenation_start_generation
        return self.rejuvenation_start_generation <= self.generation < self.rejuvenation_until_generation
