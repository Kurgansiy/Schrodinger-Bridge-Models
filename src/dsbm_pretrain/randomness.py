"""Independent and reproducible random streams for DSBM training."""

from typing import Any

import numpy as np
import torch


class ExperimentRNG:
    def __init__(
        self,
        seed: int,
        device: torch.device,
    ) -> None:
        self.seed = seed
        self.device = device

        (
            pair_sequence,
            objective_sequence,
            self._coupling_sequence,
            validation_sequence,
        ) = np.random.SeedSequence(seed).spawn(4)

        self.pair_generator = torch.Generator(device=device).manual_seed(
            self._to_seed(pair_sequence)
        )

        self.objective_generator = torch.Generator(device=device).manual_seed(
            self._to_seed(objective_sequence)
        )

        self.validation_seed = self._to_seed(validation_sequence)

    @staticmethod
    def _to_seed(sequence: np.random.SeedSequence) -> int:
        return int(sequence.generate_state(1, dtype=np.uint64)[0])

    def coupling_seed(self, epoch: int, direction: str) -> int:
        direction_index = {"b": 0, "f": 1}[direction]

        sequence = np.random.SeedSequence(
            entropy=self._coupling_sequence.entropy,
            spawn_key=(
                *self._coupling_sequence.spawn_key,
                epoch,
                direction_index,
            ),
        )

        return self._to_seed(sequence)

    def state_dict(self) -> dict[str, Any]:
        return {
            "pair_rng": self.pair_generator.get_state(),
            "loss_rng": self.objective_generator.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state(self.device)
                if self.device.type == "cuda"
                else None
            ),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pair_generator.set_state(state["pair_rng"].cpu())
        self.objective_generator.set_state(state["loss_rng"].cpu())

        torch.set_rng_state(state["torch_rng"].cpu())

        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(
                state["cuda_rng"].cpu(),
                self.device,
            )