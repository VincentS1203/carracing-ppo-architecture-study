from __future__ import annotations

import json
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback

from car_racing.evaluation.metrics import (
    checkpoint_selection_score,
    evaluate_policy,
    summarize_results,
)


class SeededEvaluationCallback(BaseCallback):
    def __init__(
        self,
        eval_freq: int,
        eval_seeds: list[int],
        best_model_path: Path,
        history_path: Path,
        misalignment_speed_penalty: float = 0.0,
    ):
        super().__init__(verbose=1)
        if eval_freq < 1:
            raise ValueError("eval_freq muss mindestens 1 sein.")
        if not eval_seeds or len(set(eval_seeds)) != len(eval_seeds):
            raise ValueError("Evaluierungs-Seeds müssen nicht-leer und eindeutig sein.")
        self.eval_freq = eval_freq
        self.eval_seeds = eval_seeds
        self.best_model_path = best_model_path
        self.history_path = history_path
        self.misalignment_speed_penalty = misalignment_speed_penalty
        self.best_score = (float("-inf"), float("-inf"), float("-inf"))
        self.next_eval_timestep = eval_freq

    def _on_training_start(self) -> None:
        self.next_eval_timestep = self.num_timesteps + self.eval_freq
        self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        if self.best_model_path.exists() and self.history_path.exists():
            for line in self.history_path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record.get("seeds") != self.eval_seeds:
                    raise ValueError(
                        "Die Validierungs-Seeds müssen beim Fortsetzen unverändert bleiben."
                    )
                self.best_score = max(
                    self.best_score,
                    checkpoint_selection_score(
                        {
                            **record,
                            "mean_tiles_visited": record.get("mean_tiles_visited", 0.0),
                        }
                    ),
                )

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval_timestep:
            return True

        results = evaluate_policy(
            self.model,
            self.eval_seeds,
            misalignment_speed_penalty=self.misalignment_speed_penalty,
        )
        summary = summarize_results(results)
        record = {"timesteps": self.num_timesteps, "seeds": self.eval_seeds, **summary}
        with self.history_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

        score = checkpoint_selection_score(summary)
        if score > self.best_score:
            self.best_score = score
            self.model.save(str(self.best_model_path))
            print(
                f"Bestes Modell aktualisiert: {self.best_model_path} "
                f"(Runden {score[0]:.0%}, Tiles {score[1]:.1f}, "
                f"Belohnung {score[2]:.2f})"
            )

        while self.next_eval_timestep <= self.num_timesteps:
            self.next_eval_timestep += self.eval_freq
        return True


def create_training_callbacks(
    run_dir: str | Path,
    n_envs: int,
    checkpoint_freq: int,
    eval_freq: int,
    eval_seeds: list[int],
    misalignment_speed_penalty: float = 0.0,
) -> tuple[CallbackList, Path]:
    if n_envs < 1:
        raise ValueError("n_envs muss mindestens 1 sein.")
    if checkpoint_freq < 1:
        raise ValueError("checkpoint_freq muss mindestens 1 sein.")

    output = Path(run_dir)
    checkpoint_dir = output / "checkpoints"
    best_model_path = output / "best_model.zip"
    checkpoint_callback = CheckpointCallback(
        save_freq=max((checkpoint_freq + n_envs - 1) // n_envs, 1),
        save_path=str(checkpoint_dir),
        name_prefix="ppo",
        verbose=1,
    )
    evaluation_callback = SeededEvaluationCallback(
        eval_freq=eval_freq,
        eval_seeds=eval_seeds,
        best_model_path=best_model_path,
        history_path=output / "evaluation_history.jsonl",
        misalignment_speed_penalty=misalignment_speed_penalty,
    )
    return CallbackList([checkpoint_callback, evaluation_callback]), best_model_path
