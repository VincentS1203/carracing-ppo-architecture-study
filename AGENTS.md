# AGENTS.md — CarRacing Architecture

Dieses Dokument gibt Coding-Agents einen schnellen Überblick über Architektur, Konventionen, Kommandos und bekannte Fallstricke in diesem Repository.

## Projektziel

Experimenteller Vergleich von PPO-Netzarchitekturen (`1–3` Hidden Layer × `16/32/64` Neuronen) in Gymnasium `CarRacing-v3` mit einer eigenen 16-dimensionalen Laser-/Fahrdynamik-Beobachtung (`LaserCarRacingEnv`) auf Basis von Stable-Baselines3.

## Wichtige Verzeichnisse & Dateien

- `configs/experiment.json` — Zentrale Experimentkonfiguration (Seeds, Hyperparameter, 9 Architekturen, Observation-/Reward-Flags).
- `src/car_racing/envs/environment.py` — `ContinuousCarRacingEnv`, `LaserCarRacingEnv` (16D-Beobachtung + Raycasting + Progress-Tracking), `CarRacingEnv` (Legacy-DQN).
- `src/car_racing/training/ppo_agent.py` — `PPOTrainingConfig`, `PPOAgent`, `SubprocVecEnv`-Setup, `--init-from` (14D → 16D Transfer), `load_ppo_agent`.
- `src/car_racing/training/train_ppo.py` — CLI für Einzeltrainings (`--timesteps`, `--resume`, `--init-from`, `--net-arch`, `--overwrite`).
- `src/car_racing/training/run_experiments.py` — Batch-Runner für alle 27 Läufe (9 Architekturen × 3 Seeds) inkl. `manifest.json` und `summary.csv`.
- `src/car_racing/training/callbacks.py` — `CheckpointCallback` und `SeededEvaluationCallback` (speichert `best_model.zip` anhand `checkpoint_selection_score`).
- `src/car_racing/evaluation/metrics.py` — `evaluate_policy`, `summarize_results`, `checkpoint_selection_score`, Report-Export (`evaluation.json`, `episodes.csv`).
- `src/car_racing/evaluation/evaluate_ppo.py` — CLI zur reproduzierbaren Auswertung gespeicherter Modelle.
- `src/car_racing/training/play_ppo.py` — Visuelle Wiedergabe eines Modells inkl. Laser-Linien im Pygame-Fenster.
- `tests/` — Pytest-Suite (`test_smoke_import.py`, `test_experiment_workflow.py`).

## Standard-Kommandos (Windows PowerShell mit `uv`)

```powershell
# Abhängigkeiten synchronisieren
uv sync --extra dev

# Tests, Smoke-Test und Linter
uv run --extra dev pytest
uv run python -m car_racing.smoke_test
uv run --extra dev ruff check src tests

# Einzeltraining
uv run python -m car_racing.training.train_ppo --timesteps 100000 --seed 0 --net-arch 64 64 --output models\run_name

# Experimente (Dry-Run / Probelauf / Vollständig)
uv run python -m car_racing.training.run_experiments --dry-run
uv run python -m car_racing.training.run_experiments --max-runs 1 --timesteps 10000 --envs 1
uv run python -m car_racing.training.run_experiments

# Modell auswerten / abspielen
uv run python -m car_racing.evaluation.evaluate_ppo models\run_name --episodes 3 --seed 200 --output results\evaluation
uv run python -m car_racing.training.play_ppo models\run_name --episodes 3 --seed 200
```

## Konventionen & Leitplanken

- **Sprache im Code:** Code, Symbole und Docstrings überwiegend Englisch; CLI-Hilfetexte, Fehlermeldungen und Doku auf Deutsch.
- **Formatting / Lint:** `ruff` mit `line-length = 100`, `target-version = "py311"`.
- **Seed-Trennung:** Trainings-, Validierungs- und Test-Seeds müssen immer strikt disjunkt sein (wird in `train_ppo.py` und `run_experiments.py` validiert).
- **Modell-Kompatibilität:**
  - `14D` = Legacy-Beobachtung (`include_vehicle_dynamics=False`), nur für Evaluation/Play oder `--init-from` unterstützt, nicht für `--resume`.
  - `16D` = Aktuelle Beobachtung (`heading_error`, `lateral_offset`, 11 Laserstrahlen, `speed`, `lateral_velocity`, `yaw_rate`).
- **Überschreibschutz:** Vorhandene Modelle/Artifacts werden ohne `--overwrite` oder `--resume` nicht überschrieben.
- **Checkpoint-Auswahl:** `checkpoint_selection_score` priorisiert `(lap_completion_rate, mean_tiles_visited, mean_return)`.

## Bekannte Architektur- & RL-Fallstricke (aktueller Stand)

1. **Beobachtungs-Sättigung (`environment.py`):** `MAX_SPEED = 10.0`, `LATERAL_VELOCITY_SCALE = 2.0`, `ANGULAR_VELOCITY_SCALE = 2.0` sättigen bei realen `CarRacing-v3`-Geschwindigkeiten frühzeitig — vor Änderungen an Hyperparametern zuerst physische Wertebereiche prüfen.
2. **Streckengrenzen-Raycasting (`_build_boundary_segments`):** Nutzt `edge_counts == 1` über `road_poly` mit `round(..., 3)`. Bei Änderungen an der Umgebung visuell (`play_ppo`) prüfen, ob Curb-Polygone oder Rundungsdifferenzen Geisterwände erzeugen.
3. **`no_progress`-Abbruch:** Setzt aktuell `truncated = True`, was in SB3/PPO Bootstrapping auslöst statt eines echten Fehlstarts (`terminated = True` + Penalty).
4. **Kein `VecMonitor` auf `SubprocVecEnv`:** Episode-Statistiken werden während des Trainings nicht automatisch über SB3-`Monitor` geloggt.
5. **Änderungen an `observation` / `reward`:** Wenn die Beobachtungsdimension oder Reward-Logik geändert wird, müssen `configs/experiment.json`, `load_experiment_config` in `run_experiments.py` und die Tests in `tests/` konsistent mitgezogen werden.
