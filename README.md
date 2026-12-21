# CarRacing Architecture

Experimenteller Vergleich von PPO-Netzarchitekturen in Gymnasium CarRacing.
Die aktuelle PPO-Umgebung verwendet elf Lasersensoren sowie Geschwindigkeit,
Ausrichtungsfehler, seitliche Position, seitliche Geschwindigkeit und Drehrate
als normalisierte 16-dimensionale Beobachtung. Die Fahrdynamik-Werte helfen der
Policy, seitliches Driften und schnelle Drehbewegungen zu erkennen. Alte
14-dimensionale Modelle bleiben für Auswertung und Wiedergabe kompatibel, können
aber nicht mit den zusätzlichen Beobachtungswerten fortgesetzt werden.

Eine Belohnungsstrafe für hohe Geschwindigkeit bei starker
Ausrichtungs- oder Spurabweichung soll das Anbremsen und Stabilisieren vor
Kurven fördern. Sie ist experimentell und standardmäßig deaktiviert
(`misalignment-speed-penalty = 0`), da erste Tests noch keinen stabilen Vorteil
zeigten.

## Voraussetzungen und Installation

- Python 3.11 bis 3.14
- uv
- Windows mit funktionierendem C/C++-Build-Toolchain für Box2D-Abhängigkeiten

```powershell
uv sync --extra dev
```

## Tests

```powershell
uv run --extra dev pytest
uv run python -m car_racing.smoke_test
uv run --extra dev ruff check src tests
```

## PPO-Training

Ein einzelnes PPO-Modell mit zwei 64-Neuronen-Layern trainieren:

```powershell
uv run python -m car_racing.training.train_ppo --timesteps 100000 --seed 0 --net-arch 64 64 --output models\\prototype_ppo_neu
```

Das Modell wird als ZIP-Datei gespeichert. Trainingsdaten liegen im
entsprechenden `*_artifacts`-Ordner: regelmäßige Checkpoints, TensorBoard-Logs,
Validierungshistorie und ein anhand fester Validierungs-Seeds ausgewähltes
`best_model.zip`. Die Auswahl priorisiert Rundenabschlussrate, danach die Zahl
besuchter Streckenstücke und erst danach den mittleren Reward. Nach dem Training
wird dieses Modell auf den separaten
Evaluierungs-Seeds ausgewertet; Einzelwerte und Zusammenfassung landen in
`evaluation\\evaluation.json` und `evaluation\\episodes.csv`.

Vorhandene Ausgaben werden standardmäßig nicht überschrieben. Verwende einen
neuen `--output`-Pfad oder bestätige das Überschreiben ausdrücklich mit
`--overwrite`. Ein vorhandenes Modell kann mit `--resume` weitertrainiert
werden. Ohne explizites `--envs` wird die gespeicherte Anzahl der Umgebungen
übernommen; ein abweichender Wert wird abgelehnt:

```powershell
uv run python -m car_racing.training.train_ppo --resume models\\prototype_ppo_neu --timesteps 100000
```

Ein älteres 14-dimensionales Modell kann nicht mit `--resume` fortgesetzt
werden. Mit `--init-from` lassen sich aber seine Policy-Gewichte als Startpunkt
übernehmen; die neuen Eingangsgewichte starten bei null, Optimizer und
Timesteps beginnen neu:

```powershell
uv run python -m car_racing.training.train_ppo --init-from models\\ppo_2x64_seed0_artifacts\\best_model.zip --timesteps 80000 --seed 0 --net-arch 64 64 --output models\\ppo_2x64_dynamics_warmstart
```

## Architekturvergleich ausführen

`configs/experiment.json` definiert neun Netzarchitekturen, PPO-Hyperparameter,
drei Trainings-Seeds, getrennte Validierungs- und Test-Seeds sowie das
Standardbudget von 100.000 Timesteps pro Lauf. Das beste Checkpoint wird nur
auf den Validierungs-Seeds gewählt; die abschließende Kennzahl wird auf
unberührten Test-Seeds berechnet. Der vollständige Vergleich führt 27 Läufe
nacheinander aus; jeder Lauf erhält ein eigenes Modell-, Checkpoint- und
Ergebnisverzeichnis.

Zuerst den Laufplan ansehen:

```powershell
uv run python -m car_racing.training.run_experiments --dry-run
```

Den vollständigen Vergleich starten:

```powershell
uv run python -m car_racing.training.run_experiments
```

Für einen kleineren Probelauf:

```powershell
uv run python -m car_racing.training.run_experiments --max-runs 1 --timesteps 10000 --envs 1
```

Ergebnisse liegen unter `results\\experiments\\<run-id>\\`. Die
`summary.csv`-Datei vergleicht mittlere Episodenbelohnung, Streuung,
Rundenabschlussrate und besuchte Streckenstücke. Konfiguration, Hyperparameter,
tatsächlich erreichte Timesteps, Python-Version und wichtige Paketversionen werden je Lauf in
`manifest.json` festgehalten.

## Modell auswerten oder abspielen

Ein gespeichertes Modell auf festen Seeds auswerten:

```powershell
uv run python -m car_racing.evaluation.evaluate_ppo models\\prototype_ppo --episodes 3 --seed 100 --output results\\evaluation
```

Mit Fenster abspielen; `--seed` macht die Strecken für Wiederholungen
reproduzierbar:

```powershell
uv run python -m car_racing.training.play_ppo models\\prototype_ppo --episodes 3 --seed 100
```

## DQN-Prototyp (Legacy)

Der DQN-Prototyp mit Bildbeobachtung und sechs diskreten Aktionen bleibt als
früher technischer Prototyp verfügbar. Er ist nicht Teil des PPO-Architektur-
vergleichs:

```powershell
uv run python -m car_racing.training.train_prototype --timesteps 10000
uv run python -m car_racing.training.play_prototype
```
