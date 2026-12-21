# Roadmap: Lernendes CarRacing-Fahrzeug & Architekturvergleich

Diese Roadmap baut auf dem aktuellen Stand des Repositories auf. Ziel ist es, zunächst **ein zuverlässig lernendes Baseline-Fahrzeug** (`lap_completion_rate > 0.8` auf ungesehenen Seeds) zu erreichen, bevor der 9-Architekturen-Vergleich ausgeführt wird.

---

## Phase 1: Fundamentale Environment- & Beobachtungs-Fixes (Blocker)

Ohne diese Korrekturen lernt kein PPO-Agent zuverlässig, weil Sensorik und Abbruchsignale verzerrt sind.

- [ ] **1.1 Geschwindigkeits- & Dynamikskalierung kalibrieren (`src/car_racing/envs/environment.py`)**
  - Reale Wertebereiche von `car.hull.linearVelocity`, `lateral_velocity` und `angularVelocity` in `CarRacing-v3` über einige Test-Episoden loggen.
  - `MAX_SPEED` (aktuell `10.0` — sättigt sofort bei `1.0`), `LATERAL_VELOCITY_SCALE` (`2.0`) und `ANGULAR_VELOCITY_SCALE` (`2.0`) an die realen Maxima anpassen (z. B. `MAX_SPEED ~ 80.0–100.0`).
- [ ] **1.2 Raycasting & Streckengrenzen verifizieren (`_build_boundary_segments`)**
  - Prüfen, ob `road_poly` neben Fahrbahn-Quads auch Curb-/Rand-Polygone enthält und ob `round(..., 3)` bei `count == 1` innere Phantomkanten erzeugt.
  - Falls nötig: nur Fahrbahn-Quads filtern oder direkt über `track`-Zentren + Streckenbreite die linke/rechte Begrenzung konstruieren.
  - Mit `play_ppo` visuell prüfen, dass alle 11 roten Laserstrahlen exakt bis zum Fahrbahnrand reichen.
- [ ] **1.3 `no_progress` als `terminated` statt `truncated` behandeln**
  - Wenn das Fahrzeug `no_progress_steps` lang keine neuen Tiles besucht, ist das ein Scheitern (Steckenbleiben / Abkommen von der Strecke), kein neutrales Zeitlimit.
  - `terminated = True` setzen und eine klare Endstrafe vergeben, damit der PPO-Critic nicht fälschlich Restwert bootstrappt.
- [ ] **1.4 Abkommen von der Strecke gezielter bestrafen (Reward Shaping)**
  - Prüfen, ob zusätzliche Strafe bei starker `lateral_offset`-Abweichung (z. B. außerhalb der Fahrbahnbreite) + moderater Fortschritts-Reward das Fahren auf dem Asphalt stabilisiert, ohne Bremsen zu verhindern.

---

## Phase 2: Action Space, Observation & Trainingsstabilität

- [ ] **2.1 Action-Space & Steuerung glätten**
  - Problem: `CarRacing-v3` (`continuous=True`) nutzt `steering ∈ [-1, 1]`, `gas ∈ [0, 1]`, `brake ∈ [0, 1]`. Eine Standard-SB3-Gaussian-Policy startet bei Mean `0`, wodurch Gas und Bremse oft gleichzeitig aktiv sind und die Lenkung bei 50 Hz stark zittert.
  - Maßnahmen testen:
    - Kombiniertes Pedal (`throttle_brake ∈ [-1, 1]` → `>0` Gas, `<0` Bremse) als Wrapper-Action-Space `[steering, pedal]`, **oder**
    - Action-Repeat / Frame-Skip (z. B. `2–4` Physics-Steps pro Policy-Entscheidung) + optional leichte Lenk-Glättung.
- [ ] **2.2 `VecMonitor` & Normalisierung ergänzen (`src/car_racing/training/ppo_agent.py`)**
  - `SubprocVecEnv` mit `VecMonitor` wrappen, damit TensorBoard saubere Episoden-Rewards/-Längen loggt.
  - Optional `VecNormalize` (insbesondere für Rewards oder falls unskalierte Features bleiben) evaluieren — beim Speichern/Laden sauber mitpersistieren.
- [ ] **2.3 PPO-Hyperparameter gegen Policy Collapse härten (`configs/experiment.json`)**
  - `n_steps` erhöhen (z. B. `1024` oder `2048` pro Env), damit der Rollout-Horizont nicht mitten in der ersten Kurve abschneidet.
  - `ent_coef` leicht positiv setzen (z. B. `0.005–0.01`), `target_kl` (z. B. `0.02–0.03`) aktivieren und `learning_rate` linear annealen, um den beobachteten Kollaps (wie bei `prototype_ppo_advanced` ab ~660k Steps) zu verhindern.
  - `timesteps` für echte Trainingsläufe realistisch ansetzen (z. B. `300_000` bis `500_000+` statt `100_000`).

---

## Phase 3: Baseline-Validierung (Proof of Learning)

Bevor 27 Experimente gerechnet werden, muss **eine** Referenz-Architektur (z. B. `2×64`) nachweislich fahren lernen:

- [ ] **3.1 Lokale Python-Umgebung reparieren**
  - `.venv` neu aufsetzen (`uv sync --extra dev`), sodass `pytest`, `ruff` und `smoke_test` lokal wieder grün laufen.
- [ ] **3.2 Validierungs- und Test-Seeds erweitern**
  - Von je 3 Seeds auf mindestens `5–10` disjunkte Seeds erhöhen, um Track-Varianz in `CarRacing-v3` auszugleichen.
- [ ] **3.3 Baseline-Meilenstein erreichen**
  - Ein einzelner `2×64`-Lauf erreicht auf ungesehenen Evaluation-Seeds stabil:
    - `lap_completion_rate >= 0.8`
    - `mean_return >= 700`
    - Sichtbar sauberes Kurven- und Bremsverhalten in `play_ppo`.

---

## Phase 4: Architekturvergleich & Auswertung

Erst wenn Phase 3 stabil steht, den eigentlichen Forschungsvergleich starten:

- [ ] **4.1 `configs/experiment.json` finalisieren**
  - Geprüfte Hyperparameter, ausreichendes Timestep-Budget und erweiterte Validierungs-/Test-Seeds eintragen.
- [ ] **4.2 Vollständigen Vergleich ausführen**
  - `run_experiments` für alle 9 Architekturen × 3 Seeds (`27` Läufe) ausführen.
- [ ] **4.3 Auswertung & Dokumentation**
  - `summary.csv` und `evaluation_history.jsonl` nach Lernkurve, Sample-Effizienz, Stabilität über Seeds und `lap_completion_rate` auswerten.
  - Ergebnisse direkt für das Exposé / den Projektbericht aufbereiten.
