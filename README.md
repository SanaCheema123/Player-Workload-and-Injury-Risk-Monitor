# Player Workload and Injury Risk Monitor
[screen-capture .webm](https://github.com/user-attachments/assets/05f5cbd3-78f4-4309-8153-44c040c9209d)

Daily logs from a watch, phone or a short form (training minutes, session effort, serves, resting heart rate, sleep and five wellness answers) feed a small time series transformer. It scores how risky the coming week looks, flags overtraining, explains why in plain words and suggests a week of training with rest days and caps on minutes and serves.

**This is coaching guidance, not a medical diagnosis.** It cannot see pain. Pain that does not settle, swelling, chest pain, dizziness, fainting or illness always need a doctor or physiotherapist.

## What it computes

| Measure | Meaning |
|---|---|
| Daily load | minutes x session effort (RPE 0 to 10) |
| Acute and chronic load | average daily load over 7 and 28 days |
| ACWR | acute divided by chronic; sharp rises above about 1.3 to 1.5 are a common warning sign |
| Monotony and strain | how similar the days are, and weekly load times monotony |
| Serve ratio | serves this week against the 4 week average (shoulder load) |
| Wellness drop | today's wellness answers against the player's own usual |
| Resting heart rate rise | morning heart rate against the player's own usual |

## Models

* **Rule of thumb**: ACWR, wellness and sleep added up, as many coaches do by hand.
* **Logistic regression**: latest day plus 7 day averages.
* **Time series transformer**: reads the last 28 days (20 measures plus a mask for what was not measured), learns the chance of an injury in the next 7 days and, as a helper task, tomorrow's wellness.

Every model is trained on the earlier days and tested on the latest days it never saw, with a 7 day gap so labels cannot leak. Results report AUROC with a 95% interval that resamples whole players, average precision, and the share of injuries caught by the top 10% of alerts. Levels in the dashboard: top 20% of validation scores means ease off, top 7% means rest and recover.

## Data

* **Demo club**: simulated tennis players (juniors and seniors, tournaments, holidays, overload weeks, returns from injury) using a fitness and fatigue model. It is for trying everything offline. Its results show the method works; they are not evidence about real people.
* **SoccerMon**: real daily subjective reports (session load, wellness, sleep, injuries) from two elite women's football teams, Simula, CC BY 4.0, https://zenodo.org/records/10033832. Only `subjective.zip` (0.7 MB) is downloaded. It has no serves or heart rate; the model treats those as not measured.
* **Your club**: log days in the dashboard or import a CSV. Required columns: `player`, `date`. Optional: `minutes, rpe, daily_load, serves, resting_hr, sleep_hours, fatigue, soreness, sleep_quality, stress, mood` (1 to 5, higher is better), `readiness` (0 to 10), `injury` (0 or 1). Until your club has its own trained model it uses the one learned on the demo club.

## Run

```
python run.py all                         # demo data, train both models, evaluate
python run.py all --source soccermon      # the same on real SoccerMon data
python run.py dashboard --port 8080       # http://127.0.0.1:8080
python run.py check                       # quick end to end self test
python -m pytest -q
```

Every step resumes: training saves after each epoch, so running the same command after a shutdown continues where it stopped. Use `--fresh` to start again. Training uses the GPU when PyTorch can see CUDA and says clearly when it falls back to the CPU; `--device cuda` makes a missing GPU an error.

Outputs: `outputs/evaluation_<source>.json` and `outputs/figures/auroc_<source>.png`.

## Layout

```
monitor/
  data.py        daily table, CSV import, SoccerMon download and import
  simulate.py    simulated tennis club
  load.py        ACWR, monotony, strain, personal baselines
  features.py    28 day windows, targets, time split
  model.py       rule, logistic regression, transformer, metrics
  train.py       training with resume and GPU check
  evaluate.py    comparison on the latest days
  guidance.py    reasons, levels and the suggested week
  service.py     what the dashboard shows
  server.py      Flask API
  web/           dashboard
run.py
tests/
```
