# Week 1 integration checks

`scripts/check_week1.py` is the single command that proves the Week 1 stack is in place.
It never writes to the repository, downloads nothing, and exits `1` if any row fails.

## Modes

| Command | Checks | Needs |
|---|---|---|
| `python -m scripts.check_week1` | layout | Nothing. This is the CI mode. |
| `python -m scripts.check_week1 --layout` | layout | Nothing. |
| `python -m scripts.check_week1 --network` | health, 10 video frames, one action ack, `frontend/dist` | Backend running on `127.0.0.1:8000`, `npm run build` done. |
| `python -m scripts.check_week1 --data` | manifest, episodes, latents | `dataset/raw/` and `dataset/processed/latents/`. |
| `python -m scripts.check_week1 --full` | all three | Both of the above. |

The output is a fixed table, one row per check:

```text
CHECK               | STATUS | DETAIL
layout:backend      | PASS   | 4 files
layout:dataset      | PASS   | 4 files
...
7 passed, 0 failed
```

`layout` groups the source files that must exist: `backend`, `dataset`, `models`, `training`,
`frontend`, `scripts`, `requirements`. It checks committed source only, never generated data,
so it is safe on a CI runner.

## Run it locally

Backend:

```bash
python -m uvicorn backend.app.main:app --port 8000
```

From a second terminal, in the repository root:

```bash
python -m scripts.check_week1 --layout
python -m scripts.check_week1 --network
```

Frontend, only needed for the `network:frontend` row and for a browser test:

```bash
cd frontend
npm ci
npm run build     # writes frontend/dist/index.html, which network:frontend checks
npm run dev       # http://localhost:5173, needs the backend running
```

Data mode, after Pair 1 has recorded episodes:

```bash
python -m scripts.check_week1 --data
```

`--data` reads `dataset/manifest.json` and validates it against `dataset/raw/` with
`dataset.validate.validate_manifest`, so the same rules apply as the standalone validator.

## Reading a failure

| Failing check | Meaning | Fix |
|---|---|---|
| `layout:<group>` | A source file from that group is missing or renamed. | Restore the file, or update `LAYOUT` in `scripts/check_week1.py` in the same PR that moved it. |
| `data:manifest` | The manifest and the recorded episodes disagree. `DETAIL` shows the first error only. | `python -m dataset.validate --manifest dataset/manifest.json --root dataset/raw` for the full list. |
| `data:episodes` | Fewer than two episodes with at least 60 frames. | Record more episodes; do not lower the threshold. |
| `data:latents` | No `.npz` under `dataset/processed/latents/`, or the keys, dtypes, lengths, or spatial size break the contract. | Re-encode with `python -m models.vae.encode_dataset`; the file is written atomically, so a failed run leaves the old one intact. |
| `network:health` | Nothing answers on `127.0.0.1:8000`. | Start the backend; check the port with `netstat -ano | findstr :8000`. |
| `network:video` | The offer was rejected or the track sent fewer than 10 frames. | Check the uvicorn log for the `/offer` request; rerun `python -m scripts.check_stream`. |
| `network:action` | No ack, or the ack rejected the action. | Check the uvicorn log; rerun `python -m scripts.check_actions`. |
| `network:frontend` | `frontend/dist/index.html` does not exist. | `npm run build` in `frontend/`. |

A FAIL is a real failure, not a warning. Do not weaken a check to make the table green; if a
dependency is genuinely missing, report it instead.

## What CI runs

`.github/workflows/ci.yml` runs `python -m scripts.check_week1 --layout` after the backend
tests. The runner has no uvicorn, no browser, and no dataset, so `--network` and `--data`
never run in CI. The `--data` mode is first exercised on Day 7, on `main`, after Pair 1 merges.
