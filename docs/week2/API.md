# Backend API — upload to walkthrough flow

The FastAPI app in `backend/app/main.py` serves the photo upload, scene
descriptor, and WebRTC signaling endpoints. The upload response and DataChannel
message shapes are frozen; the Day 13 pipeline runs inside `POST /api/scenes`
instead of requiring separate depth/build calls.

## Endpoints

| Method | Path | Result |
|---|---|---|
| `GET` | `/health` | `{"status":"ok","service":"worldforge-backend","version":"0.1.0"}` |
| `GET` | `/api/config` | `{"signaling_url":"http://127.0.0.1:8000","video_fps":10,"frame_size":[640,480]}` |
| `POST` | `/api/scenes` | Multipart `photo` (JPEG/PNG) → `200 {"scene_id","width","height","warnings"}` |
| `DELETE` | `/api/scenes/{scene_id}` | `204` empty body; removes one uploaded scene and clears it if active |
| `GET` | `/api/scenes/{scene_id}/scene` | Built scene descriptor (`ready`, `representation`, `camera`, `mesh`, `layers`, …) |
| `GET` | `/api/scenes/{scene_id}/scene/{asset}` | Whitelisted scene asset (`scene.gltf`, `mesh.bin`, `texture.png`) |
| `POST` | `/offer` | `{"sdp","type":"offer"}` → `{"sdp","type":"answer"}` |

## Upload → depth → scene → active scene

`POST /api/scenes` runs the complete preparation path in one request:

1. Validates the image by content (JPEG/PNG, ≤15 MB, decodable, long side
   ≥1024 px). Missing usable EXIF focal length/sensor width adds the ~65°
   horizontal-FOV warning instead of failing. Validation errors return `400`
   or `413` with a `detail` message.
2. Stores the bytes at `<uploads_dir>/<scene_id>/source.jpg|png`, then runs
   `reconstruction.depth.run` (depth + normals) and
   `reconstruction.scene.build_scene` (layered mesh scene) on a worker thread,
   one upload at a time. The depth model is loaded lazily once and reused.
3. Writes `depth.npy`, `depth.png`, `normals.png` and
   `scene/{scene.gltf,mesh.bin,texture.png,scene.json}` beside the source photo.
4. Sets the process-wide active scene to the new `scene_id`, so the next video
   `POST /offer` attaches the scene renderer without a separate descriptor fetch.
5. If depth or the scene build fails, removes the new upload directory, leaves
   the previous active scene untouched, and returns `503` with a generic
   `detail`. Photo bytes, filenames, paths, and scene ids are never logged or
   returned in error details.

The response body stays exactly `{"scene_id","width","height","warnings"}`.
The depth dependency check is lazy: a base backend install without
`requirements/reconstruction.txt` still serves the Week 1 dummy stream, while
`POST /api/scenes` returns `503` with the missing-dependency message. Set
`WORLDFORGE_UPLOADS_DIR` to override the gitignored `backend/uploads/` root.

## WebRTC renderer and actions

`POST /offer` with a video section attaches a `SceneVideoTrack` (512×512,
10 FPS) when the active scene loads; otherwise it falls back to the Week 1
`DummyVideoTrack` (640×480, 10 FPS). A DataChannel-only offer gets no video
track.

Actions sent on the `actions` DataChannel drive the camera pose and the DiT
hole-refinement worker for that scene. Frame metadata is streamed back on the
same DataChannel as `{"type":"frame", ...}` messages, including the
`generated` object and its user-facing `label`. `RESET` returns the camera to
the shot pose and is camera-only; it does not delete the upload.

## Cleanup and safety

- `DELETE /api/scenes/{scene_id}` validates the id, resolves it inside
  `uploads_dir` (rejecting any path outside the uploads root), stops registered
  scene tracks for that scene, clears the active pointer when it matches, and
  removes the upload directory. Invalid ids return `400`; absent scenes return
  `404`.
- When a peer connection that started or rendered a scene session disconnects
  or fails, its track and refinement worker stop, the active scene clears if it
  matches and no other peer is watching, and the temporary upload directory is
  removed. A scene watched by more than one peer is kept until the last track
  closes; failed negotiation keeps the upload so the next connection can retry.
- On disconnect the frontend also clears its scene state (`RESET` clears the
  scene in `App.tsx`), so the local Three.js viewer is not left pointing at a
  removed upload.

## Run and verify

```bash
pip install -r requirements/base.txt
pip install -r requirements/reconstruction.txt   # enables the upload pipeline
python -m uvicorn backend.app.main:app --port 8000
```

With the backend running (and an active uploaded scene for `--video`):

```bash
python scripts/check_actions.py           # 100 actions, DataChannel ack latency
python scripts/check_actions.py --video   # same loop through the active scene track
python -m scripts.check_week1 --full      # Week 1 regression table, 14/14
```

`--video` also prints receive frame count/resolution/FPS, action → frame
metadata latency (includes the 10 FPS frame wait), and the observed generated
labels.
