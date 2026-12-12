# MyClipAI stream update

Extract to a separate folder and run run.bat. Enable Face tracking in Settings > AI helpers. Use Auto and 9:16 for landscape streams. Facecam forces gameplay when a camera is found. Fit keeps the entire source. The pre-job preview is illustrative.

Auto samples six frames per clip. It checks repeated face positions, speech keywords and motion outside the cameras. It chooses one layout for the clip. Small or moving faces, game characters, mixed topics and missing transcripts can fool it. No stable box means Fit unless a saved box exists. A saved box restricts the search. Gameplay is cropped symmetrically. Any overlapping webcam rectangle is covered in dark pixels because the underlying scene is unavailable. Talk uses the full canvas with soft padding for wide crops. Two speakers stack vertically in Talk.

Set Streamer credit for local files or reposts. Otherwise the source channel or uploader is used when available. Check it before publishing and clear manual names before changing streamers. Credit stays on with captions off. Caption changes address timing, line length and placement. Recognition errors still need word edits.

For saved clips with source media available, open Facecam, choose a layout and save. Hover the selector for the decision reason. To set two people manually, frame the second person, click Set as second, then frame the first. Moving the primary box alone resets detected portraits. Single removes the second. Live clips use the same planner but may lack source media for later edits.

## JARVIS

From this folder after initial setup, run

    .venv\Scripts\python.exe jarvis.py "stream.mp4" --streamer "Creator" --layout auto --count 4 --out "clips"

A supported video link also works. Layout accepts auto, facecam, talk or fit. Read stdout as JSON and stderr as progress. Check the exit code, warnings and each clip's plan for layout, reason, credit and camera boxes. This command runs a new job using default settings without a cloud LLM connection. It does not install or configure a separate JARVIS assistant.
