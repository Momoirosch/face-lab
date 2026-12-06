# Evaluation update

Stop the server, extract over the existing Face Lab project, restart with `start.bat`, and hard-refresh the browser. No new dependencies. Existing sessions remain in place.

Use the timeline zoom controls and pan slider to inspect intervals. The reference detector is selectable; colours indicate disagreement, not verified accuracy. The bounding boxes use greedy one-to-one matching by IoU (default 0.5). Skin coverage is not a face detection score.

Use the method panel's ⋯ menu to re-run a single method on a static image or on an existing completed video run, or to mark a sampled frame correct, partial, wrong, or uncertain. Video re-render uses the saved run settings and sampling timestamps, not the currently edited settings. Reviews are stored in the current browser's local storage; export review CSV before clearing browser data. Review counts describe only labelled frames. Cancellation is cooperative and cannot interrupt a currently executing model call. Initial model loading may take time; its progress is indeterminate.

The timeline export shows the visible time window. Existing comparison PNG export includes sampled timestamp and review labels. The original video panel may be between samples; pause at the sample timestamp for an exact comparison. Existing cached results can be reopened without new inference.

Tests: `\.venv\Scripts\python.exe -m unittest discover -s tests -q` (from PowerShell use ` .\.venv\Scripts\python.exe ...`). Backend synthetic-video tests include rerender preservation. Real browser interaction and neural model inference need local testing.
