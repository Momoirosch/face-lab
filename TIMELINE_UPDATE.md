# Timeline and review update

Stop Face Lab, extract this patch into the repository root, overwrite files, restart and hard-refresh (Ctrl+F5). No new dependencies.

- One timeline analysis/cancel button; selected methods are used.
- Progress overlaid on each existing track; legend below tracks; custom hover tooltip with count, reference, IoU, timestamp and review.
- Pan control hidden at 1x; Ctrl+wheel zoom, Shift+wheel pan.
- Combined bounding box overlay and playback speed selector.
- Manual reviews saved in `<run-id>.reviews.json` in the private session directory; existing browser reviews migrated on opening a run. Browser storage remains a fallback. Clear review via method menu.

Existing backend tests passed; review API round trip passed. Browser automation was blocked by the environment; actual layout, playback and webcam remain local acceptance tests. This patch does not implement interval annotations, batch export, or independent parallel inference workers.
