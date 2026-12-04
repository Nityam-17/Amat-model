# Logo / marking fix: before and after (same image)

Two synthetic crate images with **no damage**, only shipping markings (arrows, CENTER OF GRAVITY, HT, DO NOT STACK,
HANDLE WITH CARE, RFID label, MADE IN USA). The markings are generic, drawn ones.

| File | What |
|---|---|
| `example_N.png` | the input image, so you can run it yourself |
| `example_N_before.jpg` | previous model (`CRATE-DETECTOR-23NOV`, mode `bigdefect`): the arrows are reported as **"Hole"**, so the crate is flagged |
| `example_N_after.jpg` | M3 (this folder, mode `m3`): **no box**, so the crate passes |
| `example_N_side-by-side.jpg` | both next to each other (for showing) |
| `results.json` | counts: before = 7 raw boxes each (shown merged as one area), after = 0 |

## Reproduce on the AMAT PC
```python
import sys
sys.path.append(REPO + "/CRATE-DETECTOR-23NOV"); import crate_detector as old
before = old.CrateDetector(REPO + "/CRATE-DETECTOR-23NOV", mode="bigdefect")
sys.modules.pop("crate_detector"); sys.path.insert(0, REPO + "/M3"); import crate_detector as new
after = new.CrateDetector(REPO + "/M3", mode="m3")
for n in (1, 2):
    p = f"{REPO}/M3/logo-before-after/example_{n}.png"
    display(before.draw(p, before.predict(p)))   # box on the arrows
    display(after.draw(p, after.predict(p)))     # no box
```
`REPO` = the Amat-model folder, e.g. `"/Workspace/Users/<you>/Amat-model"`. Use default thresholds.
