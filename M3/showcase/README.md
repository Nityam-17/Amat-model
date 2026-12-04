# M3 showcase images

24 synthetic crate images (no real photos) that give clean, correct output with the M3 model in this folder.
Damage shown across them: Crack, Broken edge, Hole, Scratch, Water damage, Dent.

| Folder | What |
|---|---|
| `images/` | the 24 input images (`showcase_01.png` ... `showcase_24.png`) - run the model on these |
| `expected-output/` | what M3 draws on each (`.jpg`) + `results.json` (verdict + one box/label per damaged area) |

## Run them in Databricks (after CELL 1 of `../databricks_notebook.py` has made `det`)
```python
import os
SHOW = PKG + "/showcase/images"
for f in sorted(os.listdir(SHOW)):
    r = det.predict(os.path.join(SHOW, f))
    print(f, det.report(r, frame_id=f)["verdict"], [a["class"] for a in r["damage_areas"]])
    display(det.draw(os.path.join(SHOW, f), r))
```

## Or from a terminal (inside the M3 folder)
```bash
python run_folder.py . showcase/images showcase-results.jsonl --draw showcase-drawn/
```
Compare `showcase-drawn/` with `expected-output/`: they should look the same (a box near the threshold can differ slightly on another GPU).
Uses the default threshold from `config.json` (0.09496). If you changed THRESHOLD, results can differ.
