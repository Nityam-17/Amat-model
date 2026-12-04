# M3: crate damage model (logo-aware), switch guide

This folder has **everything needed to run M3**, separate from the main package (`CRATE-DETECTOR-23NOV/`).
Nothing in `CRATE-DETECTOR-23NOV/` was changed; the current job keeps working as it is.

**Giving this to Claude or another AI assistant?** Give it this file, `README-M3.md`, and ask it to follow
**section 4 (switch the existing AMAT job)** or **section 3 (run M3 on its own)**. Section 8 lists the exact edits
for an assistant.

---

## 1. What M3 is

- One Faster R-CNN damage detector, the same architecture and file format as `mB_bigdefect.pt` in the main package.
- It is **logo-aware**: trained to ignore printed logos, FRAGILE / handling labels, CoG / RFID labels and symbols,
  so markings are not reported as damage.
- It was further trained on labelled photos of real crates.
- 6 damage types: Crack, Dent, Water damage, Scratch, Hole, Broken edge.
- It has the same output as the main package: `predict()`, `damage_areas`, `report()` and `draw()` are unchanged.

## 2. What is in this folder

| File | What it is |
|---|---|
| `crate_detector.py` | the code (same as the main package) |
| `config.json` | one model `M3` → `models/M3_crate.pt`, one mode `m3`, threshold `0.09496` |
| `models/M3_crate.pt.part00`, `.part01` | the weights, split in 2 parts (GitHub refuses files > 100 MB) |
| `weights_manifest.json` | size + sha256 of the whole weight file |
| `databricks_notebook.py` | ready notebook: one cell loads M3 |
| `run_folder.py` | same from a terminal: a folder of photos → JSON lines (+ drawn boxes) |
| `selftest.py`, `selftest/` | 3 sample images + expected answers → must print `ALL OK` |
| `requirements.txt` | torch, torchvision, numpy, pillow |
| `logo-before-after/` | 2 images: previous model flags markings as damage, M3 on the same image does not (see its README) |
| `showcase/` | 24 synthetic demo images + the expected M3 output for each (see `showcase/README.md`) |

**The weight file**

| | |
|---|---|
| Name | `M3_crate.pt` |
| Size | 173,483,849 bytes |
| sha256 | `1efe1ac582f6259cbf52b9b22ec4e105dadaf45a316672b964f3d75a45ba6f44` |

You normally do **not** join the parts yourself: `crate_detector.py` joins them on first load into
`<temp>/crate_detector_weights/M3_crate.pt` (e.g. `/tmp` on Databricks), byte-identical.
If you need the whole file (for section 4), join by hand:

```bash
# Linux / Mac / Databricks %sh
cat models/M3_crate.pt.part00 models/M3_crate.pt.part01 > M3_crate.pt
sha256sum M3_crate.pt          # must print 1efe1ac5...6f44
```
```bat
:: Windows (cmd)
copy /b models\M3_crate.pt.part00 + models\M3_crate.pt.part01 M3_crate.pt
certutil -hashfile M3_crate.pt SHA256
```
```python
# Python (anywhere)
import hashlib
with open("M3_crate.pt", "wb") as o:
    for p in ["models/M3_crate.pt.part00", "models/M3_crate.pt.part01"]: o.write(open(p, "rb").read())
print(hashlib.sha256(open("M3_crate.pt", "rb").read()).hexdigest())   # 1efe1ac5...6f44
```

---

## 3. Option A: run M3 on its own (simplest)

1. Get the repo into Databricks: **Workspace → Create → Git folder** with `https://github.com/Nityam-17/Amat-model`,
   or `git pull` if it is already there. You need the `M3/` folder including `M3/models/*.part00/.part01`.
2. Import `M3/databricks_notebook.py` as a notebook (or open it from the Git folder).
3. In **CELL 1** set `PKG` to the M3 folder, e.g. `"/Workspace/Users/<you>/Amat-model/M3"`. Leave `MODE = "m3"`.
4. If torch is missing, run CELL 0 with your usual AMAT index URL. **Never write that URL into shared files.**
5. Run CELL 1. It must print:
   ```
   ready | mode m3 | threshold 0.09496 | device cuda | models ['M3']
   ```
6. Check (optional): `%sh cd /Workspace/Users/<you>/Amat-model/M3 && python selftest.py` → `ALL OK`.
7. Use it:
   ```python
   r = det.predict("/path/crate.jpg")
   print(det.report(r, frame_id="crate.jpg"))     # DAMAGE_DETECTED / NO_DEFECT_DETECTED
   display(det.draw("/path/crate.jpg", r))        # one box + label per damaged area
   ```

From a terminal:
```bash
cd M3
python selftest.py
python run_folder.py . photos/ results.jsonl --draw drawn/
```

---

## 4. Option B: switch the EXISTING AMAT damage job to M3

This is for the job that today runs `DAMAGE_MODE = "bigdefect"` from `damage_deploy/detector/`. Only the damage detector
changes. The logo / face parts of the notebook are untouched. No code edits are needed: you add 1 file, make 2 JSON
edits and change 1 notebook line.

> Paths below use the current workspace layout
> `/Workspace/Users/noel_lawrence@contractor.amat.com/Crate_anomaly_v2/damage_deploy/detector/`.
> If yours differs, use the folder that holds `config.json`, `weights_manifest.json` and `models/mB_bigdefect.pt`.

**Step 1: get the whole weight file.** Join the two parts into `M3_crate.pt` (section 2) and check the sha256.

**Step 2: put it next to the other models.**
```
.../damage_deploy/detector/models/M3_crate.pt
```
If the workspace refuses a 173 MB file, store it the same way `mB_bigdefect.pt` is stored there: as split parts
(just copy `M3_crate.pt.part00` + `.part01` into that `models/` folder; `crate_detector.py` joins them) or on a Volume path.

**Step 3: edit `damage_deploy/detector/config.json`.** Add ONE model and ONE mode and leave everything else as it is.

Inside `"models": { ... }` add:
```json
"M3": {"kind": "frcnn", "sizes": "16,32,64,128,256", "ratios": "0.5,1,2", "topn": "2000,1000", "dets": 100, "fp16": false,
       "file": "M3_crate.pt", "about": "M3 logo-aware model trained on crate photos (4 Dec 2026)"}
```
Inside `"modes": { ... }` add:
```json
"m3": {"models": ["M3"], "threshold": 0.09496, "note": "M3 single model; raise threshold if too many boxes"}
```
Watch the commas between entries; JSON breaks on a missing or extra comma. Check with
`python -c "import json; json.load(open('config.json'))"`.

**Step 4: edit `damage_deploy/detector/weights_manifest.json`.** Copy the `mB_bigdefect.pt` entry and change it to:
```
file M3_crate.pt | bytes 173483849 | sha256 1efe1ac582f6259cbf52b9b22ec4e105dadaf45a316672b964f3d75a45ba6f44
```
In dev mode the notebook prints `sha256 recorded: True/False`. It must say **True** after this.

**Step 5: in the notebook, cell 2 (EDIT HERE), change ONE line.**
```python
DAMAGE_MODE = "m3"          # was "bigdefect"
```
Keep `THRESHOLD = None` (it uses 0.09496 from config.json). Leave `DROP_CLASSES`, `DAMAGE_RULES` and `DAMAGE_INPUT` unchanged.

**Step 6: test before the client job uses it.** Run with `dev_mode=true` on 2-3 images.
- It must print: `detector: mode=m3 threshold=0.09496 ... models=['M3'] ... sha256 recorded: True`
- Try one crate with a logo / FRAGILE / symbol: there should be no damage box on the marking.
- Try one damaged crate: there should be a box on the damage.

**Rollback:** set `DAMAGE_MODE = "bigdefect"` again. Nothing was removed, so the old mode still works.

---

## 4b. Demo images

`showcase/images/` has 24 synthetic crate images that M3 handles cleanly, and `showcase/expected-output/` has what it should draw.
After CELL 1, run the loop in `showcase/README.md` to show them, or from a terminal:
`python run_folder.py . showcase/images showcase-results.jsonl --draw showcase-drawn/`.

## 5. Threshold (how many boxes)

- The starting threshold is **0.09496** (in `config.json`).
- If new crates get **too many boxes**, raise it. Try `0.3`, then `0.5`:
  - notebook: `THRESHOLD = 0.3`
  - Python: `CrateDetector(PKG, mode="m3", threshold=0.3)`
- Lower = more damage found + more false boxes; higher = fewer of both.
- To see every candidate box before the threshold, use `det.predict_raw(image)` (1024-px coordinates).

## 6. What to expect from the self-test

```
m3  crate_000256.png: OK  flagged=True defects=96 (expected 96)
m3  crate_000794.png: OK  flagged=True defects=7 (expected 7)
m3  crate_200242.png: OK  flagged=False defects=0 (expected 0)
ALL OK
```
`defects` counts every raw box; `damage_areas` merges overlapping ones into one box per damaged area (that's what to show).
On another GPU a box near the threshold can differ; big differences mean a setup problem (wrong file, torch missing).

## 7. Troubleshooting

| Message | Fix |
|---|---|
| `models/M3_crate.pt not found and no M3_crate.pt.part* files` | The parts weren't pulled: `git pull`, or copy `models/*.part00/.part01` into the folder |
| `mode must be one of [...]` | `config.json` has no `"m3"` mode (section 4, step 3), or `PKG` points at the wrong folder |
| `sha256 recorded: False` | The manifest entry is missing or wrong (section 4, step 4), or the file is corrupt; re-join it and check the sha256 |
| JSON error on load | A comma is missing or extra in `config.json`; check with `python -c "import json; json.load(open('config.json'))"` |
| Too many boxes | Raise the threshold (section 5) |
| `No module named torch` | Run CELL 0 with the AMAT index URL |

## 8. For an AI assistant: exact edits for section 4

Do exactly this, nothing else:
1. Produce `M3_crate.pt` by concatenating `M3/models/M3_crate.pt.part00` then `.part01` (binary, in that order) and verify
   sha256 `1efe1ac582f6259cbf52b9b22ec4e105dadaf45a316672b964f3d75a45ba6f44` and size `173483849`.
2. Place it at `damage_deploy/detector/models/M3_crate.pt` (or copy the two parts there instead).
3. In `damage_deploy/detector/config.json`, add key `"M3"` under `"models"` and key `"m3"` under `"modes"` with the exact JSON from
   section 4, step 3. Do not change or remove any existing key. Validate the JSON.
4. In `damage_deploy/detector/weights_manifest.json`, add an entry for `M3_crate.pt` in the same shape as the existing
   `mB_bigdefect.pt` entry, with bytes `173483849` and the sha256 above.
5. In the notebook's EDIT HERE cell, set `DAMAGE_MODE = "m3"`. Change no other line.
6. Run once in dev mode and confirm the printed line shows `mode=m3`, `models=['M3']`, `sha256 recorded: True`.
7. Do not write the pip index URL (it contains a token) into any file. Do not modify `crate_detector.py`.
