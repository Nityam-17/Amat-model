# Databricks notebook source
# MAGIC %md
# MAGIC # Crate defect detector - M3 (one logo-aware model)
# MAGIC **Only ONE cell is required: "CELL 1 - LOAD".** It joins the weight parts (stored in git as 2 parts), loads M3 and gives you `det`.
# MAGIC ```python
# MAGIC r = det.predict(image)            # image = file path, PIL image or RGB numpy array
# MAGIC r["damage_areas"]                 # ONE box + label per damaged area (show these)
# MAGIC det.report(r, frame_id="x.jpg")   # verdict JSON: DAMAGE_DETECTED / NO_DEFECT_DETECTED + damage records
# MAGIC det.draw(image, r)                # annotated PIL image
# MAGIC ```
# MAGIC Full steps: README-M3.md in this folder.

# COMMAND ----------
# CELL 0 - install, ONLY if the cluster has no torch / torchvision.
# Use the SAME index URL + trusted host as your other AMAT notebooks. Do NOT paste that URL into shared files (it has a token).
# %pip install torch torchvision pillow numpy --index-url <YOUR INDEX URL> --trusted-host=serverless-ml-trn.amat.com
# dbutils.library.restartPython()

# COMMAND ----------
# ===================== CELL 1 - LOAD (the only cell you must run) =====================
PKG       = "/Workspace/Users/<you>/Amat-model/M3"   # this M3 folder (contains crate_detector.py + config.json + models/)
MODE      = "m3"                                      # the only mode in this folder
THRESHOLD = None                                      # None = 0.09496 from config.json; raise (e.g. 0.4) if new crates get too many boxes
DROP      = []                                        # e.g. ["Water damage"] to hide that class
import sys; sys.path.append(PKG)
from crate_detector import CrateDetector
det = CrateDetector(PKG, mode=MODE, threshold=THRESHOLD, drop_classes=DROP)   # first run joins the 2 weight parts into /tmp (~30 s)
print("ready | mode", det.mode, "| threshold", det.threshold, "| device", det.dev, "| models", list(det.models))
# =====================================================================================

# COMMAND ----------
# OPTIONAL - check one image (change the path)
# IMG = "/Workspace/Users/<you>/crate-images/crate_0001.jpg"
# r = det.predict(IMG); print(det.report(r, frame_id=IMG)); display(det.draw(IMG, r))

# COMMAND ----------
# OPTIONAL - self-test (should print ALL OK on GPU)
# %sh cd /Workspace/Users/<you>/Amat-model/M3 && python selftest.py
