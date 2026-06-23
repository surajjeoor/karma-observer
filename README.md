# YOLO vs RT-DETR on LIRIS — Experimental Protocol

*A controlled comparison of a convolutional one-stage detector (YOLO) against a transformer detector (RT-DETR) for detection-based human action recognition on the LIRIS Human Activities dataset.*

---

## 1. Research question and hypotheses

The 2018 paper (Shinde et al.) reframes human action recognition as **single-frame object detection**: each of the 10 LIRIS actions is a detectable class with a bounding box, and the video label is a majority vote over sampled frames. No optical flow, no temporal modelling. RT-DETR is also a single-frame, NMS-free detector, so this is a clean architectural swap — the problem formulation is held constant.

**Precise question:** Under an identical evaluation protocol, does RT-DETR's spatial attention (encoder self-attention + decoder cross-attention) improve per-frame action localization and recognition on LIRIS relative to a convolutional one-stage detector?

- **H0:** No significant difference in mAP / macro-F1 between RT-DETR and YOLO on LIRIS.
- **H1:** RT-DETR significantly improves detection mAP and/or video-level macro-F1, concentrated in cluttered/occluded/context-dependent classes.

> Note the mechanism is **spatial**, not temporal. Both models are single-frame. Do not claim attention helps with "motion" — there is no temporal channel in either arm.

---