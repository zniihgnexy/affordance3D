"""MultiScan rescans (stage 1b, issue AFFO-29): pairs of scans of one real scene, and the same part in both scans.

MultiScan (3dlg-hcvc/MultiScan on the Hugging Face hub, gated, CC BY-NC 4.0) scans each scene one or more times;
between two scans people opened or closed doors, drawers, windows and lids. Every scan has its own part ids, so the
same physical part is found again by geometry: both scans are put in one frame with the dataset's alignment, and each
articulated part is matched by its joint (type, axis direction, axis line, origin).

Modules:
- `hub`: read single files out of a scan's zip by HTTP range requests (the login is huggingface_hub's own).
- `annotations`: articulated parts as `Joint` records; the alignment chain of a scene; units.
- `pairing`: adjacent scan pairs; the part-matching rule; state changes.
- `state_audit`: what `state` means, checked on the annotations and on the meshes.
- `stats`: counts and distributions of the changes.
- `mesh`, `figure`: the per-face part ids of a scan's mesh, and the side-by-side check pages.
- `stages`: the stages of `scripts/multiscan_pairs.py`.

Conventions:
- every 4 x 4 transform in MultiScan is 16 numbers in column-major order (dataset documentation);
- an articulation's origin and axis are in the scan's own frame (z up); its `state` is radians for rotation and
  metres for translation;
- a scan pair (a, b) is two consecutive scans of one scene; all geometry of a pair is given in scan a's frame;
- MultiScan data and images drawn from it are never committed to the repository.
"""
