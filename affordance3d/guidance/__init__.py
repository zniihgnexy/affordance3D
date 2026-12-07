"""AR action guidance (stage 2, RQ2): action primitives, ground-truth restore tasks from stage-1a pairs, scoring.

    primitives.py  JSON-serialisable steps (articulate, move_object, take_away, missing) and tasks (ordered steps)
    tasks.py       ground-truth restore tasks and contact regions from one pair's meta.json
    score.py       predicted tasks against ground truth: per step, per task, and a bootstrapped summary
"""
