"""Stage 2a (issue AFFO-30): explain what changed between two visits of a room, using what the memory knows about
how each part can move (the explanation ladder), and score it against three baselines.

    scene       one stage-1a pair: depth frames of both visits, the memory cloud (visit 1), the observed cloud
                (visit 2), and the units the memory knows (parts with their axes, objects)
    evidence    the shared see-through test of points against depth frames, clusters, rigid transforms
    hypotheses  scoring a rigid explanation in both directions, the 1-D search along a part's axis, ICP
    ladder      the selection rule and the ladder itself (L0 noise line, L1 part along its axis, L2 6-DoF,
                visibility, L3 addition or removal); its ground-truth-registration variant is the upper-bound row
    baselines   latest frame wins, appearance three-way (GEMS-style), SceneDiff's classification rule
    metrics     five-class attribution, state error, false deletions, the G1 verdict
    examples    figures of typical successes and failures (third-party renders: attached, never committed)
"""
