"""Interactive simulated AR demo on the Mac (issue AFFO-38): walk through a stage-1a RoboCasa kitchen rebuilt from its
meta.json, switch between the two visits, and see what changed. Illustration only: every mark comes from the
simulator's truth, never from a method.

    paths     where the Mac keeps the RoboCasa install, its assets and the pairs' small files (outside the repository)
    marks     what is drawn, from meta.json (no MuJoCo; tested)
    kitchen   the kitchen rebuilt in RoboCasa with the pair's objects, and each visit's state
    overlay   the marks as MuJoCo decor geoms and labels, and the text panels
    viewer    the window: walking, switching visits, frame rate
    record    the fixed-route MP4 and the reconstruction check (PSNR against the server's frames)
"""
