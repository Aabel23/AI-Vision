# =============================================================================
#  FILE     : src/check/__init__.py
#  MODULE   : check
#  STATUS   : IN DEVELOPMENT
#  LOCKED ON: (not locked)
# -----------------------------------------------------------------------------
#  PURPOSE
#      Mark src/check as a package so its tools run with "python -m".
#
#  INTRODUCTION
#      src/check holds tools that answer "is the system computing the right
#      thing?", as opposed to src/detect and src/image_process, which do the
#      computing. Nothing in the running network imports anything from here:
#      the arrow points one way only, so a broken check can never break a
#      training run.
#
#      Every tool here writes its report into src/result/visualizer/ and
#      prints the same numbers to the terminal.
#
#  CONTENTS
#      - (nothing; this file only marks the folder as a package)
#
#  DEPENDS ON (what this file needs)
#      - nothing
#
#  USED BY (who needs this file)
#      - Python itself, to import src.check.* modules
#
#  RUN STANDALONE
#      Not meant to be. Run one of the tools instead, for example:
#          python -m src.check.gradient_check
# =============================================================================
