# Where Whittle's tools keep models and work files; sourced by the shell scripts (tools/whittle_paths.py is
# the Python side).
#   WHITTLE_MODELS  the model files (default ~/models/whittle)
#   WHITTLE_HOME    work files: Python environments, results, pinned tools such as macmon, cloned sources
#                   (default ~/.whittle)
_whittle_legacy=${WB:-${WHITTLE_BENCH_DIR:-}}  # an older setup's single folder (work files and models/)
WHITTLE_HOME=${WHITTLE_HOME:-${_whittle_legacy:-$HOME/.whittle}}
WHITTLE_MODELS=${WHITTLE_MODELS:-${_whittle_legacy:+$_whittle_legacy/models}}
WHITTLE_MODELS=${WHITTLE_MODELS:-$HOME/models/whittle}
export WHITTLE_HOME WHITTLE_MODELS
unset _whittle_legacy
