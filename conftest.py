# Empty on purpose. Its only job is to mark this directory as a pytest
# rootdir so `graph_agent.py` and `config.py` (which use plain top-level
# imports, not package-relative ones) are importable during test collection
# regardless of where `pytest` is invoked from.
