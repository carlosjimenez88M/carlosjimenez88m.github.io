"""Rebuild the current Spanish context notebook without API calls.

The previous catalogue-notebook builder and executed file are retained in the
private editorial-revisions/before-context-renewal snapshot.
"""
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parent / 'research-renewal/build_context_notebook.py'), run_name='__main__')
