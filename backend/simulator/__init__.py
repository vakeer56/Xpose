"""Feed simulator: plays the outside world.

Reads data/manifest.csv, streams synthetic posts into ``posts`` and writes labels
only to the evaluation collection. Agent code (app/) must never import this package.
"""
