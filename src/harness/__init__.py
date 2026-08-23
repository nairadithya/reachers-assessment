"""Mosaic assignment, Question 1: learned world models vs the CV-KF baseline.

Layout:
    data.py               scenario constants, ground truth, frozen dataset file
    loop.py               the event-driven loop every tracker must run through
    evals.py              metrics, reports, comparison table, golden check
    implementations/      the ONE swappable component: Tracker subclasses
    cli.py                console entry point (`uv run harness`)
"""
from .cli import main

__all__ = ["main"]
