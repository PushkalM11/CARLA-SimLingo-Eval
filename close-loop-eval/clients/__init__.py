"""Inference-side (client) package for close-loop CARLA driving.

Holds the shared, model-agnostic framework (``wire_protocol``, ``harness``) plus one
self-contained subpackage per model. This evaluation distribution retains the
``simlingo/`` implementation. A model is
added by dropping a new subpackage here; nothing in the shared framework changes.
"""
