"""Relationship extractors — each module produces a list of
``Relationship`` instances from one slice of the on-disk pipeline outputs.

The orchestrator in ``relationship_engine.builder`` calls each extractor
in turn, dedupes the combined output, and writes the final JSON.
"""
