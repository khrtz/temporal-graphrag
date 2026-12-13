"""Tests for query classifier."""

from temporal_graphrag.query.classifier import QueryType, classify_fast


def test_relational_keywords():
    assert classify_fast("ドラッカーとアドラーの共通点は？") == QueryType.RELATIONAL


def test_temporal_keywords():
    assert classify_fast("リーダーシップについて考えが変わった？") == QueryType.TEMPORAL


def test_contradiction_keywords():
    assert classify_fast("ノートに矛盾はある？") == QueryType.CONTRADICTION


def test_exploratory_keywords():
    assert classify_fast("最近の読書のパターンは？") == QueryType.EXPLORATORY


def test_simple_returns_none():
    # Simple queries don't match any keyword pattern → returns None (falls to LLM)
    result = classify_fast("思考の整理学の要点は？")
    assert result is None
