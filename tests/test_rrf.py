from atlas_rag.core.utils import reciprocal_rank_fusion


def test_rrf_prefers_documents_seen_across_rankings():
    rankings = {
        "dense": ["a", "b", "c"],
        "sparse": ["b", "d", "a"],
    }
    fused = reciprocal_rank_fusion(rankings, k=60)
    ordered = list(fused.keys())
    assert ordered[0] in {"a", "b"}
    assert fused["b"] > fused["d"]
