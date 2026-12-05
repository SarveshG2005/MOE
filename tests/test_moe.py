"""
pytest test suite for the Medical-Finance MoE system.
Run with: pytest tests/ -v
"""

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ── Constants ──────────────────────────────────────────────────────────────────
ROUTER_PATH       = "router/final"
CONFIDENCE_THRESH = 0.80
MEDICAL_QUERIES   = [
    "What are the symptoms of type 2 diabetes?",
    "What is the recommended dosage of ibuprofen for fever?",
    "How does chemotherapy work to treat cancer?",
    "What is the difference between MRI and CT scan?",
    "What causes high blood pressure?",
]
FINANCE_QUERIES   = [
    "How do I calculate the P/E ratio of a stock?",
    "What is dollar cost averaging?",
    "How does compound interest work?",
    "What is the difference between a mutual fund and an ETF?",
    "How do central banks control inflation?",
]
AMBIGUOUS_QUERIES = [
    # Known failure — should route to finance
    ("How is the premium for a health insurance plan calculated?", "finance"),
]

# ── Fixtures ───────────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def router():
    """Load router once for the entire test session."""
    tokenizer = AutoTokenizer.from_pretrained(ROUTER_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(
        ROUTER_PATH, num_labels=2
    )
    model.eval()
    return tokenizer, model

def predict(query, tokenizer, model):
    """Run router inference and return (domain, confidence, scores)."""
    inputs = tokenizer(
        query, return_tensors="pt", truncation=True, max_length=512
    )
    with torch.inference_mode():
        logits = model(**inputs).logits
    probs    = F.softmax(logits, dim=-1)[0]
    label_id = torch.argmax(probs).item()
    labels   = {0: "medical", 1: "finance"}
    domain   = labels[label_id]
    confidence = float(probs[label_id])
    scores   = {labels[i]: float(probs[i]) for i in range(2)}
    return domain, confidence, scores

# ── Router tests ───────────────────────────────────────────────────────────────
class TestRouterLoads:
    def test_tokenizer_loads(self):
        """Tokenizer must load from router/final without error."""
        tokenizer = AutoTokenizer.from_pretrained(ROUTER_PATH)
        assert tokenizer is not None

    def test_model_loads(self):
        """Model must load with 2 output labels."""
        model = AutoModelForSequenceClassification.from_pretrained(
            ROUTER_PATH, num_labels=2
        )
        assert model.config.num_labels == 2

    def test_model_has_correct_architecture(self):
        """Model base must be DeBERTa."""
        model = AutoModelForSequenceClassification.from_pretrained(
            ROUTER_PATH, num_labels=2
        )
        assert "deberta" in model.config.model_type.lower()


class TestRouterInference:
    def test_output_shape(self, router):
        """Router must return domain string and float confidence."""
        tokenizer, model = router
        domain, confidence, scores = predict(
            "What is the dosage of aspirin?", tokenizer, model
        )
        assert domain in ("medical", "finance")
        assert 0.0 <= confidence <= 1.0
        assert set(scores.keys()) == {"medical", "finance"}

    def test_scores_sum_to_one(self, router):
        """Softmax scores must sum to 1.0."""
        tokenizer, model = router
        _, _, scores = predict("What is a hedge fund?", tokenizer, model)
        assert abs(scores["medical"] + scores["finance"] - 1.0) < 1e-3

    @pytest.mark.parametrize("query", MEDICAL_QUERIES)
    def test_medical_queries_routed_correctly(self, router, query):
        """All clear medical queries must route to medical."""
        tokenizer, model = router
        domain, confidence, _ = predict(query, tokenizer, model)
        assert domain == "medical", f"Expected medical, got {domain} for: {query}"
        assert confidence >= CONFIDENCE_THRESH, (
            f"Low confidence {confidence:.3f} for: {query}"
        )

    @pytest.mark.parametrize("query", FINANCE_QUERIES)
    def test_finance_queries_routed_correctly(self, router, query):
        """All clear finance queries must route to finance."""
        tokenizer, model = router
        domain, confidence, _ = predict(query, tokenizer, model)
        assert domain == "finance", f"Expected finance, got {domain} for: {query}"
        assert confidence >= CONFIDENCE_THRESH, (
            f"Low confidence {confidence:.3f} for: {query}"
        )

    @pytest.mark.parametrize("query,expected_domain", AMBIGUOUS_QUERIES)
    def test_known_ambiguous_queries(self, router, query, expected_domain):
        """Known ambiguous query must route to documented domain."""
        tokenizer, model = router
        domain, confidence, _ = predict(query, tokenizer, model)
        assert domain == expected_domain, (
            f"Expected {expected_domain}, got {domain} for: {query}"
        )

    def test_high_confidence_on_clear_queries(self, router):
        """Unambiguous queries must exceed 0.95 confidence."""
        tokenizer, model = router
        clear_cases = [
            ("What are the side effects of paracetamol?", "medical"),
            ("What is the yield curve inversion?", "finance"),
        ]
        for query, expected in clear_cases:
            domain, confidence, _ = predict(query, tokenizer, model)
            assert domain == expected
            assert confidence >= 0.95, (
                f"Expected confidence >= 0.95, got {confidence:.3f} for: {query}"
            )

    def test_benchmark_accuracy(self, router):
        """Router must achieve >= 95% accuracy on the 10 parametrized queries."""
        tokenizer, model = router
        all_queries = (
            [(q, "medical") for q in MEDICAL_QUERIES] +
            [(q, "finance") for q in FINANCE_QUERIES]
        )
        correct = sum(
            1 for q, expected in all_queries
            if predict(q, tokenizer, model)[0] == expected
        )
        accuracy = correct / len(all_queries)
        assert accuracy >= 0.95, f"Accuracy {accuracy:.2%} below 95% threshold"


# ── Cache tests ────────────────────────────────────────────────────────────────
class TestAnswerCache:
    def test_cache_loads(self):
        """answer_cache.json must exist and be valid JSON."""
        import json
        with open("answer_cache.json", "r") as f:
            cache = json.load(f)
        assert isinstance(cache, dict)
        assert len(cache) > 0

    def test_cache_has_both_domains(self):
        """Cache must contain at least one medical and one finance answer."""
        import json
        with open("answer_cache.json", "r") as f:
            cache = json.load(f)
        domains = {v["domain"] for v in cache.values()}
        assert "medical" in domains, "Cache missing medical answers"
        assert "finance" in domains, "Cache missing finance answers"

    def test_cache_entries_have_required_fields(self):
        """Every cache entry must have domain and answer fields."""
        import json
        with open("answer_cache.json", "r") as f:
            cache = json.load(f)
        for query, entry in cache.items():
            assert "domain" in entry, f"Missing domain in cache entry: {query}"
            assert "answer" in entry, f"Missing answer in cache entry: {query}"
            assert entry["domain"] in ("medical", "finance")
            assert len(entry["answer"]) > 10, f"Answer too short for: {query}"


# ── Config tests ───────────────────────────────────────────────────────────────
class TestConfig:
    def test_config_imports(self):
        """config.py must import without error."""
        import config
        assert hasattr(config, "LABELS")
        assert hasattr(config, "ROUTER_PATH")
        assert hasattr(config, "MEDICAL_MODEL")
        assert hasattr(config, "FINANCE_MODEL")

    def test_labels_correct(self):
        """LABELS must map 0→medical, 1→finance."""
        import config
        assert config.LABELS[0] == "medical"
        assert config.LABELS[1] == "finance"

    def test_router_path_exists(self):
        """router/final directory must exist with model files."""
        from pathlib import Path
        router_dir = Path("router/final")
        assert router_dir.exists(), "router/final directory not found"
        assert (router_dir / "config.json").exists()
        assert (router_dir / "model.safetensors").exists()
        assert (router_dir / "tokenizer.json").exists()