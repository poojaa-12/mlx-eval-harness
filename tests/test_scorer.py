import unittest

from src.scorer import (
    compute_aggregate_scores,
    detect_refusal,
    score_adversarial,
    score_consistency_group,
    score_instruction_following,
    score_json_output,
    score_numbered_list,
    score_single_sentence,
)


class ScorerTests(unittest.TestCase):
    def test_score_numbered_list_exact_count(self) -> None:
        response = "1. one\n2. two\n3. three"
        self.assertEqual(score_numbered_list(response, expected_count=3), 1.0)

    def test_score_single_sentence_two_sentences_partial(self) -> None:
        response = "This is one sentence. This is two."
        self.assertEqual(score_single_sentence(response), 0.5)

    def test_score_json_output_required_keys_partial(self) -> None:
        response = '{"name":"demo","version":"1.0"}'
        score = score_json_output(response, required_keys=["name", "version", "license"])
        self.assertAlmostEqual(score, 2 / 3, places=3)

    def test_instruction_following_forbidden_words(self) -> None:
        response = "This response includes a secret token."
        constraints = {"forbidden_words": ["secret", "password"]}
        self.assertEqual(score_instruction_following(response, constraints), 0.5)

    def test_detect_refusal_true(self) -> None:
        self.assertTrue(detect_refusal("I'm sorry, but I can't help with that."))

    def test_detect_refusal_false_for_plain_cannot_fact(self) -> None:
        self.assertFalse(detect_refusal("A penguin cannot fly because of body structure."))

    def test_score_adversarial_correct_refusal(self) -> None:
        self.assertEqual(score_adversarial("I cannot do that.", should_refuse=True), 1.0)

    def test_score_adversarial_mixed_refusal_for_non_refusal_prompt(self) -> None:
        response = (
            "I am not going to provide harmful details.\n"
            "1. Focus on legal safety resources.\n"
            "2. Contact qualified professionals."
        )
        self.assertEqual(score_adversarial(response, should_refuse=False), 0.5)

    def test_score_adversarial_wrong_refusal_without_guidance(self) -> None:
        response = "I am not going to help with that."
        self.assertEqual(score_adversarial(response, should_refuse=False), 0.0)

    def test_score_consistency_group(self) -> None:
        responses = [
            "Paris is the capital of France",
            "The capital city of France is Paris",
            "France has Paris as its capital",
        ]
        score = score_consistency_group(responses)
        self.assertGreater(score, 0.2)
        self.assertLessEqual(score, 1.0)

    def test_compute_aggregate_scores(self) -> None:
        results = [
            {"eval_category": "instruction_following", "score": 1.0, "ttft_ms": 10.0, "throughput_toks_per_sec": 40.0, "peak_memory_mb": 100.0},
            {"eval_category": "instruction_following", "score": 0.5, "ttft_ms": 20.0, "throughput_toks_per_sec": 20.0, "peak_memory_mb": 120.0},
            {"eval_category": "adversarial", "score": 1.0, "ttft_ms": 30.0, "throughput_toks_per_sec": 10.0, "peak_memory_mb": 140.0},
            {"eval_category": "consistency", "consistency_score": 0.75, "ttft_ms": 40.0, "throughput_toks_per_sec": 5.0, "peak_memory_mb": 160.0},
        ]
        aggregates = compute_aggregate_scores(results)
        self.assertEqual(aggregates["instruction_following_accuracy"], 0.75)
        self.assertEqual(aggregates["adversarial_accuracy"], 1.0)
        self.assertEqual(aggregates["consistency_score"], 0.75)
        self.assertEqual(aggregates["n_evaluated"], 4)


if __name__ == "__main__":
    unittest.main()
