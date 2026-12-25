import unittest
from routing import define_term, route_query, use_calculator


class RoutingTests(unittest.TestCase):
    def test_models(self):
        for query in ("RTX 4070", "What is ISO 9001?", "Is Pixel 8 waterproof?"):
            self.assertEqual(route_query(query), "number_theory")
        self.assertEqual(route_query("Tell me about Steam Deck"), "rag_llm")

    def test_maths(self):
        self.assertEqual(route_query("What is (5 + 2) / 2?"), "calculator")
        self.assertEqual(use_calculator("Calculate 2 * (5 - 3)"), "4")
        self.assertEqual(use_calculator("3 / 0"), "Cannot divide by zero.")
        for invalid in ("2**80", "sum(2)", "4//2", "9" * 200):
            self.assertTrue(use_calculator(invalid).startswith("Use"))

    def test_dictionary(self):
        self.assertEqual(route_query("Define GPU"), "dictionary")
        self.assertIn("Graphics", define_term("Define GPU"))
        self.assertIn("Unknown", define_term("define something"))
