import unittest

from astrosoft_dataset.enrichment.entity_match import (
    CONFLICT,
    MATCH,
    UNKNOWN,
    entity_relation,
    entity_tokens,
    is_note_like,
)


class IsNoteLikeTests(unittest.TestCase):
    def test_note_patterns(self):
        for text in ["second marriage", "age 37", "statue unveiled by the mayor",
                     "born in Paris", "21st century award", "4th place", "died young"]:
            self.assertTrue(is_note_like(text), text)

    def test_names_are_not_notes(self):
        for text in ["Nobel Prize in Literature", "Il pagliaccio",
                     "victoires de la musique male artist of the year",
                     "Festival degli sconosciuti", "message board", "Stage Award"]:
            self.assertFalse(is_note_like(text), text)


class EntityTokensTests(unittest.TestCase):
    def test_none_and_blank_give_none(self):
        for value in [None, "", "   ", 42]:
            self.assertIsNone(entity_tokens(value))

    def test_note_gives_none(self):
        self.assertIsNone(entity_tokens("second marriage"))

    def test_stopwords_and_generic_removed(self):
        self.assertEqual(entity_tokens("Order of Merit"), frozenset({"merit"}))
        self.assertEqual(entity_tokens("Nobel Prize in Literature"), frozenset({"nobel", "literature"}))

    def test_all_generic_keeps_generic_tokens(self):
        self.assertEqual(entity_tokens("Grand Cross"), frozenset({"grand", "cross"}))

    def test_stopwords_only_gives_none(self):
        self.assertIsNone(entity_tokens("the of and"))

    def test_fold_accents_and_case(self):
        self.assertEqual(entity_tokens("Légion d'honneur"), entity_tokens("legion d honneur"))
        self.assertEqual(entity_tokens("Légion d'honneur"), frozenset({"legion", "honneur"}))


class EntityRelationTests(unittest.TestCase):
    def test_subset_is_match(self):
        self.assertEqual(entity_relation("nobel literature", "nobel"), MATCH)
        self.assertEqual(entity_relation("Nobel Prize in Literature", "nobel prize"), MATCH)

    def test_different_roles_conflict(self):
        self.assertEqual(entity_relation("golden globe actor", "golden globe director"), CONFLICT)

    def test_jaccard_threshold(self):
        # {a,b,c} vs {a,b,d}: 2/4 = 0.5 < 0.6
        self.assertEqual(entity_relation("alpha beta gamma", "alpha beta delta"), CONFLICT)
        # {a,b,c,d} vs {a,b,c,e}: 3/5 = 0.6 >= 0.6
        self.assertEqual(entity_relation("alpha beta gamma delta", "alpha beta gamma epsilon"), MATCH)

    def test_article_and_case_match(self):
        self.assertEqual(entity_relation("Il pagliaccio", "il pagliaccio"), MATCH)

    def test_accents_match(self):
        self.assertEqual(entity_relation("Légion d'honneur", "legion d honneur"), MATCH)

    def test_none_is_unknown(self):
        self.assertEqual(entity_relation(None, "Nobel"), UNKNOWN)
        self.assertEqual(entity_relation("Nobel", None), UNKNOWN)
        self.assertEqual(entity_relation(None, None), UNKNOWN)

    def test_note_is_unknown(self):
        self.assertEqual(entity_relation("second marriage", "Jane Doe"), UNKNOWN)

    def test_equal_qids_match_regardless_of_keys(self):
        self.assertEqual(entity_relation("golden globe actor", "golden globe director", "Q1", "Q1"), MATCH)
        self.assertEqual(entity_relation(None, None, "Q9", "Q9"), MATCH)

    def test_differing_qids_fall_through_to_keys(self):
        self.assertEqual(entity_relation("golden globe actor", "golden globe director", "Q1", "Q2"), CONFLICT)
        self.assertEqual(entity_relation("Nobel", "Nobel", "Q1", "Q2"), MATCH)
        self.assertEqual(entity_relation("Nobel", None, "Q1", "Q2"), UNKNOWN)

    def test_empty_qids_do_not_match(self):
        self.assertEqual(entity_relation("golden globe actor", "golden globe director", "", ""), CONFLICT)


if __name__ == "__main__":
    unittest.main()
