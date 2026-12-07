# class ErrorTaxonomy:

    #initial test to categorize
    # @staticmethod
    # def categorize_error(error: dict) -> str:
    #     inp = error["input_txt"].lower()
    #
    # #groups the list of errors in categories and returns a structured report
    # @classmethod
    # def taxonomic_report(cls, errors: list) -> str:
    #     if not errors:
    #         return "No errors to categorize."
    #
    #     categorized = {}
    #
    #     for err in errors:
    #         cat = cls.categorize_error(err)
    #         if cat not in categorized:
    #             categorized[cat] = []
    #         categorized[cat].append(err)
    #
    #     report = "REPORT:\n"
    #     for category, cat_errors in categorized.items():
    #         report += f"\nCategory: [{category}] ({len(cat_errors)} errors)1n"
    #         for err in cat_errors:
    #             report += f" - Input: '{err['input_txt']}' | Predicted: {err['predicted']} | Expected: {err['ground_truth']}\n"
    #
    #             return report

class ErrorTaxonomy:

    @staticmethod
    def categorize_error(error: dict) -> str:
        inp = error["input_txt"].lower()

        # Negation and double negation
        negation_words = [
            "not ", "never ", "isn't", "wasn't", "aren't",
            "weren't", "don't", "doesn't", "didn't",
            "hardly", "barely", "nothing to be desired"
        ]

        if any(word in inp for word in negation_words):
            return "Negation and Double Negation"

        # Contrastive sentences
        contrast_words = [" but ", " however ", " although ",
                          " despite ", " yet ", " whereas "]

        if any(word in inp for word in contrast_words):
            return "Contrastive Sentiment"

        # Uncertainty and ambiguity
        uncertainty_words = [
            "maybe", "perhaps", "possibly", "uncertain",
            "not sure", "i doubt", "far from convinced"
        ]

        if any(word in inp for word in uncertainty_words):
            return "Ambiguous or Uncertain Sentiment"

        return "General Sentiment Interpretation"

    @classmethod
    def taxonomic_report(cls, errors: list) -> str:

        if not errors:
            return "No errors to categorize."

        categorized = {}

        for err in errors:
            category = cls.categorize_error(err)

            if category not in categorized:
                categorized[category] = []

            categorized[category].append(err)

        report = "ERROR TAXONOMY REPORT:\n"

        # Sort categories by number of errors
        sorted_categories = sorted(
            categorized.items(),
            key=lambda item: len(item[1]),
            reverse=True
        )

        for category, cat_errors in sorted_categories:

            report += (
                f"\nCategory: {category} "
                f"({len(cat_errors)} errors)\n"
            )

            for err in cat_errors:
                report += (
                    f" - Input: '{err['input_txt']}'\n"
                    f"   Predicted: {err['predicted']}\n"
                    f"   Expected: {err['ground_truth']}\n"
                )

        return report
