class ErrorTaxonomy:

    #initial test to categorize
    @staticmethod
    def categorize_error(error: dict) -> str:

        #groups the list of errors in categories and returns a structured report
        @classmethod
        def taxonomic_report(cls, errors: list) -> str:
            if not errors:
                return "No errors to categorize."

            categorized = []

            for err in errors:
                cat = cls.categorize_error(err)
                if cat not in categorized:
                    categorized[cat] = []
                categorized[cat].append(err)

            report = "REPORT:\n"
            for category, cat_errors in categorized.items():
                report += f"\nCategory: [{category}] ({len(cat_errors)} errors)1n"
                for err in cat_errors:
                    report += f" - Input: '{err['input_txt']}' | Predicted: {err['predicted']} | Expected: {err['ground_truth']}\n"

                    return report