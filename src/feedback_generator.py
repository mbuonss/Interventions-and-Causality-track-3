# from src.taxonomy import ErrorTaxonomy
#
# class FeedbackGenerator:
#     @staticmethod
#     def contrastive_feedback(errors: list)-> str:
#         #if the errors list is empty
#         if not errors:
#             return "No errors, good performance of the prompt."
#
#
#         tax_report = ErrorTaxonomy.taxonomic_report
#
#         feedback_txt = "The current prompt generated the following errors and categories: \n"
#         f"{tax_report}\n"
#         "Instructions for optimization: address the core issue of the primary error category "
#         "without degrading accuracy of other categories."
#
#         return feedback_txt



# from src.taxonomy import ErrorTaxonomy
#
#
# class FeedbackGenerator:
#
#     @staticmethod
#     def contrastive_feedback(errors: list) -> str:
#
#         if not errors:
#             return "No errors detected."
#
#         tax_report = ErrorTaxonomy.taxonomic_report(errors)
#
#         feedback_txt = (
#             "The classifier produced the following errors.\n\n"
#
#             f"{tax_report}\n\n"
#
#             "OPTIMIZATION INSTRUCTIONS:\n"
#
#             "1. Identify the main linguistic problems behind "
#             "the classification errors.\n"
#
#             "2. Generate general classification rules that "
#             "address these problems.\n"
#
#             "3. Do not simply memorize individual sentences "
#             "or their labels.\n"
#
#             "4. Consider the complete semantic meaning of each "
#             "sentence, including negation and contrast.\n"
#
#             "5. Preserve correct classification behavior "
#             "for other sentiment categories.\n"
#
#             "6. Avoid introducing contradictory or overly "
#             "specific rules."
#         )
#
#         return feedback_txt




from src.taxonomy import ErrorTaxonomy

class FeedbackGenerator:
    @staticmethod
    def contrastive_feedback(errors: list) -> str:
        if not errors:
            return "No errors detected."

        tax_report = ErrorTaxonomy.taxonomic_report(errors)

        # Count the direction of classification errors
        error_directions = {}

        for error in errors:
            real = error["ground_truth"]
            predicted = error["predicted"]

            key = f"{real} -> {predicted}"
            error_directions[key] = error_directions.get(key, 0) + 1

        direction_report = "\n".join(
            f"- {direction}: {count} errors"
            for direction, count in error_directions.items()
        )

        feedback_txt = (
            "The classifier produced the following errors.\n\n"
            "ERROR CATEGORIES:\n"
            f"{tax_report}\n\n"
            "CLASSIFICATION ERROR DIRECTIONS:\n"
            f"{direction_report}\n\n"
            "OPTIMIZATION INSTRUCTIONS:\n"
            "1. Identify the main patterns causing the errors.\n"
            "2. Pay particular attention to which sentiment "
            "classes are being confused.\n"
            "3. Identify why the predicted class is incorrect "
            "and what distinguishes it from the correct class.\n"
            "4. Generate general linguistic rules that address "
            "the observed errors.\n"
            "5. Avoid treating individual words, negation or "
            "contrast markers as automatic indicators of sentiment.\n"
            "6. Do not solve one classification problem by "
            "increasing errors in another sentiment category.\n"
            "7. Do not memorize individual sentences or labels.\n"
        )

        return feedback_txt
