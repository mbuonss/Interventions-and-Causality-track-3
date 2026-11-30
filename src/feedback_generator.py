from src.taxonomy import ErrorTaxonomy

class FeedbackGenerator:
    @staticmethod
    def contrastive_feedback(errors: list)-> str:
        #if the errors list is empty
        if not errors:
            return "No errors, good performance of the prompt."


        tax_report = ErrorTaxonomy.taxonomic_report

        feedback_txt = "The current prompt generated the following errors and categories: \n"
        f"{tax_report}\n"
        "Instructions for optimization: address the core issue of the primary error category "
        "without degrading accuracy of other categories."

        return feedback_txt

        #enumerate gives me index + element of the list "errors"
        # for i, err in enumerate(errors, start = 1):
        #     feedback_txt += ( f"Error #{i}:\n"
        #     f" - Input: {err['input_txt']}\n"
        #     f" - Predicted: {err['predicted']}\n"
        #     f" - Ground Truth: {err['ground_truth']}\n\n"
        # )
        #     # feedback_txt += f"Error #{i}:\n"
        #     # feedback_txt += f" - Input: {err['input_txt']}\n"
        #     # feedback_txt += f" - Predicted: {err['predicted']}\n"
        #     # feedback_txt += f" - Ground Truth: {err['ground_truth']}\n\n"
        #
        #
        # return feedback_txt