# from src.model_interface import BaseModel
#
# class PromptOptimizer:
#     def __init__(self, optimizer_model: BaseModel):
#         self.model = optimizer_model
#
#     def optimize_prompt(self, current_prompt: str, feedback: str, history_summary: str = "") -> str:
#         model_prompt = (
#             "You are an expert prompt engineer.\n"
#             f"{history_summary}\n"
#             f"Current system prompt: '{current_prompt}'\n"
#             f"Feedback on errors: '{feedback}'\n\n"
#             "Task: Analyze the specific errors listed above and write an improved system prompt.\n\n"
#             "INSTRUCTIONS:\n"
#             "1. Do NOT copy the words of this meta-prompt.\n"
#             "2. Instead, write clear operational RULES explaining step-by-step how the classifier should resolve conflicting cues or contrastive phrases in the text.\n"
#             "3. You may include 1 concrete short example inside the prompt to show the correct output format.\n"
#             "4. End with a strict rule enforcing single-word output.\n"
#             "5. Return ONLY the raw revised prompt.\n"
#             "6. Keep the prompt EXTREMELY CONCISE (under 120 words total).\n"
#             "7. Do NOT over-use 'Neutral' as a fallback.\n"
#             "8. DO NOT generate long, complex, or concatenated synthetic examples. Provide at most 1 short, clean example if strictly necessary."
#         )
#
#         new_prompt = self.model.generate(
#             system_prompt="You are a prompt optimization assistant.",
#             input_txt=model_prompt
#         )
#
#         return new_prompt




from src.model_interface import BaseModel


class PromptOptimizer:

    def __init__(self, optimizer_model: BaseModel):
        self.model = optimizer_model

    def optimize_prompt(
        self,
        current_prompt: str,
        feedback: str,
        history_summary: str = ""
    ) -> str:

        # model_prompt = (
        #     "You are an expert prompt engineer specialized "
        #     "in three-class sentiment analysis.\n\n"
        #
        #     "CURRENT SYSTEM PROMPT:\n"
        #     f"<current_prompt>\n{current_prompt}\n</current_prompt>\n\n"
        #
        #     "ERROR ANALYSIS AND FEEDBACK:\n"
        #     f"<feedback>\n{feedback}\n</feedback>\n\n"
        #
        #     "PREVIOUS OPTIMIZATION HISTORY:\n"
        #     f"{history_summary}\n\n"
        #
        #     "YOUR TASK:\n"
        #     "Improve the current system prompt using the "
        #     "provided error analysis.\n\n"
        #
        #     "RULES:\n"
        #     "1. Identify general linguistic problems rather "
        #     "than memorizing individual examples.\n"
        #
        #     "2. Introduce clear operational rules for "
        #     "negation, contrastive expressions and ambiguous sentiment.\n"
        #
        #     "3. Preserve existing rules that are already effective.\n"
        #
        #     "4. Do not introduce contradictory rules or assume "
        #     "that words such as 'but' determine sentiment.\n"
        #
        #     "5. Evaluate the overall meaning of the complete text.\n"
        #
        #     "6. Do not use Neutral as a default fallback.\n"
        #
        #     "7. Keep the revised prompt concise (maximum 120 words).\n"
        #
        #     "8. Require exactly one output label: Positive, "
        #     "Negative, or Neutral.\n\n"
        #
        #     "Return ONLY the complete revised system prompt. "
        #     "Do not include explanations or comments."
        # )

        model_prompt = (
            "You are an expert prompt engineer specialized "
            "in three-class sentiment analysis.\n\n"

            "CURRENT SYSTEM PROMPT:\n"
            f"<current_prompt>\n{current_prompt}\n</current_prompt>\n\n"

            "ERROR ANALYSIS AND FEEDBACK:\n"
            f"<feedback>\n{feedback}\n</feedback>\n\n"

            "PREVIOUS OPTIMIZATION HISTORY:\n"
            f"{history_summary}\n\n"

            "YOUR TASK:\n"
            "Improve the current system prompt using the "
            "provided error analysis.\n\n"

            "OPTIMIZATION RULES:\n"
            "1. Identify general linguistic problems rather "
            "than memorizing individual examples.\n"

            # "2. Introduce operational rules to handle negation, "
            # "contrast, irony and ambiguous sentiment.\n"
            
            "2. Handle negation and contrast by interpreting the "
            "complete meaning of the sentence. Never infer sentiment "
            "from negation or contrast markers alone.\n"

            #"3. Preserve rules that are already effective.\n"

            "3. Preserve effective rules and maintain the distinction "
            "between negative sentiment and objectively unfavorable "
            "but factual information.\n"

            # "4. Evaluate the overall meaning of the complete text. "
            # "Do not classify based only on individual keywords.\n"

            "4. Classify factual statements as Neutral when they do "
            "not express an evaluative attitude, even when they "
            "describe delays, failures or unfavorable events.\n"

            "5. Do not assume that contrastive words such as "
            "'but' automatically determine sentiment.\n"

            "6. Do not use Neutral as a default fallback.\n"

            "7. Always include an explicit output-format instruction "
            "in the revised prompt. The classifier must return exactly "
            "one word: Positive, Negative, or Neutral. No explanations, "
            "comments, or additional text are allowed.\n"

            "8. Do not memorize individual training examples "
            "or introduce contradictory rules.\n"

            "9. Keep the revised prompt concise, under 120 words.\n\n"

            "10. Distinguish objectively unfavorable events from "
            "expressed negative sentiment. A delay, cancellation, "
            "failure or restriction is not automatically Negative.\n"
            
            "11. Classify factual or informational statements as "
            "Neutral when they do not express an evaluative attitude, "
            "even if they describe an unfavorable situation.\n"

            "Return ONLY the complete revised system prompt. "
            "Do not include explanations, comments or markdown."
        )

        new_prompt = self.model.generate(
            system_prompt="You are a prompt optimization assistant.",
            input_txt=model_prompt
        )

        return new_prompt.strip()
