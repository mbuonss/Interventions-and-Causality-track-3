from src.model_interface import BaseModel

class PromptOptimizer:
    def __init__(self, optimizer_model: BaseModel):
        self.model = optimizer_model

    # def optimize_prompt(self, current_prompt: str, feedback: str, history_summary: str = "") -> str:
    #     model_prompt = (
    #         "You are an expert prompt engineer.\n"
    #         f"{history_summary}\n"
    #         f"Current system prompt: '{current_prompt}'\n"
    #         f"Feedback on errors: '{feedback}'\n"
    #         "Task: Write a revised system prompt that explicitly solves the categorized errors above.\n\n"
    #         "CRITICAL RULES:\n"
    #         "CRITICAL RULES FOR THE SYSTEM PROMPT YOU GENERATE:\n"
    #         "1. Include clear rules for edge-cases.\n" # (e.g., contrastive negation, sarcasm, resignation vs neutral).\n"
    #         "2. ABSOLUTE MANDATE: The generated prompt MUST end with a strict instruction ordering the model to output ONLY the exact label ('Positive', 'Negative', or 'Neutral') without any reasoning, preamble, explanation, or punctuation.\n"
    #         "3. Do NOT make minor changes like adding 'the text' or 'given text'. Add real classification logic.\n"
    #         "4. Return ONLY the raw revised system prompt text itself."
    #     )

    def optimize_prompt(self, current_prompt: str, feedback: str, history_summary: str = "") -> str:
        model_prompt = (
            "You are an expert prompt engineer.\n"
            f"{history_summary}\n"
            f"Current system prompt: '{current_prompt}'\n"
            f"Feedback on errors: '{feedback}'\n\n"
            "Task: Analyze the specific errors listed above and write an improved system prompt.\n\n"
            "INSTRUCTIONS:\n"
            "1. Do NOT copy the words of this meta-prompt.\n"
            "2. Instead, write clear operational RULES explaining step-by-step how the classifier should resolve conflicting cues or contrastive phrases in the text.\n"
            "3. You may include 1 concrete short example inside the prompt to show the correct output format.\n"
            "4. End with a strict rule enforcing single-word output.\n"
            "5. Return ONLY the raw revised prompt."
        )

        new_prompt = self.model.generate(
            system_prompt="You are a prompt optimization assistant.",
            input_txt=model_prompt
        )

        return new_prompt