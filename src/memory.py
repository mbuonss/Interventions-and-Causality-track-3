class MemoryOptimizer:
    def __init__(self):
        self.history = []

    #registers details of every completed iteration
    def add_record(self, iteration: int, prompt: str, macro_f1: float, errors_count: int):
        record = {
            "iteration": iteration,
            "prompt": prompt,
            # "accuracy": accuracy,
            "macro_f1": macro_f1,
            "errors_count": errors_count
        }
        self.history.append(record)

    #resume of the last iterations fot the prompt
    # def get_history_summary(self, max_history: int = 2) -> str:
    #     if not self.history:
    #         return "No previous history."
    #
    #     recent_history = self.history[-max_history:]
    #     summary_lines = []
    #     for record in recent_history:
    #         summary_lines.append(
    #             f"- Iteration {record['iteration']}: Accuracy = {record['accuracy'] * 100:.1f}%, Errors = {record['errors_count']}"
    #         )
    #     return "\n".join(summary_lines)
    #
    # def get_best_prompt(self) -> tuple:
    #     if not self.history:
    #         return None, 0.0
    #     best_record = max(self.history, key=lambda x: x["accuracy"])
    #     return best_record["prompt"], best_record["accuracy"]

    def get_history_summary(self, max_history: int = 2) -> str:
        if not self.history:
            return "No previous history."

        recent_history = self.history[-max_history:]
        summary_lines = []

        for record in recent_history:
            summary_lines.append(
                f"- Iteration {record['iteration']}: "
                f"Macro F1 = {record['macro_f1']:.2f}%, "
                f"Errors = {record['errors_count']}"
            )

        return "\n".join(summary_lines)

    def get_best_prompt(self) -> tuple:
        if not self.history:
            return None, 0.0

        best_record = max(
            self.history,
            key=lambda x: x["macro_f1"]
        )

        return best_record["prompt"], best_record["macro_f1"]