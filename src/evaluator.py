class Evaluator:

    #cleaning text and extracting final answer
    @staticmethod
    def extract_text(text: str) -> str:
        raw_text = str(text) if not isinstance(text, str) else text
        raw_lower = raw_text.strip().lower()

        if raw_lower in ["positive", "negative", "neutral"]:
            return raw_text.strip().capitalize()

        #control of word presence
        has_pos = "positive" in raw_lower
        has_neg = "negative" in raw_lower
        has_neu = "neutral" in raw_lower

        if has_pos and not has_neg and not has_neu:
            return "Positive"
        if has_neg and not has_pos and not has_neu:
            return "Negative"
        if has_neu and not has_pos and not has_neg:
            return "Neutral"

        #searches last label in message
        words = raw_lower.replace(".", "").replace(",", "").split()[-15:]
        for word in reversed(words):
            if word == "positive":
                return "Positive"
            if word == "negative":
                return "Negative"
            if word == "neutral":
                return "Neutral"

        return text.strip()

    @staticmethod
    def is_correct(predicted: str, ground_truth: str) -> bool:
        clean_pred = Evaluator.extract_text(predicted).lower()
        clean_gt = ground_truth.strip().lower()
        return clean_pred == clean_gt


    # taking llms generated responses and confronting them with the real dataset
    @staticmethod
    def evaluate_dataset(predictions: list, dataset: list)-> dict:
        correct_count = 0
        total_count = len(dataset)
        errors = []

        for pred_raw, sample in zip(predictions, dataset):
            gt = sample["ground_truth"]
            input_txt = sample["input_txt"]

            parsed_pred = Evaluator.extract_text(pred_raw)

            if Evaluator.is_correct(parsed_pred, gt):
                correct_count += 1

            else:
                errors.append({
                    "input_txt": input_txt,
                    "predicted": parsed_pred,
                    "ground_truth": gt
                })

        accuracy = correct_count/total_count if total_count > 0 else 0.0

        return {
            "accuracy": accuracy,
            "correct_count": correct_count,
            "total_count": total_count,
            "errors": errors
        }