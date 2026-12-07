from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

class Evaluator:

    #cleaning text and extracting final answer
    # @staticmethod
    # def extract_text(text: str) -> str:
    #     raw_text = str(text) if not isinstance(text, str) else text
    #     raw_lower = raw_text.strip().lower()
    #
    #     if raw_lower in ["positive", "negative", "neutral"]:
    #         return raw_text.strip().capitalize()
    #
    #     #control of word presence
    #     has_pos = "positive" in raw_lower
    #     has_neg = "negative" in raw_lower
    #     has_neu = "neutral" in raw_lower
    #
    #     if has_pos and not has_neg and not has_neu:
    #         return "Positive"
    #     if has_neg and not has_pos and not has_neu:
    #         return "Negative"
    #     if has_neu and not has_pos and not has_neg:
    #         return "Neutral"
    #
    #     #searches last label in message
    #     words = raw_lower.replace(".", "").replace(",", "").split()[-15:]
    #     for word in reversed(words):
    #         if word == "positive":
    #             return "Positive"
    #         if word == "negative":
    #             return "Negative"
    #         if word == "neutral":
    #             return "Neutral"
    #
    #     return text.strip()

    @staticmethod
    def extract_text(text: str) -> str:
        raw_text = str(text).strip()
        raw_lower = raw_text.lower()

        if raw_lower in ["positive", "negative", "neutral"]:
            return raw_text.capitalize()

        has_pos = "positive" in raw_lower
        has_neg = "negative" in raw_lower
        has_neu = "neutral" in raw_lower

        if has_pos and not has_neg and not has_neu:
            return "Positive"

        if has_neg and not has_pos and not has_neu:
            return "Negative"

        if has_neu and not has_pos and not has_neg:
            return "Neutral"

        return "Invalid"

    # @staticmethod
    # def is_correct(predicted: str, ground_truth: str) -> bool:
    #     clean_pred = Evaluator.extract_text(predicted).lower()
    #     clean_gt = ground_truth.strip().lower()
    #     return clean_pred == clean_gt


    # taking llms generated responses and confronting them with the real dataset
    # @staticmethod
    # def evaluate_dataset(predictions: list, dataset: list)-> dict:
    #     correct_count = 0
    #     total_count = len(dataset)
    #     errors = []
    #     correct_examples = []
    #
    #     labels = ["Positive", "Negative", "Neutral"]
    #     y_true = []
    #     y_pred = []
    #
    #     #already good answers count
    #     already_nice_count = 0
    #
    #     for pred_raw, sample in zip(predictions, dataset):
    #         gt = sample["ground_truth"]
    #         input_txt = sample["input_txt"]
    #
    #         #(format adherence rate)
    #         if str(pred_raw).strip().capitalize() in labels:
    #            already_nice_count += 1
    #
    #         parsed_pred = Evaluator.extract_text(pred_raw)
    #
    #         y_true.append(gt)
    #
    #         #if prediction is not in the 3 official labels, fallback
    #         clean_label = parsed_pred if parsed_pred in labels else "Neutral"
    #         y_pred.append(clean_label)
    #
    #         if Evaluator.is_correct(parsed_pred, gt):
    #             correct_count += 1
    #         else:
    #             errors.append({
    #                 "input_txt": input_txt,
    #                 "predicted": parsed_pred,
    #                 "ground_truth": gt
    #             })
    #
    #     accuracy = correct_count/total_count if total_count > 0 else 0.0
    #     format_adherence = (already_nice_count/total_count * 100.0) if total_count > 0 else 0.0
    #
    #     macro_f1 = f1_score(y_true, y_pred, average="macro", labels=labels) * 100.0 if total_count > 0 else 0.0
    #     cm = confusion_matrix(y_true, y_pred, labels=labels) if total_count > 0 else []
    #
    #     return {
    #         "accuracy": accuracy,
    #         "macro_f1": macro_f1,
    #         "format_adherence": format_adherence,
    #         "confusion_matrix": cm,
    #         "correct_count": correct_count,
    #         "total_count": total_count,
    #         "errors": errors
    #     }

    @staticmethod
    def evaluate_dataset(predictions: list, dataset: list) -> dict:
        labels = ["Positive", "Negative", "Neutral"]

        y_true = []
        y_pred = []

        correct_count = 0
        format_count = 0
        errors = []

        for pred_raw, sample in zip(predictions, dataset):
            gt = sample["ground_truth"]
            input_txt = sample["input_txt"]

            raw_prediction = str(pred_raw).strip()

            # Controlla se il modello ha rispettato il formato richiesto
            if raw_prediction in labels:
                format_count += 1

            #extracts class from answer
            parsed_pred = Evaluator.extract_text(raw_prediction)

            # not valid answers are considered Neutral
            # for the metrics
            # clean_label = parsed_pred if parsed_pred in labels else "Neutral"
            #
            # y_true.append(gt)
            # y_pred.append(clean_label)

            y_true.append(gt)
            y_pred.append(parsed_pred)

            # not valid response still an error
            if parsed_pred == gt:
                correct_count += 1
            else:
                errors.append({
                    "input_txt": input_txt,
                    "predicted": parsed_pred,
                    "ground_truth": gt
                })

        total_count = len(dataset)

        accuracy = correct_count / total_count if total_count > 0 else 0.0

        format_adherence = (
            format_count / total_count * 100
            if total_count > 0 else 0.0
        )

        invalid_count = sum(1 for pred in y_pred if pred == "Invalid")

        macro_f1 = (
            f1_score(
                y_true,
                y_pred,
                average="macro",
                labels=labels,
                zero_division=0
            ) * 100
            if total_count > 0 else 0.0
        )

        cm = (
            confusion_matrix(y_true, y_pred, labels=labels)
            if total_count > 0 else []
        )

        return {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "format_adherence": format_adherence,
            "invalid_count": invalid_count,
            "confusion_matrix": cm,
            "correct_count": correct_count,
            "total_count": total_count,
            "errors": errors
        }

    @staticmethod
    def print_evaluation_report(results: dict, title: str = "Evaluation Report"):
        print(f"\n- {title} -")
        print(f"Accuracy: {results['accuracy'] * 100:.2f}%")
        print(f"Macro F1-Score: {results['macro_f1']:.2f}%")
        print(f"Format Adherence Rate: {results['format_adherence']:.2f}%")
        print(f"Invalid Responses: {results['invalid_count']}")
        print(f"Correct: {results['correct_count']}/{results['total_count']}")

        cm = results.get("confusion_matrix", [])
        if len(cm) > 0:
            print("\nConfusion Matrix (Rows: True, Cols: Pred):")
            print("               Pos   Neg   Neu")
            print(f"  Positive  :  {cm[0][0]:<5}{cm[0][1]:<5}{cm[0][2]:<5}")
            print(f"  Negative  :  {cm[1][0]:<5}{cm[1][1]:<5}{cm[1][2]:<5}")
            print(f"  Neutral   :  {cm[2][0]:<5}{cm[2][1]:<5}{cm[2][2]:<5}")
        print("- REPORT FINISHED -\n")