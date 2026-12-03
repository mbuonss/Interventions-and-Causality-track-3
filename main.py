from src.data_loader import DatasetLoader
from src.evaluator import Evaluator
from src.model_interface import OllamaModel
from src.feedback_generator import FeedbackGenerator
from src.optimizer import PromptOptimizer
from src.memory import MemoryOptimizer

def main():
    train_loader = DatasetLoader("data/train_set_v2.json")
    train_dataset = train_loader.load()

    test_loader = DatasetLoader("data/test_set.json")
    test_dataset = test_loader.load()

    model = OllamaModel(model_name="qwen2.5:3b")
    optimizer = PromptOptimizer(model)
    memory = MemoryOptimizer()

    initial_prompt = "Classify sentiment of text as 'Positive', 'Negative', or 'Neutral'"
    current_prompt = initial_prompt

    max_iterations = 5
    iteration = 1
    target_accuracy = 1.0

    print("-- Automatic prompt optimization (TRAIN, PHASE 1) STARTING LOOP --")

    while iteration <= max_iterations:
        print(f"Iteration number {iteration}")
        print(f"Current Prompt: '{current_prompt}'")

        results = run_eval(current_prompt, model, train_dataset)
        acc = results['accuracy']
        # print("[Test Evaluation n.1]")

        Evaluator.print_evaluation_report(results, title=f"Train Evaluation - Iteration {iteration}")
        # print(f"Accuracy: {results['accuracy'] * 100:.1f}%")

        if acc >= target_accuracy:
            print("\nAccuracy reached, optimization stopped.")
            break

        print(f"Errors: {len(results['errors'])}")

        print_err_detail(results['errors'])

        memory.add_record(
            iteration,
            current_prompt,
            acc,
            len(results['errors'])
        )

        # print(f"Correct: {results['correct_count']}/{results['total_count']}")
        feedback = FeedbackGenerator.contrastive_feedback(results["errors"])

        history_summary = memory.get_history_summary()

        # print("\n[Contrastive Feedback]\n"
        #       f"{feedback}")
        current_prompt = optimizer.optimize_prompt(current_prompt, feedback, history_summary)
        print(f"Updated system prompt for new iteration: '{current_prompt}'\n")

        iteration += 1

        # print("[Optimized System Prompt]")
        # print(f"'{new_prompt}'")

        #evaluation of second optimized prompt
        # results_2 = run_eval(new_prompt, model, dataset)
        # print("[Test Evaluation n.2 - Post Optimization]")
        # print(f"Accuracy: {results_2['accuracy'] * 100:.1f}%")
        # print(f"Correct: {results_2['correct_count']}/{results_2['total_count']}")
        # print(f"Errors: {len(results_2['errors'])}")

    print("-- Automatic prompt optimization ENDING LOOP --")
    print(f"\nFinal Prompt: '{current_prompt}'\n\n")

    final_opt_prompt = current_prompt

    print("-- Automatic prompt optimization (TEST, PHASE 2) STARTING LOOP --")

    print("Evaluating Initial Baseline Prompt on Test Set...")
    base_test_results = run_eval(initial_prompt, model, test_dataset)
    # print(f"---> Base Test Accuracy: {base_test_results['accuracy'] * 100:.1f}%\n")
    Evaluator.print_evaluation_report(base_test_results, title="Baseline (T0) - Held-Out Test Set")

    print("Evaluating Final Optimized Prompt on Test Set...")
    optimized_test_results = run_eval(final_opt_prompt, model, test_dataset)
    Evaluator.print_evaluation_report(optimized_test_results, title="Optimized APO (T1) - Held-Out Test Set")
    # print(f"---> Final Optimized Test Accuracy: {optimized_test_results['accuracy'] * 100:.1f}%\n")

    if optimized_test_results["errors"]:
        print("\n--- Errors with Final Optimized Prompt on Test Set ---")
        print_err_detail(optimized_test_results["errors"])

def run_eval(s_prompt: str, model: OllamaModel, dataset: list) -> dict:
    predictions = []
    for sample in dataset:
        pred = model.generate(s_prompt, sample["input_txt"])
        predictions.append(pred)

    return Evaluator.evaluate_dataset(predictions, dataset)

#decided to print every error
def print_err_detail(errors: list):
    print("Error details: ")
    for i, err in enumerate(errors, 1):
        print(f" | Error #{i}:")
        print(f"   │   Input:        \"{err['input_txt']}\"")
        print(f"   │   Predicted:    '{err['predicted']}'")
        print(f"   │   Ground Truth: '{err['ground_truth']}'\n")

if __name__ == "__main__":
    main()