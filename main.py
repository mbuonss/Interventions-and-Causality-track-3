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

    test_loader_2 = DatasetLoader("data/tweeteval.json")
    test_dataset_2 = test_loader_2.load()

    model = OllamaModel(model_name="qwen2.5:3b")
    # model = OllamaModel(model_name="llama3.2:3b")

    #models used for automatic prompt optimization. Uncomment to utilize
    # optimizer_model = OllamaModel(model_name="qwen2.5:3b")
    # optimizer_model = OllamaModel(model_name="llama3.2:3b")

    # optimizer = PromptOptimizer(optimizer_model)
    # optimizer = PromptOptimizer(optimizer_model)
    optimizer = PromptOptimizer(model)
    memory = MemoryOptimizer()

    initial_prompt = "Classify sentiment of text as 'Positive', 'Negative', or 'Neutral'"
    current_prompt = initial_prompt

    best_prompt = initial_prompt
    # best_train_acc = 0.0
    best_train_f1 = -1.0

    max_iterations = 5 #10
    iteration = 1
    #target_accuracy = 1.0
    target_f1 = 100.0
    patience = 2
    no_improve_count = 0

    print("-- Automatic prompt optimization (TRAIN, PHASE 1) STARTING LOOP --")

    print(f"Initial prompt: {current_prompt}")

    while iteration <= max_iterations:

        print(f"Iteration number {iteration}")
        # print(f"Current Prompt: '{current_prompt}'")

        results = run_eval(current_prompt, model, train_dataset)
        #acc = results['accuracy']
        # print("[Test Evaluation n.1]")

        Evaluator.print_evaluation_report(results, title=f"Train Evaluation - Iteration {iteration}")
        # print(f"Accuracy: {results['accuracy'] * 100:.1f}%")

        f1 = results['macro_f1']

        memory.add_record(iteration, current_prompt, f1, len(results["errors"]))

        #if acc > best_train_acc:
        if f1 > best_train_f1:
            best_train_f1 = f1
            best_prompt = current_prompt
            no_improve_count = 0
        else:
            no_improve_count += 1


        #if acc >= target_accuracy:
        if f1 >= target_f1:
            print(f"Errors: {len(results['errors'])}")
            print_err_detail(results['errors'])
            print("\nTarget Macro F1 reached, optimization stopped.") #Accuracy reached, optimization stopped.")
            break

        if no_improve_count >= patience:
            # print(f"\nEarly stopping triggered: no accuracy improvement for {patience} consecutive iterations.")
            print(f"\nEarly stopping triggered: no Macro F1 improvement for {patience} consecutive iterations.")
            #print(f"Restoring best prompt with Train Accuracy: {best_train_acc * 100:.1f}%")
            print(
                f"Restoring best prompt with Train Macro F1: "
                f"{best_train_f1:.2f}%"
            )
            break

        print(f"Errors: {len(results['errors'])}")

        print_err_detail(results['errors'])

        # memory.add_record(
        #     iteration,
        #     current_prompt,
        #     acc,
        #     len(results['errors'])
        # )

        # print(f"Correct: {results['correct_count']}/{results['total_count']}")
        feedback = FeedbackGenerator.contrastive_feedback(results["errors"])

        history_summary = memory.get_history_summary(max_history=2)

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

    current_prompt = best_prompt

    print(f"\nFinal Prompt: '{current_prompt}'\n\n")

    final_opt_prompt = best_prompt

    print("-- Automatic prompt optimization (TEST, PHASE 2) STARTING LOOP --")

    print("Evaluating Initial Baseline Prompt on Genereated Test Set...")
    base_test_results = run_eval(initial_prompt, model, test_dataset)
    # print(f"---> Base Test Accuracy: {base_test_results['accuracy'] * 100:.1f}%\n")
    Evaluator.print_evaluation_report(base_test_results, title="Baseline (T0) - Held-Out Test Set")

    print("Evaluating Final Optimized Prompt on Generated Test Set...")
    optimized_test_results = run_eval(final_opt_prompt, model, test_dataset)
    Evaluator.print_evaluation_report(optimized_test_results, title="Optimized APO (T1) - Held-Out Test Set")
    # print(f"---> Final Optimized Test Accuracy: {optimized_test_results['accuracy'] * 100:.1f}%\n")


    print("Evaluating Initial Baseline Prompt on jbeno Test Set...") #TweetEval Test Set...")
    base_test_results_2 = run_eval(initial_prompt, model, test_dataset_2)
    # print(f"---> Base Test Accuracy: {base_test_results['accuracy'] * 100:.1f}%\n")
    Evaluator.print_evaluation_report(base_test_results_2, title="Baseline (T0) - jbeno Test Set")

    print("Evaluating Final Optimized Prompt on jbeno Test Set...") #TweetEval Test Set...")
    optimized_test_results_2 = run_eval(final_opt_prompt, model, test_dataset_2)
    Evaluator.print_evaluation_report(optimized_test_results_2, title="Optimized APO (T1) - jbeno Test Set")

    if optimized_test_results["errors"]:
        print("\n--- Errors with Final Optimized Prompt on first Test Set ---")
        print_err_detail(optimized_test_results["errors"])

    if optimized_test_results_2["errors"]:
        print("\n--- Errors with Final Optimized Prompt on jbeno Test Set ---") #TweetEval Test Set...")
        print_err_detail(optimized_test_results_2["errors"])

def run_eval(s_prompt: str, model: OllamaModel, dataset: list) -> dict:
    predictions = []
    for sample in dataset:
        pred = model.generate(s_prompt, sample["input_txt"])
        #print(f"RAW OUTPUT: {repr(pred)}")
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