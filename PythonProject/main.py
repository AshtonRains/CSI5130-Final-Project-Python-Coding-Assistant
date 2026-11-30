#AI to determine which programming function to use from a prompt.
import torch
import pandas as pd
from src.recommendation import load_model, recommend_function

#To verify pytorch words and pandas to read csv works
print("\nTesting PyTorch, and Pandas")
print("PyTorch Version:", torch.__version__)

print("CUDA Available:", torch.cuda.is_available())

#create a test tensor
x = torch.tensor([1, 2, 3, 4, 5])

print("Test Tensor:", x)

print("Installation successful!")

#display
data = pd.read_csv("Data Sets/TrainingData.csv")
print(data.head())

#display dataset information
print("\nDataset Information:")
print(data.info())

#count examples per function
print("\nFunction Distribution:")
print(data["function"].value_counts())

#check for missing values
print("\nMissing Values:")
print(data.isnull().sum())

print("\n\n\n\n\n\n\n")



def display_title():

    print("=" * 50)
    print("\t\tPYTHON FUNCTION RECOMMENDATION AI")
    print("=" * 50)

    print("Welcome!")
    print("Describe what you want to accomplish in Python.")
    print("The AI will recommend an appropriate function.")

    print("\nAvailable functions:")
    print("max, min, sum, len, sorted")
    print("int, str, abs, round, type")

    print("\nType 'exit' to close the application.")
    print("=" * 50)


def main():

    display_title()

    print("\nChecking...")

    # Load trained model
    model, vocab, label_to_function, device = load_model()

    print("AI model loaded successfully!")
    print("Running on:", device)

    # Application loop
    while True:

        print("\n" + "-" * 50)

        user_input = input("What do you need help with?: ").strip()

        # Exit application
        if user_input.lower() == "exit":
            print("\nExiting...")
            break

        # Check empty input
        if not user_input:
            print("Please enter a programming request.")
            continue

        # Get recommendation
        function_name, confidence = recommend_function(user_input, model, vocab, label_to_function, device)

        # Display result
        if function_name is None:
            print("Unable to process your request.")
            continue

        print("\nRecommended Python Function:")
        print(f"    {function_name}()")

        print(f"\nPrediction Confidence: {confidence:.2%}")



if __name__ == "__main__":

    main()

