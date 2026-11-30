import torch
from pathlib import Path

from src.preprocessing import encodeSentence
from src.neural_network import RecommendationModel

project_path = Path(__file__).resolve().parent.parent
model_path = project_path / "src" / "models" / "function_model.pth"

print("Model path: ", model_path)


#load trained model
def load_model():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #load saved checkpoint
    checkpoint = torch.load(model_path, map_location = device, weights_only = False)

    print("Model path:", model_path)
    print("Model exists:", model_path.exists())

    vocab = checkpoint["vocabulary"]
    function_labels = checkpoint["function_labels"]

    #labels back to function names
    label_to_function = {

        value: key
        for key, value in function_labels.items()

    }

    #recreate neural network
    model = RecommendationModel(vocab_size = len(vocab), embedding_dim = checkpoint["embedding_dim"],
        hidden_dim = checkpoint["hidden_dim"], num_classes= checkpoint["num_classes"]).to(device)

    #load trained weight
    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    return model, vocab, label_to_function, device



def recommend_function(user_input, model, vocab, label_to_function, device):

    #convert user input to token IDs
    encoded = encodeSentence(user_input, vocab)

    #if empty input
    if not encoded:

        return None, 0.0

    #convert to pytorch tensor
    input_tensor = torch.tensor([encoded], dtype = torch.long).to(device)

    #Make prediction
    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(outputs, dim = 1)

        confidence, predicted_class = torch.max(probabilities, dim = 1)

    function_name = label_to_function[predicted_class.item()]

    confidence = confidence.item()

    return function_name, confidence

#main
if __name__ == "__main__":

    print("loading model")

    model, vocab, label_to_function, device = load_model()

    print("Loaded model successfully")
    print("Type `exit` to end")

    while True:

        user_input = input("What do you want to do? ")

        if user_input.lower().strip() == "exit":
            print("Ended")
            break

        function_name, confidence = recommend_function(user_input, model, vocab, label_to_function, device)

        if function_name is None:

            print("Please enter a valid request.")
            continue

        print("\nRecommend Function: ", function_name)
        print(f"Confidence: {confidence:.2%}")


