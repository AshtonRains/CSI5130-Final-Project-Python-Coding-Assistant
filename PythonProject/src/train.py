import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from src.preprocessing import load_dataset, function_labels
from src.neural_network import RecommendationModel
from pathlib import Path

project_path = Path(__file__).resolve().parent
model_path = project_path / "models" / "function_model.pth"

class FunctionDataSet(Dataset):

    #Stores the dataset
    def __init__(self, inputs, labels):

        self.inputs = inputs
        self.labels = labels



    #returns number of examples
    def __len__(self):

        return len(self.inputs)



    #get an individual examples
    def __getitem__(self, index):

        return self.inputs[index], self.labels[index]



def collate_batch(batch):

    inputs, labels = zip(*batch)

    padded_inputs = pad_sequence(inputs, batch_first = True, padding_value = 0)
    labels = torch.stack(labels)

    return padded_inputs, labels



def split_dataset(X, y):

    train_indices = []
    val_indices = []

    generator = torch.Generator().manual_seed(42)

    for label in range(10):

        indices = (y == label).nonzero(as_tuple = True)[0]

        indices = indices[torch.randperm(len(indices), generator = generator)]

        train_indices.extend(indices[:-1].tolist())
        val_indices.extend(indices[-1:].tolist())

        train_dataset = FunctionDataSet([X[i] for i in train_indices], y[train_indices])
        val_dataset = FunctionDataSet([X[i] for i in val_indices], y[val_indices])

    return train_dataset, val_dataset



def train_model(model, train_loader, val_loader, device):

    #measure how far the model predictions are from the correct function label
    criterion = nn.CrossEntropyLoss()

    #Adam adjusts the neural network weights to reduce prediction errors
    optimizer = optim.Adam(model.parameters(),lr = 0.001)

    epochs = 100

    best_accuracy = -1

    best_state = None

    for epoch in range(epochs):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            #reset gradients
            optimizer.zero_grad()

            #forward propagation
            #network makes predictions
            outputs = model(inputs)

            #calculate loss
            loss = criterion(outputs, labels)

            #backpropagation
            #pytorch calculates gradient to determine how the weight should change
            loss.backward()

            #update weights
            #updates the network's weights
            optimizer.step()

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_accuracy = correct / total

        # Validation
        model.eval()

        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)

                predictions = outputs.argmax(dim=1)

                val_correct += (predictions == labels).sum().item()

                val_total += labels.size(0)

        val_accuracy = val_correct / val_total

        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            best_state = {

                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()

            }

            torch.save(model.state_dict(),"models/function_model.pth")

        if (epoch + 1) % 10 == 0:
            print(

                f"Epoch [{epoch + 1}/{epochs}] "
                f"Loss: {total_loss / len(train_loader):.4f} "
                f"Train Accuracy: {train_accuracy:.2%} "
                f"Validation Accuracy: {val_accuracy:.2%}"

            )

    if best_accuracy is not None:

        model.load_state_dict(best_state)

    print("\nTraining complete!")
    print(f"Best Validation Accuracy: {best_accuracy:.2%}")


if __name__ == "__main__":

    # Select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)

    # Load dataset
    X, y, vocab = load_dataset()

    # Split dataset
    train_dataset, val_dataset = split_dataset(X, y)

    # Create DataLoaders
    train_loader = DataLoader(

        train_dataset,
        batch_size = 8,
        shuffle = True,
        collate_fn = collate_batch

    )

    val_loader = DataLoader(

        val_dataset,
        batch_size = 8,
        shuffle = False,
        collate_fn = collate_batch

    )

    # Create neural network
    model = RecommendationModel(

        vocab_size = len(vocab),
        embedding_dim = 32,
        hidden_dim = 64,
        num_classes = 10

    ).to(device)

    # Create models directory
    import os
    os.makedirs("models", exist_ok=True)

    # Train
    train_model(

        model,
        train_loader,
        val_loader,
        device

    )

    #create models folder
    model_path.parent.mkdir(parents = True, exist_ok = True)

    torch.save(

        {

            "model_state_dict": model.state_dict(),
            "vocabulary": vocab,
            "function_labels": function_labels,
            "embedding_dim": 32,
            "hidden_dim": 64,
            "num_classes": 10

        },

        model_path

    )

    print("location: ", model_path)