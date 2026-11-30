import torch

from src.preprocessing import load_dataset
from src.neural_network import RecommendationModel

# Load dataset
X, y, vocab = load_dataset()

# Create model
model = RecommendationModel(

    vocab_size=len(vocab),
    embedding_dim = 32,
    hidden_dim = 64,
    num_classes = 10

)

# Pad the first four sentences for testing
batch = torch.nn.utils.rnn.pad_sequence(

    X[:4],
    batch_first = True,
    padding_value = 0

)

# Run model
output = model(batch)

print("Input Shape:", batch.shape)
print("Output Shape:", output.shape)

print("\nModel Output:")
print(output)

print("\nModel Test Successful!")