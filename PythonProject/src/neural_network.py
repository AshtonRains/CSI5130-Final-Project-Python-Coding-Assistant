import torch
import torch.nn as nn

class RecommendationModel(nn.Module):

    def __init__(

            self,
            vocab_size,
            embedding_dim = 32,
            hidden_dim = 64,
            num_classes = 10

    ):

        super().__init__()

        #embedding
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx = 0)

        #Hidden Layer
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)

        #Activation
        self.relu = nn.ReLU()

        #Dropout
        self.dropout = nn.Dropout(0.2)

        #Output Layer
        self.fc2 = nn.Linear(hidden_dim, num_classes)



    def forward(self, x):

        #Convert words labels into vectors
        embedded = self.embedding(x)

        #Ignore padding tokens when averaging
        mask = (x != 0).unsqueeze(-1).float()

        summed = (embedded * mask).sum(dim=1)

        lengths = mask.sum(dim=1).clamp(min=1)

        sentence_vector = summed / lengths

        #Hidden layer
        hidden = self.fc1(sentence_vector)

        hidden = self.relu(hidden)

        hidden = self.dropout(hidden)

        #Output layer
        output = self.fc2(hidden)

        return output