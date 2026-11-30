import keyword
import pandas as pd
import torch
import re

def tokenize(sentence):

    sentence = sentence.lower()
    tokens = re.findall(r"\b\w+\b", sentence)
    return tokens
#End of tokenize

sentence = "Find the Largest Number!"

print(tokenize(sentence))

def build_vocabulary(sentences):

    #PAD is padding shorter sentences : UNK is unknown words
    vocab = {"<PAD>": 0, "<UNK>": 1}

    for text in sentences:

        tokens = tokenize(text)

        for token in tokens:

            if token not in vocab:

                vocab[token] = len(vocab)

    return vocab
#End of vocabulary


def encodeSentence(sentence, vocab):

    tokens = tokenize(sentence)

    encoded = [

        vocab.get(token, vocab["<UNK>"])
        for token in tokens

    ]

    return encoded
#End of encodeSentence


#Testing
vocabulary = {

    "<PAD>": 0,
    "<UNK>": 1,
    "find": 2,
    "the": 3,
    "largest": 4,
    "number": 5

}

sentence = "Find the largest number"

print(encodeSentence(sentence, vocabulary))


#functions labels into numerical labels
function_labels = {

    "max": 0,
    "min": 1,
    "sum": 2,
    "len": 3,
    "sorted": 4,
    "int": 5,
    "str": 6,
    "abs": 7,
    "round": 8,
    "type": 9

}



labels_to_function = {

    value: key
    for key, value in function_labels.items()

}

print(function_labels["max"])
print(labels_to_function[0])


#Convert everything to Pytorch Tensors
def load_dataset():

    data = pd.read_csv("Data Sets/TrainingData.csv")

    sentences = data["input"].tolist()
    labels = data["function"].tolist()

    vocab = build_vocabulary(sentences)

    encode_sentences = [

        encodeSentence(sentence, vocab)
        for sentence in sentences

    ]

    X = [

        torch.tensor(sentence, dtype = torch.int64)
        for sentence in encode_sentences

    ]

    y = torch.tensor([function_labels[label] for label in labels], dtype = torch.int64)

    return X, y, vocab



if __name__ == "__main__":

    X, y, vocab = load_dataset()

    print("\nVocabulary:")
    print(vocabulary)

    print("\nFirst Encoded Sentence:")
    print(X[0])

    print("\nFirst Label:")
    print(y[0])

    print("\nInput Data Type:")
    print(X[0].dtype)

    print("\nLabel Data Type:")
    print(y.dtype)

    print("\nDataset Size:")
    print(len(X))