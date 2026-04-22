from src.data.dataset import ASLDataset

dataset = ASLDataset()

print(len(dataset))

x, y = dataset[0]

print(x.shape)
print(y)