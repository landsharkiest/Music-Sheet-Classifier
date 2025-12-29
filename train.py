import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from torch.utils.data import random_split
import torch.nn.functional as F
import os
import threading
import kagglehub
from PIL import Image
from cnn_model import CNN

path = kagglehub.dataset_download("kishanj/music-notes-datasets")

## importing pytorch + torchvision + previous github repos + kaggle dataset

# add data augmentation to training data to simulate messy real-world notes
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.RandomRotation(5),  # slight rotation for variation
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),  # slight shifts
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# no augmentation for test set, just normalize
test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

##normalization for input images + data augmentation
dataset_path = os.path.join(path, "datasets", "datasets", "Notes")
print(f"Looking for dataset at: {dataset_path}")
full_dataset = ImageFolder(dataset_path)

# training and testing data set up
train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_indices, test_indices = random_split(range(len(full_dataset)), [train_size, test_size])

# create separate datasets with different transforms
# training gets augmentation, testing doesn't
class TransformedSubset(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
    
    def __getitem__(self, idx):
        img, label = self.dataset.imgs[self.indices[idx]]
        img = Image.open(img).convert('L')
        if self.transform:
            img = self.transform(img)
        return img, label
    
    def __len__(self):
        return len(self.indices)

training_set = TransformedSubset(full_dataset, train_indices.indices, transform)
testing_set = TransformedSubset(full_dataset, test_indices.indices, test_transform)

training_data_loader = DataLoader(training_set, batch_size=32, shuffle=True)
testing_data_loader = DataLoader(testing_set, batch_size=32, shuffle=False)

## loading training dataset for individual music notes

##TRAINING BELOW

model = CNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

epochs = 20 # number of training epochs

best_accuracy = 0
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for images, labels in training_data_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss = total_loss/len(training_data_loader)
    
    # evaluate on test set after each epoch
    model.eval() 
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testing_data_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Test Accuracy: {accuracy:.2f}%")
    
    if accuracy > best_accuracy: #save the best model at the time
        best_accuracy = accuracy
        torch.save(model.state_dict(), "music_note_classifier.pth")
        print(f"  New best model saved! Accuracy: {accuracy:.2f}%")
    
    scheduler.step(avg_loss)

##the above runs the training loop for the model, updating weights to minimize loss and improve accuracy over each epoch
##now also tracks test accuracy and saves only the best model

print(f"Training complete. Best accuracy: {best_accuracy:.2f}%")
print("Model has been saved")