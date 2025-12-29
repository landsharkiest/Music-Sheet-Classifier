import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        ##takes greyscale image as input, in 64 x 64 pixel size
        ##first layer scans across image in 3x3 pixel blocks, making 32 feature maps of the image (increased from 16)
        ##padding is 1 to preserve spatial dimensions otherwise image would get smaller after conv layer
        ##stride is 1 to scan every pixel
        ##learns broader details in first layer
        self.bn1 = nn.BatchNorm2d(32)
        ##batch norm helps with noisy/inconsistent inputs by normalizing activations
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        ##takes 32 feature maps from previous layer, applies another conv layer to learn finer details
        ##makes 64 feature maps now, doubling the number of features learned
        self.bn2 = nn.BatchNorm2d(64)
        ##batch norm after second conv layer
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        ##third conv layer to learn even finer details, makes 128 feature maps (increased from 64)
        self.bn3 = nn.BatchNorm2d(128)
        ##batch norm after third conv layer
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        ##moves through image in 2x2 blocks, takes max value in each block
        ##reduces image size by half, retaining important features
        
        self.dropout = nn.Dropout(0.3)
        ##randomly drops 30% of neurons during training to prevent overfitting to clean training data
        
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        ##fully connected layer to interpret features learned by conv layers
        ##128 feature maps of size 8x8 flattened to 8192 inputs
        ##outputs 256 features learned from 8192 inputs (increased from 128)
        self.bn4 = nn.BatchNorm1d(256)
        ##batch norm for fully connected layer
        
        self.fc2 = nn.Linear(256, 128)
        ##intermediate fc layer for better feature learning
        
        self.fc3 = nn.Linear(128, 5)
        ##final output layer, takes 128 features and outputs 5 class scores since there are 5 classes we are classifying
        ##classes: whole, sixteenth, quarter, eighth, half notes
        ##these scores are called logits
        ###softmax will be applied later to convert logits to probabilities


##below we define forward pass of the model, which defines how input data flows through the network
##we use the relu activation function after each conv and fully connected layer except the last
##we use this activation function to introduce non-linearity, allowing the model to learn complex patterns, while also staying efficient to compute due to its simple max(0,x) operation
##basically relu just keeps important positive activations and discards negative ones, helping the model focus on relevant features, which is important for image data in this case where many pixels may be irrelevant

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        ##apply conv1, batch norm, relu activation function, then max pooling
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        ##apply conv2, batch norm, relu activation function, then max pooling
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        ##apply conv3, batch norm, relu activation function, then max pooling
        x = x.view(-1, 128 * 8 * 8)
        ##flatten feature maps to feed into fully connected layer
        x = F.relu(self.bn4(self.fc1(x)))
        ##apply fc1, batch norm, and relu activation
        x = self.dropout(x)
        ##apply dropout to prevent overfitting
        x = F.relu(self.fc2(x))
        ##apply fc2 and relu activation
        x = self.dropout(x)
        ##apply dropout again
        x = self.fc3(x)
        ##apply final output layer to get logits
        return x
        ##return logits for each class

