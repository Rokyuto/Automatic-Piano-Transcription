import torch
from torchmetrics import Precision, Recall, F1Score

# Model Containing ONLY Convolutional Layers
class AllConv(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # The model receives 5 spectrogram frames at a time (context window), each frame containing 229 frequency bins
        self.input_layer = torch.nn.Identity() # Input: (batch_size, num_input_channels=1, context_window_size=5, frequency_bins_per_frame=229)
        self.conv_layers = torch.nn.Sequential(
            # First Convolutional Block
            torch.nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(3,3)), # Context Dimension Reduced to 3 Frames via the Kernel Size and the Default Padding of 1
            torch.nn.ReLU(),

            torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(3,3)), # Context Dimension Reduced to 1 Frame via the Kernel Size and the Default Padding of 1
            torch.nn.BatchNorm2d(num_features=32), # Normalize the layer's pre-activation values to limit how far the activation distribution drifts away from 0-mean and unit-variance and keep the nonlinearity from saturating
            torch.nn.ReLU(),

            torch.nn.MaxPool2d(kernel_size=(1,2)),
            torch.nn.Dropout(p=0.25),

            # The Network is now Focussed in the Middle Frame - Context Dimension is 1 Frame

            # Second Convolutional Block
            torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1,3)),
            torch.nn.BatchNorm2d(num_features=32), # Normalize the layer's pre-activation values to limit how far the activation distribution drifts away from 0-mean and unit-variance and keep the nonlinearity from saturating
            torch.nn.ReLU(),

            torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(1, 3)),
            torch.nn.BatchNorm2d(num_features=32), # Normalize the layer's pre-activation values to limit how far the activation distribution drifts away from 0-mean and unit-variance and keep the nonlinearity from saturating
            torch.nn.ReLU(),

            torch.nn.MaxPool2d(kernel_size=(1,2)),
            torch.nn.Dropout(p=0.25),

            # Third Convolutional Block
            torch.nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(1,25)),
            torch.nn.BatchNorm2d(num_features=64), # Normalize the layer's pre-activation values to limit how far the activation distribution drifts away from 0-mean and unit-variance and keep the nonlinearity from saturating
            torch.nn.ReLU(),

            torch.nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(1, 25)),
            torch.nn.BatchNorm2d(num_features=128), # Normalize the layer's pre-activation values to limit how far the activation distribution drifts away from 0-mean and unit-variance and keep the nonlinearity from saturating
            torch.nn.ReLU(),

            torch.nn.Dropout(p=0.5),

            # Output Convolutional Layer - Produce Probability Predictions of the Frame for All Piano Keys.
            torch.nn.Conv2d(in_channels=128, out_channels=88, kernel_size=(1, 1)),
            torch.nn.BatchNorm2d(num_features=88),

            torch.nn.AvgPool2d(kernel_size=(1,6)),

            torch.nn.Sigmoid() # Apply Logistic Nonlinearity. Output range in the interval [0,1]
        )

    def forward(self, input_x):
        input_x = self.input_layer(input_x)
        prediction_y = self.conv_layers(input_x)
        prediction_y = prediction_y.squeeze(-1).squeeze(-1) # Remove Spacial Dimensions
        return prediction_y # Prediction Shape: (batch_size,88) - Probability Prediction for All 88 Piano Keys

# Model Containing a mix with Convolutional Layers followed by Dense Layers
class ConvNet(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # The model receives 5 spectrogram frames at a time (context window), each frame containing 229 frequency bins
        self.input_layer = torch.nn.Identity() # Input: (batch_size, num_input_channels=1, context_window_size=5, frequency_bins_per_frame=229)
        self.conv_layers = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(3,3), padding=(1,0)), # Preserve the Context Dimension to be 5 and do NOT Add Padding to the Frequency Dimension
            torch.nn.ReLU(),

            torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(3,3), padding=(1,0)), # Preserve the Context Dimension to be 5 and do NOT Add Padding to the Frequency Dimension
            torch.nn.BatchNorm2d(num_features=32),
            torch.nn.ReLU(),

            torch.nn.MaxPool2d(kernel_size=(1,2)),
            torch.nn.Dropout(p=0.25),

            torch.nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3,3), padding=(1,0)), # Preserve the Context Dimension to be 5 and do NOT Add Padding to the Frequency Dimension
            torch.nn.ReLU(),

            torch.nn.MaxPool2d(kernel_size=(1,2)),
            torch.nn.Dropout(p=0.25)
        )
        # After the Convolutional Layers, selecting the Middle Frame produces a tensor with shape: (batch_size, 64, 55)
        self.dense_layers = torch.nn.Sequential(
            torch.nn.Linear(in_features=64 * 55, out_features=512), # 64 * 55 flatten the output of the Convolutional Block
            torch.nn.ReLU(),

            torch.nn.Dropout(p=0.5),

            # Output Dense Layer - Produce Probability Predictions of the Frame for All Piano Keys.
            torch.nn.Linear(in_features=512, out_features=88),
            torch.nn.Sigmoid() # Apply Logistic Nonlinearity. Output range in the interval [0,1]
        )

    def forward(self, input_x):
        input_x = self.input_layer(input_x)
        x = self.conv_layers(input_x) # Pass the Input Data through the Convolutional Layers
        x = x[:, :, 2, :] # Select the middle frame (index 2)
        x = torch.flatten(x, start_dim=1) # Flatten the Feature Maps
        prediction_y = self.dense_layers(x) # Pass the Data through the Dense Layers and Produce Prediction Probabilities of the (Middle) Frame for All Piano Keys.
        return prediction_y # Prediction Shape: (batch_size,88) - Probability Prediction for All 88 Piano Keys

def configure_data():
    # TODO

def configure_optimizer(model, learning_rate, step_size):
    # ConvNet: learning_rate = 0.1 and step_size = 5 # Halving learning_rate every 5 epochs
    # 'AllConv': learning_rate = 1 and step_size = 10 # Halving learning_rate every 10 epochs

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.5)

    return optimizer, scheduler

def train_one_epoch(model, optimizer, train_loader, loss_fn, device):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        predictions = model(inputs)

        loss = loss_fn(predictions, targets)

        optimizer.zero_grad()
        loss.backward()

        optimizer.step()

        batch_size = inputs.size(0)

        total_loss += loss.item() * batch_size
        total_samples += inputs.size(0)

    avg_loss = total_loss / total_samples
    return avg_loss

def evaluate_model(model, val_loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            predictions = model(inputs)
            loss = loss_fn(predictions, targets)
            batch_size = inputs.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    avg_val_loss = total_loss / total_samples
    # Calculate Precision, Recall and F1
    precision = Precision(task="multilabel", threshold=0.5).to(device=device)
    recall = Recall(task="multilabel", threshold=0.5).to(device=device)
    f1 = F1Score(task="multilabel", threshold=0.5).to(device=device)

    return avg_val_loss, precision, recall, f1

def train_model(model, optimizer, scheduler, num_epochs, device):
    model = model.to(device)

    loss_fn = torch.nn.BCELoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "precision": [],
        "recall": [],
        "F1-score": []
    }

    print(f"\nTraining {model.name}")
    print("-" * 60)

    for epoch in range(num_epochs):
        training_loss = train_one_epoch(model, optimizer, train_loader, loss_fn, device)
        validation_loss, precision, recall, f1 = evaluate_model(model, val_loader, loss_fn, device)

        scheduler.step()
        current_learning_rate = optimizer.param_groups[0]['lr']

        history["train_loss"].append(training_loss)
        history["val_loss"].append(validation_loss)
        history["precision"].append(precision)
        history["recall"].append(recall)
        history["F1-score"].append(f1)

        print(
            f"Epoch: [{epoch+1}/{num_epochs}]: "
            f"Training loss: {training_loss:.4f}, "
            f"Validation loss: {validation_loss:.4f}, "
            f"Precision: {precision:.4f}, "
            f"Recall: {recall:.4f}, "
            f"F1-score: {f1:.4f}"
            f"Current learning_rate: {current_learning_rate:.4f}"
        )

    return model, history


if __name__ == '__main__':

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    convNet = ConvNet()
    allConvNet = AllConv()

    # Input: (batch_size, num_input_channels=1, num_frames_passed_to_model_at_a_time=5, frequency_bins_per_frame=229)
    #model_input = torch.randn(16, 1, 5, 229)

    convNet, convNet_history = train_model()
    allConvNet, allConvNet_history = train_model()
