import torch

def train_loop(train_dataloader,val_dataloader, model, device, loss_function, optimizer, epochs, save_path):
    """Train a model, evaluate it on the validation set, and save the best checkpoint."""
    model.to(device)
    metrics = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val_accuracy = 0
    for epoch in range(epochs):
        running_loss = 0
        model.train()
        for images, labels in train_dataloader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * len(labels)
        epoch_train_loss = running_loss / len(train_dataloader.dataset)
        metrics["train_loss"].append(epoch_train_loss)
        
        num_correct = 0
        running_val_loss = 0
        total = 0
        model.eval()
        print("Start Validation")
        with torch.no_grad():
            for images, labels in val_dataloader:
                images, labels = images.to(device), labels.to(device)
                
                outputs = model(images)
                loss = loss_function(outputs, labels)
                
                _, predicted = outputs.max(1)
                num_correct += (predicted == labels).sum().item()
                running_val_loss += loss.item() * len(labels)
                total += len(labels)
        print("Finish Validation")
        epoch_val_loss = running_val_loss / len(val_dataloader.dataset)
        epoch_val_accuracy = 100 * num_correct / total
        metrics["val_loss"].append(epoch_val_loss)
        metrics["val_accuracy"].append(epoch_val_accuracy)
        
        if epoch_val_accuracy > best_val_accuracy:
            best_val_accuracy = epoch_val_accuracy
            torch.save(model.state_dict(), save_path)
            print("Model Saved")
        
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {epoch_train_loss:.4f}, Validation Loss: {epoch_val_loss:.4f}, Validation Accuracy: {epoch_val_accuracy:.2f}")
    print(f"Best Validation Accuracy: {best_val_accuracy:.2f}")      
    return metrics         