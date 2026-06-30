import os
import tarfile
import requests
import scipy.io
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

def download_dataset():
    """Download and extract the Oxford Flowers 102 dataset if it does not already exist."""
    root_dir = "flower_data"
    os.makedirs(root_dir, exist_ok=True)
    
    image_url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
    label_url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat"
    
    image_tgz_path = os.path.join(root_dir, "102flowers.tgz")
    label_path = os.path.join(root_dir, "imagelabels.mat")

    def download_file(url, save_path):
        if os.path.exists(save_path):
            print(f"Already exists: {save_path}")
            return

        print(f"Downloading {url} ...")
        response = requests.get(url, stream=True)
        response.raise_for_status()

        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        print(f"Saved to {save_path}")

    download_file(image_url, image_tgz_path)
    download_file(label_url, label_path)

    jpg_dir = os.path.join(root_dir, "jpg")

    if not os.path.exists(jpg_dir):
        print("Extracting images...")
        with tarfile.open(image_tgz_path, "r:gz") as tar:
            tar.extractall(path=root_dir)
        print("Extraction complete.")
    else:
        print(f"Already extracted: {jpg_dir}")
    
    print("Finish Downloading")
    return root_dir


class FlowerDataset(Dataset):
    """Custom PyTorch Dataset for loading Oxford Flowers 102 images and labels."""
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.image_dir = os.path.join(root_dir, "jpg")
        self.transform = transform
        self.labels = self.load_and_correct_labels()
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        image = self.retrieve_images(idx)   
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        return image, label
    
    def load_and_correct_labels(self):
        """Load labels from the .mat file and convert them from 1-indexed to 0-indexed labels."""
        self.labels_mat = scipy.io.loadmat(os.path.join(self.root_dir, "imagelabels.mat"))
        labels = self.labels_mat["labels"][0] - 1  #pytorch needs 0 idx label
        return labels
        
    def retrieve_images(self, idx):
        """Load an image by index and convert it to RGB format."""
        image_name = f"image_{idx + 1:05d}.jpg"
        image_path = os.path.join(self.image_dir, image_name)
        with Image.open(image_path) as img:  #read images as RGB images
            image = img.convert("RGB")
        return image


class SubsetWithTransform:
    """Wrap a dataset subset and apply a transform when retrieving each sample."""
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
        
    def __len__(self):
        return len(self.subset)
    
    def __getitem__(self, idx):
        image, label = self.subset[idx]
        if self.transform:
            image = self.transform(image)
        return image, label  
    

def split_dataset(dataset, val_fraction=0.15, test_fraction=0.15):
    total_size = len(dataset)
    test_size = int(len(dataset) * test_fraction)
    val_size = int(len(dataset) * val_fraction)
    train_size = total_size - test_size - val_size
    train_data, val_data, test_data = random_split(dataset, [train_size, val_size, test_size])
    return train_data, val_data, test_data

def get_transforms(mean, std):
    """Create training and validation/test transforms using the computed normalization statistics."""
    augmentation_transforms = [
        transforms.RandomHorizontalFlip(p=0.5),
        #transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1)
    ]
    
    main_transforms = [
        transforms.Resize(144),
        transforms.CenterCrop(128),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ]
    
    augmented = transforms.Compose(augmentation_transforms + main_transforms)
    normal = transforms.Compose(main_transforms)
    return augmented, normal


def compute_mean_std(train_dataloader):
    """Compute channel-wise mean and standard deviation from the training dataset."""
    mean = 0
    std = 0
    total_images = 0
    
    for images, _ in train_dataloader:
        batch_size = images.size(0)
        images = images.view(batch_size, images.size(1), -1)
        
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images += batch_size
        
    mean /= total_images
    std /=total_images
    
    return mean, std


def create_dataloaders(
    batch_size=64,
    val_fraction=0.15,
    test_fraction=0.15
):
    root_dir = download_dataset()
    dataset_raw = FlowerDataset(root_dir)

    train_subset, val_subset, test_subset = split_dataset(
        dataset_raw,
        val_fraction=val_fraction,
        test_fraction=test_fraction
    )

    stat_transform = transforms.Compose([
        transforms.Resize(144),
        transforms.CenterCrop(128),
        transforms.ToTensor()
    ])

    stat_dataset = SubsetWithTransform(train_subset, stat_transform)

    stat_dataloader = DataLoader(
        stat_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    mean, std = compute_mean_std(stat_dataloader)

    train_transform, val_transform = get_transforms(
        mean=mean,
        std=std
    )

    train_dataset = SubsetWithTransform(train_subset, train_transform)
    val_dataset = SubsetWithTransform(val_subset, val_transform)
    test_dataset = SubsetWithTransform(test_subset, val_transform)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_dataloader, val_dataloader, test_dataloader, dataset_raw, mean, std