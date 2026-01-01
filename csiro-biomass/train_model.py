import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class BiomassDataset(Dataset):
    def __init__(self, df, image_dir, transform=None, is_train=True):
        self.df = df.copy()
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.is_train = is_train
        
        self.df['image_id'] = self.df['sample_id'].str.split('__').str[0]
        self.unique_images = self.df['image_id'].unique()
        
        self.state_encoder = {'Tas': 0, 'Vic': 1, 'NSW': 2, 'WA': 3}
        self.species_encoder = self._create_species_encoder()
        
    def _create_species_encoder(self):
        species_list = [
            'Ryegrass_Clover', 'Ryegrass', 'Phalaris_Clover', 'Clover', 'Fescue',
            'Lucerne', 'Phalaris_BarleyGrass_SilverGrass_SpearGrass_Clover_Capeweed',
            'Fescue_CrumbWeed', 'WhiteClover', 'Phalaris', 'Phalaris_Ryegrass_Clover',
            'Phalaris_Clover_Ryegrass_Barleygrass_Bromegrass', 'SubcloverLosa',
            'SubcloverDalkeith', 'Mixed'
        ]
        return {s: i for i, s in enumerate(species_list)}
    
    def __len__(self):
        return len(self.unique_images)
    
    def __getitem__(self, idx):
        image_id = self.unique_images[idx]
        image_rows = self.df[self.df['image_id'] == image_id]
        
        image_path = self.image_dir / image_rows.iloc[0]['image_path']
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        row = image_rows.iloc[0]
        
        if 'Pre_GSHH_NDVI' in row:
            ndvi = float(row['Pre_GSHH_NDVI'])
            height = float(row['Height_Ave_cm'])
            state = self.state_encoder.get(row['State'], 0)
            species = self.species_encoder.get(row['Species'], 0)
            if 'Sampling_Date' in row:
                date = pd.to_datetime(row['Sampling_Date'])
                month = date.month
            else:
                month = 6
        else:
            ndvi = 0.657423
            height = 7.595985
            state = 0
            species = 0
            month = 6
        
        tabular_features = torch.tensor([ndvi, height, state, species, month], dtype=torch.float32)
        
        if self.is_train:
            targets = {}
            for _, r in image_rows.iterrows():
                targets[r['target_name']] = float(r['target'])
            
            target_values = torch.tensor([
                targets.get('Dry_Green_g', 0.0),
                targets.get('Dry_Dead_g', 0.0),
                targets.get('Dry_Clover_g', 0.0),
                targets.get('GDM_g', 0.0),
                targets.get('Dry_Total_g', 0.0)
            ], dtype=torch.float32)
            
            return image, tabular_features, target_values, image_id
        else:
            return image, tabular_features, image_id

class BiomassModel(nn.Module):
    def __init__(self, num_tabular_features=5, num_targets=5):
        super(BiomassModel, self).__init__()
        
        self.cnn = models.efficientnet_b0(pretrained=True)
        self.cnn_features = self.cnn.classifier[1].in_features
        self.cnn.classifier = nn.Identity()
        
        self.tabular_net = nn.Sequential(
            nn.Linear(num_tabular_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        combined_dim = self.cnn_features + 32
        self.fusion = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.output_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 1)
            ) for _ in range(num_targets)
        ])
        
    def forward(self, image, tabular):
        cnn_features = self.cnn(image)
        tabular_features = self.tabular_net(tabular)
        combined = torch.cat([cnn_features, tabular_features], dim=1)
        fused = self.fusion(combined)
        
        outputs = [head(fused) for head in self.output_heads]
        return torch.cat(outputs, dim=1)

def weighted_r2_loss(predictions, targets, weights):
    weights_tensor = torch.tensor(weights, device=predictions.device).view(1, -1)
    target_mean = targets.mean(dim=0, keepdim=True)
    ss_res = ((targets - predictions) ** 2 * weights_tensor).sum()
    ss_tot = ((targets - target_mean) ** 2 * weights_tensor).sum()
    
    if ss_tot == 0:
        return torch.tensor(0.0, device=predictions.device)
    
    r2 = 1 - (ss_res / ss_tot)
    return -r2

def calculate_weighted_r2(predictions, targets, weights):
    predictions = predictions.cpu().numpy()
    targets = targets.cpu().numpy()
    
    weights = np.array(weights)
    target_mean = np.mean(targets, axis=0, keepdims=True)
    
    ss_res = np.sum(((targets - predictions) ** 2) * weights)
    ss_tot = np.sum(((targets - target_mean) ** 2) * weights)
    
    if ss_tot == 0:
        return 0.0
    
    r2 = 1 - (ss_res / ss_tot)
    return r2

def train_model(model, train_loader, val_loader, num_epochs=50, device='cuda'):
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    weights = [0.1, 0.1, 0.1, 0.2, 0.5]
    
    best_val_r2 = -float('inf')
    best_model_state = None
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for images, tabular, targets, _ in train_loader:
            images = images.to(device)
            tabular = tabular.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(images, tabular)
            
            loss = weighted_r2_loss(outputs, targets, weights)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        scheduler.step()
        
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for images, tabular, targets, _ in val_loader:
                images = images.to(device)
                tabular = tabular.to(device)
                targets = targets.to(device)
                
                outputs = model(images, tabular)
                loss = weighted_r2_loss(outputs, targets, weights)
                val_loss += loss.item()
                
                all_preds.append(outputs)
                all_targets.append(targets)
        
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        val_r2 = calculate_weighted_r2(all_preds, all_targets, weights)
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val R²: {val_r2:.4f}')
        
        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            best_model_state = model.state_dict().copy()
    
    model.load_state_dict(best_model_state)
    return model, best_val_r2

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    
    print(f'训练集图片数: {train_df["sample_id"].str.split("__").str[0].nunique()}')
    print(f'测试集图片数: {test_df["sample_id"].str.split("__").str[0].nunique()}')
    
    from sklearn.model_selection import train_test_split
    unique_images = train_df['sample_id'].str.split('__').str[0].unique()
    train_images, val_images = train_test_split(unique_images, test_size=0.2, random_state=42)
    
    train_df_filtered = train_df[train_df['sample_id'].str.split('__').str[0].isin(train_images)]
    val_df_filtered = train_df[train_df['sample_id'].str.split('__').str[0].isin(val_images)]
    
    print(f'训练集图片数: {len(train_images)}, 验证集图片数: {len(val_images)}')
    
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = BiomassDataset(train_df_filtered, '.', transform=train_transform, is_train=True)
    val_dataset = BiomassDataset(val_df_filtered, '.', transform=val_transform, is_train=True)
    test_dataset = BiomassDataset(test_df, '.', transform=val_transform, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    
    model = BiomassModel().to(device)
    
    print('开始训练...')
    model, best_r2 = train_model(model, train_loader, val_loader, num_epochs=30, device=device)
    print(f'最佳验证R²: {best_r2:.4f}')
    
    torch.save(model.state_dict(), 'best_model.pth')
    print('模型已保存为 best_model.pth')
    
    model.eval()
    predictions = []
    image_ids = []
    
    with torch.no_grad():
        for images, tabular, ids in test_loader:
            images = images.to(device)
            tabular = tabular.to(device)
            
            outputs = model(images, tabular)
            outputs = outputs.cpu().numpy()[0]
            
            image_id = ids[0]
            target_names = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
            
            for i, target_name in enumerate(target_names):
                sample_id = f'{image_id}__{target_name}'
                predictions.append([sample_id, max(0, outputs[i])])
                image_ids.append(sample_id)
    
    submission_df = pd.DataFrame(predictions, columns=['sample_id', 'target'])
    submission_df.to_csv('submission.csv', index=False)
    print('提交文件已保存为 submission.csv')
    print(submission_df)

if __name__ == '__main__':
    main()
