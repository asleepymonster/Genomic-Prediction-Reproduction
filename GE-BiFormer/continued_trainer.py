# -*- coding: utf-8 -*-
"""
Gene-Environment MoE Attention Model Training Script
Learnable Clustering + 5-fold Cross Validation
"""

import os
import json
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import argparse
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from config import config
from dataset import GeneEnvDataset, prepare_dataset
from model import GeneEnvAttentionModelWithMoE
from utils import EarlyStopping


def train_fold(model, train_loader, val_loader, device, trait_name, fold):
    """Train a single fold"""
    # Move model to device (CRITICAL FIX)
    model = model.to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.999)
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=config['lr_reduce_factor'],
        patience=config['lr_reduce_patience'],
        min_lr=config['min_lr']
    )

    criterion = nn.HuberLoss()
    early_stopper = EarlyStopping(
        patience=config['early_patience'],
        min_delta=config['early_min_delta'],
        mode='min',
        verbose=True
    )

    history = {
        'train_loss': [], 'val_loss': [], 'learning_rates': [],
        'train_r2': [], 'val_r2': [], 'train_pcc': [], 'val_pcc': [],
        'aux_loss': [], 'clustering_entropy': [],
        'best_epoch': 0, 'best_val_loss': float('inf')
    }

    best_val_loss = float('inf')
    best_epoch = 0

    prior=pd.read_csv("history.csv").iloc[:34]
    for key in prior.columns: history[key]=prior[key].tolist()
    best_epoch=34
    best_val_loss=float(prior.val_loss.min())
    model.load_state_dict(torch.load("epoch34.pt",map_location=device,weights_only=True))
    early_stopper.step(best_val_loss,model)
    scheduler.step(best_val_loss)
    torch.manual_seed(77)
    for epoch in range(34,config['epochs']):
        # Training phase
        model.train()
        epoch_train_loss = 0.0
        epoch_aux = 0.0
        epoch_clustering_entropy = 0.0
        all_targets = []
        all_preds = []

        for i,batch in enumerate(train_loader):
            if i in (10,100) or i%250==0: print(time.ctime(),epoch+1,i,len(train_loader))
            snp = batch['snp'].to(device)
            env = batch['env'].to(device)
            targets = batch['trait'].to(device)

            # Forward pass - returns (pred, aux_loss) by default
            preds, aux_loss = model(snp, env, hard_clustering=False)
            main_loss = criterion(preds, targets.squeeze())

            # Clustering auxiliary loss
            clustering_info = model.get_clustering_info()
            clustering_loss = 0.0
            if clustering_info is not None:
                entropy = clustering_info.get('entropy', torch.tensor(0.0))
                diversity = clustering_info.get('diversity', torch.tensor(0.0))
                
                entropy_loss = entropy
                diversity_loss = diversity
                
                clustering_loss = (
                    config.get('clustering_entropy_weight', 0.05) * entropy_loss +
                    config.get('clustering_diversity_weight', 0.01) * diversity_loss
                )
                epoch_clustering_entropy += entropy.item() * targets.size(0)

            loss = main_loss + config['aux_loss_coef'] * aux_loss + clustering_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_train_loss += main_loss.detach().item() * targets.size(0)
            epoch_aux += aux_loss.detach().item() * targets.size(0)
            all_targets.extend(targets.detach().cpu().numpy())
            all_preds.extend(preds.detach().cpu().numpy())

        train_loss = epoch_train_loss / len(train_loader.dataset)
        avg_aux = epoch_aux / len(train_loader.dataset)
        avg_clustering_entropy = epoch_clustering_entropy / len(train_loader.dataset)
        train_r2 = r2_score(all_targets, all_preds)
        train_pcc = np.corrcoef(np.array(all_targets).flatten(), np.array(all_preds).flatten())[0, 1]

        # Validation phase
        model.eval()
        val_loss_total = 0.0
        all_val_t = []
        all_val_p = []

        with torch.no_grad():
            for batch in val_loader:
                snp = batch['snp'].to(device)
                env = batch['env'].to(device)
                targets = batch['trait'].to(device)
                preds, _ = model(snp, env, hard_clustering=True)
                loss = criterion(preds, targets.squeeze())
                val_loss_total += loss.item() * targets.size(0)
                all_val_t.extend(targets.detach().cpu().numpy())
                all_val_p.extend(preds.detach().cpu().numpy())

        val_loss = val_loss_total / len(val_loader.dataset)
        val_r2 = r2_score(all_val_t, all_val_p)
        val_pcc = np.corrcoef(np.array(all_val_t).flatten(), np.array(all_val_p).flatten())[0, 1]

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)

        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['learning_rates'].append(current_lr)
        history['train_r2'].append(train_r2)
        history['val_r2'].append(val_r2)
        history['train_pcc'].append(train_pcc)
        history['val_pcc'].append(val_pcc)
        history['aux_loss'].append(avg_aux)
        history['clustering_entropy'].append(avg_clustering_entropy)

        # Print progress
        print(f"Fold {fold} Epoch {epoch+1}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Train R2: {train_r2:.4f} | Val R2: {val_r2:.4f} | "
              f"Entropy: {avg_clustering_entropy:.4f} | LR: {current_lr:.2e}")

        # Update best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(),"best.tmp")
            os.replace("best.tmp","best.pt")
        frame=pd.DataFrame({k:v for k,v in history.items() if isinstance(v,list) and len(v)==epoch+1})
        frame.to_csv(f"records/epoch{epoch+1}.csv",index=False)
        try:
            frame.to_csv("continued.csv",index=False)
        except PermissionError:
            print("See records directory")

        # Early stopping
        if early_stopper.step(val_loss, model):
            print(f"Fold {fold} Early stopping triggered, stopping training")
            break

    history['best_epoch'] = best_epoch
    history['best_val_loss'] = best_val_loss

    print(f"\n{trait_name} Fold {fold} training completed! Best epoch: {best_epoch}, Best val loss: {best_val_loss:.6f}")
    return model, history




