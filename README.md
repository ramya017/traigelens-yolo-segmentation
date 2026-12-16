
# TriageLens YOLO26s Segmentation Module

## Overview
This module contains the trained YOLO26s segmentation model for the TriageLens CXR doctor-assistance system.

## Model Details
- Model: YOLO26s
- Task: Instance Segmentation
- Number of classes: 5
- Input image size: 640
- Confidence threshold: 0.05

## Supported Findings
1. Pneumothorax
2. Cardiomegaly
3. Consolidation
4. Edema
5. Pleural Effusion

## Folder Structure
- weights/: Trained model checkpoint
- inference/: Prediction, visualization and preprocessing scripts
- config/: Model and class configurations

## Installation
Install dependencies using:

pip install -r requirements.txt

Install a compatible PyTorch build separately.

## Model Usage
The predictor accepts an image path and returns predicted findings, confidence scores and segmentation masks.

The visualization module generates an image with mask overlays and contours.

## Important
This is a research prototype for authorized healthcare professionals. It is not a standalone diagnostic system. All outputs require review by a qualified doctor.
