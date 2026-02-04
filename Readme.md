# 🧠 Implementation of a Generative Adversarial Network (GAN) for Realistic Image Synthesis and Data Augmentation in Computer Vision Tasks

This project implements a **DCGAN (Deep Convolutional Generative Adversarial Network)** capable of generating realistic synthetic images based on a custom dataset.  
It can also be used for **data augmentation** in computer vision tasks such as classification, detection, or segmentation.

---

## 📌 Features

✅ Train a GAN from scratch on your own image dataset  
✅ Generate realistic synthetic images for augmentation  
✅ Supports 224×224 images  
✅ Saves generated image samples after each epoch  
✅ Checkpoints saved every 5 epochs for model recovery  
✅ Extendable for face generation, object generation, or style transfer tasks  

---

## 🏗️ Project Structure

├── data/
│ ├── images/ # Folder containing training images
│ ├── train.txt # List of training image filenames
│ ├── val.txt # List of validation image filenames
│
├── outputs/ # Generated images saved per epoch
├── checkpoints/ # Model weights saved every 5 epochs
│
├── train.py # Main GAN training pipeline
├── generate_images.py # Script to generate images after training
├── requirements.txt # Python dependencies
└── README.md # Project documentation