# Step-by-Step Project Guide

## Phase 1 - Setup

What to do:
- create project folder
- create virtual environment
- install dependencies

Why:
- keeps the project isolated and reproducible

Expected output:
- working Python environment
- clean project structure

Common mistakes:
- installing packages globally
- forgetting to activate the virtual environment

How to verify:
- run `python --version`
- run `pip list`

## Phase 2 - Dataset Collection

What to do:
- download the public chest X-ray dataset
- place it under `data/raw/chest_xray/`

Why:
- the model needs labeled examples to learn normal vs pneumonia patterns

Expected output:
- train, val, and test folders with class subfolders

Common mistakes:
- wrong folder names
- mixing train and test data

How to verify:
- inspect folder structure
- run the preview command

## Phase 3 - Image Preprocessing

What to do:
- resize images to a fixed size
- batch images
- apply basic augmentation

Why:
- neural networks require consistent input shapes
- augmentation improves generalization

Expected output:
- preview montage and ready-to-train data pipeline

Common mistakes:
- using inconsistent image sizes
- applying heavy augmentation that distorts medical details

How to verify:
- open `outputs/plots/dataset_preview.png`

## Phase 4 - Model Building

What to do:
- build a transfer learning model using MobileNetV2
- add a binary classification head

Why:
- transfer learning is faster and better for small student datasets

Expected output:
- compiled Keras model

Common mistakes:
- training from scratch on limited data
- using a large model that is too slow on CPU

How to verify:
- print the model summary during experimentation

## Phase 5 - Training

What to do:
- train on the training split
- monitor validation performance
- save the best model

Why:
- helps the model learn useful disease patterns while reducing overfitting

Expected output:
- saved model file
- training history CSV
- training curve plot

Common mistakes:
- too many epochs
- ignoring validation loss

How to verify:
- check `models/pneumonia_mobilenet.keras`
- check `outputs/reports/training_history.csv`

## Phase 6 - Evaluation

What to do:
- test the model on unseen images
- generate accuracy, precision, recall, AUC, confusion matrix

Why:
- shows whether the model generalizes

Expected output:
- classification report
- confusion matrix plot

Common mistakes:
- evaluating on training data
- reporting only accuracy

How to verify:
- open `outputs/reports/classification_report.txt`
- open `outputs/plots/confusion_matrix.png`

## Phase 7 - Prediction

What to do:
- run inference on one image
- save result visualization

Why:
- simulates AI-assisted screening for a new patient scan

Expected output:
- predicted label and confidence
- saved prediction plot

Common mistakes:
- wrong image path
- predicting before loading a trained model

How to verify:
- open `outputs/plots/prediction_result.png`

## Phase 8 - Visualization

What to do:
- capture plots and sample outputs
- move the best assets into `images/`

Why:
- strengthens GitHub and resume presentation

Expected output:
- polished screenshots for README

Common mistakes:
- leaving outputs only in local folders and not documenting them

How to verify:
- README displays images properly on GitHub

## Phase 9 - GitHub Publishing

What to do:
- commit code in small steps
- push to GitHub
- write a strong README

Why:
- recruiters value clean proof of work

Expected output:
- professional public repository

Common mistakes:
- one huge final commit
- weak or missing documentation

How to verify:
- repo shows clear commits, screenshots, and instructions

## Phase 10 - Final Output

What to do:
- record final results
- prepare interview explanation
- link repo in resume and LinkedIn

Why:
- turns a coursework-style build into a portfolio asset

Expected output:
- strong proof project for applications

Common mistakes:
- not being able to explain tradeoffs
- not keeping sample outputs ready

How to verify:
- you can explain the project in 2 minutes and also run the code live

