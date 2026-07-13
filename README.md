# NutriEat Recommendation System Backend

This repository contains the backend implementation of **NutriEat**, a nutrition-based food and recipe recommendation system developed for the **6003CMD Dissertation and Project Artefact** module at Coventry University.

The backend is built using **Python** and **Flask** and is responsible for handling recommendation logic, data processing, dietary filtering and communication with the Flutter frontend.

---

## Project Overview

NutriEat is designed to generate **nutritionally accurate** and **diet-compliant** food recommendations while following a **privacy-preserving approach**. Instead of relying on sensitive personal data such as age, gender, or BMI, the system uses nutritional features, user goals, and dietary preferences to produce recommendations.

The backend implements a two-stage hybrid recommendation model:

The system uses a hybrid recommendation model combining content-based and collaborative filtering to generate candidate food recommendations. Constraint-based filtering is then applied as a separate post-processing step to enforce dietary rules such as Halal, Vegan, and Keto, ensuring that all results are valid and compliant.

---
## Dataset

The recipe and nutritional dataset used in this project is not included in this repository due to file size limitations.

Instead, the dataset was obtained and adapted from the following source:

- Shaan Subbaiah (2025). *AllRecipes Scraper – Recipe and Nutritional Dataset*.  
  Available at: https://github.com/shaansubbaiah/allrecipes-scraper

The dataset was processed, cleaned, and structured into a CSV format (`recipe.csv`) to support the recommendation engine, including features such as caloric value, protein, fat, carbohydrates, sugars, and calcium.

Users who wish to replicate this project can obtain the dataset from the source above and format it accordingly.

---
## Backend Responsibilities

This backend is responsible for:

- loading and preprocessing nutritional datasets
- applying dietary classification and hard constraints
- calculating similarity using cosine similarity
- performing K-Nearest Neighbours (KNN) operations
- generating hybrid recommendation scores
- retrieving and updating user-related data from Firebase Firestore
- exposing recommendation results to the Flutter frontend through Flask API endpoints

---

## Core Features

- Hybrid recommendation engine
- Binary hard dietary constraints (e.g. Halal, Vegan, Keto)
- Cosine similarity-based nutritional matching
- KNN-based content and collaborative filtering
- Weighted hybrid recommendation scoring
- Firebase Firestore user-data integration
- Flask API endpoints for frontend communication
- Real-time backend support for the mobile application

---

## System Architecture

The backend works as the logic layer of the NutriEat system. Static nutritional data is loaded from CSV files, processed into normalized feature vectors, and combined with dynamic user interaction data stored in Firebase Firestore. The engine applies dietary filtering first, then similarity and collaborative logic, before returning structured JSON responses to the frontend.

---

## Recommendation Workflow

1. Load nutritional dataset from CSV
2. Clean and preprocess food data
3. Apply Min-Max normalization to nutritional features
4. Apply Binary Hard Constraints for dietary compliance
5. Compute nutritional similarity using Cosine Similarity
6. Use KNN for content-based and collaborative matching
7. Combine scores using a weighted hybrid formula
8. Return top recommendations as JSON response

---

## Technologies Used

- **Python 3**
- **Flask**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **Firebase Admin SDK**
- **Google Firebase Firestore**

---

## Project Structure

Example backend structure:

```bash
Nutrieat_Recommendation_System/
│
├── app.py
├── model.py
├── firebase_credentials.json
├── README.md
└── __pycache__/
