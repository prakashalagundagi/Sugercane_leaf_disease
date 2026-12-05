<div align="center">

# 🌱 SugarcaneGuard AI

### Intelligent Sugarcane Disease Detection & Treatment Recommendation System

**Detect Early. Protect Crops. Improve Productivity.**

![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python)
![AI](https://img.shields.io/badge/Artificial_Intelligence-Enabled-purple?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi)
![Agriculture](https://img.shields.io/badge/Smart-Agriculture-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-In_Development-orange?style=for-the-badge)

</div>

---

## 📖 About SugarcaneGuard

SugarcaneGuard AI is an intelligent agricultural application designed
to assist farmers in identifying sugarcane diseases through image-based
analysis and providing appropriate disease management recommendations.

The project combines artificial intelligence, deep learning,
image processing and agricultural knowledge to support early
disease identification and sustainable farming practices.

---

## 🎯 Project Objectives

- Identify sugarcane diseases using leaf images.
- Support early detection of crop diseases.
- Provide disease-specific management recommendations.
- Help farmers understand disease symptoms.
- Recommend suitable preventive measures.
- Reduce unnecessary pesticide usage.
- Support sustainable sugarcane cultivation.
- Improve agricultural productivity through technology.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🔍 Disease Detection | Identify trained disease categories from uploaded images |
| 🧠 AI Classification | Deep learning-based image classification |
| 📷 Image Upload | Upload sugarcane leaf images for analysis |
| 📊 Confidence Score | Display model prediction confidence |
| 💊 Treatment Guidance | Disease-specific management recommendations |
| 🛡️ Disease Prevention | Preventive and cultural control measures |
| 🌿 Healthy Leaf Detection | Identify healthy sugarcane leaves when supported |
| 📁 Dataset Management | Organize and manage training images |
| ⚙️ Model Training | Train and improve disease classification models |
| 📈 Training Monitoring | Monitor model training progress |
| 🔄 Data Augmentation | Improve training dataset diversity |
| 🌐 Web Interface | Accessible disease diagnosis platform |

---

## 🍃 Target Classification Categories

SugarcaneGuard aims to support the following 12 categories.

| No. | Category | Classification |
|----:|----------|----------------|
| 01 | Banded Chlorosis | Chlorosis condition |
| 02 | Brown Rust | Fungal disease |
| 03 | Brown Spot | Leaf disease |
| 04 | Dried Leaves | Leaf drying condition |
| 05 | Grassy Shoot Disease | Phytoplasma disease |
| 06 | Healthy Leaves | Healthy condition |
| 07 | Mosaic Disease | Viral disease |
| 08 | Pokkah Boeng Disease | Fungal disease |
| 09 | Sett Rot Disease | Fungal disease |
| 10 | Smut Disease | Fungal disease |
| 11 | Viral Disease | General viral category |
| 12 | Yellow Leaf Disease | Viral disease |

> Actual supported categories depend on the trained model
> and its corresponding class_names.json file.

> General labels such as Viral Disease, Brown Spot and
> Banded Chlorosis require dataset validation before
> reliable disease-specific diagnosis.

---

## 🧠 Artificial Intelligence Pipeline

```mermaid
flowchart TD
    A[Sugarcane Image Dataset] --> B[Data Validation]
    B --> C[Duplicate Removal]
    C --> D[Image Preprocessing]
    D --> E[Data Augmentation]
    E --> F[Model Training]
    F --> G[Model Evaluation]
    G --> H[Trained AI Model]
    H --> I[Disease Prediction]
    I --> J[Management Recommendations]
```

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Farmer or User] --> B[Web Application]
    B --> C[Upload Sugarcane Image]
    C --> D[FastAPI Backend]
    D --> E[Image Preprocessing]
    E --> F[Trained Classification Model]
    F --> G[Disease Prediction]
    F --> H[Confidence Score]
    G --> I[Recommendation Module]
    I --> J[Treatment Guidance]
    I --> K[Preventive Measures]
    H --> L[Diagnosis Dashboard]
    J --> L
    K --> L
```

---

## 🔄 Application Workflow

```mermaid
flowchart LR
    A[Upload Image] --> B[Validate Image]
    B --> C[Preprocess Image]
    C --> D[AI Prediction]
    D --> E[Identify Category]
    E --> F[Management Guidance]
    F --> G[Display Results]
```

---

## 📸 Image Preprocessing

Image preprocessing prepares the input image for
the disease classification model.

### Processing Techniques

- Image validation
- Image resizing
- Image normalization
- Color channel conversion
- Duplicate image detection
- Dataset organization
- Invalid image removal

These techniques help maintain consistent image
quality and improve the training workflow.

---

## 🔄 Data Augmentation

Data augmentation increases dataset diversity by
creating modified versions of existing images.

| Technique | Configuration |
|-----------|---------------|
| Horizontal Flip | 50% probability |
| Vertical Flip | 50% probability |
| Rotation | ±10° |
| Brightness | ±5% |
| Contrast | ±5% |
| Zoom | 0.95–1.05 |
| Width Shift | ±3% |
| Height Shift | ±3% |
| Sharpness | ±5% |

### Benefits

- Improve dataset diversity.
- Reduce model overfitting.
- Improve generalization.
- Support class balancing.
- Improve robustness to image variations.

Augmentation should be applied only to training data.
Validation and testing datasets should remain independent.

---

## 📁 Dataset Organization

The target dataset contains disease-specific
sugarcane image folders.

```text
Dataset/
│
├── Diseases/
│   ├── Banded Chlorosis/
│   ├── Brown Rust/
│   ├── Brown Spot/
│   ├── Grassy Shoot/
│   ├── Mosaic/
│   ├── Pokkah Boeng/
│   ├── Sett Rot/
│   ├── Smut/
│   ├── Viral Disease/
│   └── Yellow Leaf/
│
├── Healthy Leaves/
└── Dried Leaves/
```

### Dataset Management

- Class-wise image organization
- Duplicate image removal
- Corrupted image detection
- Class balancing
- Dataset validation
- Image augmentation
- Training and testing separation

---

## 💊 Disease Management Recommendation System

SugarcaneGuard is designed to provide disease-specific
management guidance based on the predicted category.

### Recommendation Categories

- Disease description
- Common symptoms
- Possible causes
- Preventive measures
- Cultural control methods
- Biological management options
- Chemical control guidance, where appropriate
- Crop monitoring recommendations

### Responsible Pesticide Usage

The recommendation system should prioritize:

- Products authorized for the intended agricultural use in India.
- Official product-label instructions.
- Appropriate crop and disease combinations.
- Sustainable disease management practices.
- Reduced unnecessary chemical applications.
- Farmer and environmental safety.

> Pesticide recommendations must be verified against
> current Indian registrations and approved product labels.

> AI-generated recommendations are not a substitute
> for professional agricultural advice.

---

## 🛡️ Preventive Disease Management

Not all sugarcane diseases can be cured using pesticides.

SugarcaneGuard promotes integrated disease management
through appropriate preventive practices.

| Management Method | Purpose |
|-------------------|---------|
| Disease-free planting material | Reduce disease introduction |
| Resistant varieties | Reduce disease susceptibility |
| Field sanitation | Reduce sources of infection |
| Proper irrigation | Reduce crop stress |
| Balanced fertilization | Maintain plant health |
| Vector management | Reduce insect-transmitted diseases |
| Regular crop monitoring | Support early disease detection |
| Removal of infected plants | Limit disease spread when appropriate |
| Crop rotation | Reduce certain soil-borne disease risks |

Existing damaged leaf tissue may not recover even
after successful disease management.

---

## 🛠️ Technology Stack

### Artificial Intelligence & Image Processing

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![AI](https://img.shields.io/badge/Deep_Learning-FF6F00?style=for-the-badge)
![Image Processing](https://img.shields.io/badge/Image_Processing-5C3EE8?style=for-the-badge)

- Python
- Deep Learning
- Image Classification
- Image Preprocessing
- Data Augmentation

### Backend

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)

- FastAPI
- REST API
- Model Inference
- Image Upload Handling
- Training Status Monitoring

### Frontend

- Web-based user interface
- Image upload interface
- Disease prediction dashboard
- Treatment recommendation interface
- Training management interface

### Development Tools

![VS Code](https://img.shields.io/badge/VS_Code-007ACC?style=for-the-badge&logo=visualstudiocode)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github)

- Visual Studio Code
- Git
- GitHub
- Python Virtual Environment
- Google Colab

---

## 📊 Model Evaluation

The model should be evaluated using independent
validation and testing datasets.

| Evaluation Metric | Purpose |
|-------------------|---------|
| Accuracy | Overall classification performance |
| Precision | Reliability of positive predictions |
| Recall | Ability to identify actual disease samples |
| F1 Score | Balance between precision and recall |
| Confusion Matrix | Class-wise prediction analysis |
| Training Loss | Model learning performance |
| Validation Loss | Generalization performance |

Actual performance values should be published only
after completing model evaluation.

---

## ⚙️ Getting Started

### Prerequisites

- Python 3.x
- pip
- Git
- Trained classification model
- Valid class_names.json file
- Required Python dependencies

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

If requirements.txt is available:

```bash
pip install -r requirements.txt
```

### Start Application

Start the backend using the FastAPI entry point
configured in the project.

Ensure the trained model and class mapping files
are available before running disease predictions.

---

## 🔐 Model Safety and Reliability

- Validate uploaded image formats.
- Reject invalid or corrupted images.
- Verify model output dimensions.
- Validate model class mappings.
- Avoid unsupported disease predictions.
- Display prediction confidence.
- Handle model loading errors.
- Protect sensitive configuration files.
- Avoid presenting uncertain predictions as confirmed diagnoses.

---

## ⚡ Performance Optimization

- Efficient image preprocessing
- Organized training datasets
- Duplicate image removal
- Class balancing
- Controlled data augmentation
- Model reuse during inference
- Lightweight API communication
- Training progress monitoring
- Structured error handling

---

## ⚠️ Current Limitations

- Prediction quality depends on training dataset quality.
- Poor lighting may affect classification results.
- Blurred images may reduce prediction reliability.
- Different diseases may produce similar visual symptoms.
- Multiple diseases on one leaf may be difficult to identify.
- Unsupported categories require additional training.
- Confidence scores do not guarantee diagnostic accuracy.
- Some diseases require laboratory confirmation.
- Treatment recommendations require agricultural verification.

---

## 🌍 Sustainable Development Goals

SugarcaneGuard supports the principles of sustainable
agriculture and responsible resource management.

| SDG | Goal | Contribution |
|-----|------|--------------|
| SDG 2 | Zero Hunger | Support sustainable crop productivity |
| SDG 9 | Industry, Innovation and Infrastructure | Apply AI in agriculture |
| SDG 12 | Responsible Consumption and Production | Encourage responsible pesticide usage |
| SDG 15 | Life on Land | Promote sustainable farming practices |

---

## 🗺️ Development Roadmap

### Phase 1 — Foundation

- [x] Sugarcane disease dataset organization
- [x] Image preprocessing workflow
- [x] Data augmentation configuration
- [x] Duplicate image removal workflow
- [x] FastAPI backend development

### Phase 2 — Advanced Disease Detection

- [ ] Verify all 12 classification categories
- [ ] Complete class-wise dataset validation
- [ ] Improve model classification performance
- [ ] Evaluate precision, recall and F1 score
- [ ] Improve low-confidence prediction handling
- [ ] Validate disease-specific recommendations
- [ ] Verify authorized agricultural products

### Phase 3 — Smart Agriculture Features

- [ ] Multilingual farmer assistance
- [ ] Kannada and Hindi language support
- [ ] AI-powered agricultural chatbot
- [ ] Disease severity estimation
- [ ] Weather-based disease risk prediction
- [ ] Voice-based disease assistance
- [ ] Downloadable diagnosis reports
- [ ] Mobile application
- [ ] Offline disease detection

### Phase 4 — Intelligent Farming Ecosystem

- [ ] Real-time field monitoring
- [ ] IoT sensor integration
- [ ] Drone-based crop monitoring
- [ ] Geographic disease mapping
- [ ] Personalized crop management
- [ ] Agricultural expert consultation
- [ ] Advanced crop health analytics

---

## 🤝 Contributing

Contributions, agricultural knowledge, dataset improvements
and feature suggestions are welcome.

```bash
# Create a feature branch
git checkout -b feature/new-feature

# Stage changes
git add .

# Commit changes
git commit -m "feat: improve sugarcane disease detection"

# Push changes
git push origin feature/new-feature
```

Submit a pull request after testing your changes.

---

## 👨‍💻 Developer

### Prakash Alagundagi

Computer Science and Engineering Student

AI & Machine Learning | Full Stack Development | Smart Agriculture

[![GitHub](https://img.shields.io/badge/GitHub-Profile-black?style=for-the-badge&logo=github)](https://github.com/prakashalagundagi)

[![Portfolio](https://img.shields.io/badge/Portfolio-Visit_Website-blue?style=for-the-badge)](https://prakashalagundagi.github.io/My-Website-/)

---

<div align="center">

## ⭐ Support SugarcaneGuard AI

If you find this project useful, consider giving
the repository a star.

### 🌱 Detect. Protect. Grow.

**Artificial Intelligence for Sustainable Agriculture**

**Built with ❤️ for Farmers and the Future of Agriculture**

Copyright © 2026 SugarcaneGuard AI

</div>
