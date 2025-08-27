KHIA - Knowledge in Chemistry via Artificial Intelligence

KHIA is an open-source intelligent platform designed to accelerate the early stages of drug discovery. By leveraging machine learning, the tool predicts the biological activity of chemical compounds against specific biological targets, helping researchers and students prioritize promising molecules for synthesis and testing.

Problem Statement

Drug discovery is notoriously expensive, time-consuming, and prone to high failure rates. Millions of compounds must be screened before a single approved drug is identified. KHIA addresses this challenge by:

Reducing Cost and Time: Avoids unnecessary synthesis and testing of compounds with low likelihood of success.

Increasing Success Rates: Uses predictive models to identify compounds with more promising activity profiles.

Democratizing Research: Provides a powerful cheminformatics tool through a simple web interface, accessible even to users without advanced programming skills.

Key Features

KHIA is built on a modular architecture with an AI-powered backend.

Dynamic Activity Predictor

Search any biological target in the ChEMBL database.

KHIA automatically downloads, processes, and trains a machine learning model (Random Forest) specific to the selected target.

Handles class imbalance using SMOTE.

Trained models are cached with performance metadata stored locally for traceability.

Flexible Analysis Interface

Compound Search: Enter the name, synonym, or formula of a compound (e.g., "Aspirin", "Gefitinib", "H2O") to retrieve its SMILES structure from PubChem.

Direct SMILES Input: Submit one or more SMILES strings for batch analysis.

Returns predictions (ACTIVE/INACTIVE) with confidence scores.

Utility Tools

SMILES Finder: Quickly retrieve the chemical structure of a compound.

Real-Time Pipeline Feedback: Monitor each stage of the AI pipeline, from data collection to model training.

Running KHIA as a Portable Application

KHIA is available as a self-contained executable for Windows, allowing you to run it without installing Python or additional libraries.

Requirements

Windows 64-bit operating system

A modern web browser (Chrome, Firefox, Edge, etc.)

Instructions

Go to the Releases
 section of this repository.

Download the latest KHIA_Launcher.exe.

Place the file in any folder (or USB drive) and double-click it.

The first launch may take 20–40 seconds while dependencies are extracted.

Your default browser will open automatically at http://127.0.0.1:5000 with KHIA ready to use.

To exit, close the browser tab and the background process will stop automatically.

Running from Source (For Developers)

If you want to contribute or modify KHIA, you can run it directly from the source code.

1. Prerequisites

Miniconda
 or Anaconda (recommended for installing rdkit)

Git installed

2. Clone the Repository

git clone https://github.com/Whitehat083/KHIA.git
cd KHIA


3. Create and Activate a Conda Environment

conda create --name khia_env python=3.11
conda activate khia_env


4. Install Dependencies
First, install rdkit via conda-forge:

conda install -c conda-forge rdkit


Then install the remaining dependencies:

pip install -r requirements.txt


5. Start the Application

flask run


The application will be available at http://127.0.0.1:5000.

Technologies Used

Backend: Python, Flask

Frontend: HTML5, CSS3, JavaScript

Cheminformatics & AI: RDKit, Scikit-learn, Pandas, Imbalanced-learn

External APIs: ChEMBL, PubChem

Database: SQLite

Packaging: PyInstaller
