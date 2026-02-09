# CV-to-Job Matcher

A Flask web application that matches uploaded CVs (PDF format) to relevant job postings. Users can upload their CV, and the app will extract the text and suggest the best-matching jobs from a predefined list.

## Features
- Upload your CV in PDF format
- Automatic extraction of text from your CV
- Job matching based on your CV content
- View matched jobs and their details

## Setup & Installation
1. **Clone the repository:**
   ```sh
   git clone https://github.com/Ethel217/RuntimeTerror
   cd hackathon
   ```
2. **Create a virtual environment (optional but recommended):**
   ```sh
   python3 -m venv venv
   source venv/bin/activate
   ```
3. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```
4. **Run the application:**
   ```sh
   python app.py
   ```
   The app will be available at `http://127.0.0.1:5000/`.

## Usage
- Open the app in your browser.
- Upload your CV in PDF format.
- View the list of matched jobs you are a good fit for and their details!

