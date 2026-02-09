# CV-to-Job Matcher

A Flask web application that matches uploaded CVs (PDF format) to relevant job postings. Users can upload their CV, and the app will extract the text and suggest the best-matching jobs from a predefined list.

## Features
- Upload your CV in PDF format
- Automatic extraction of text from your CV
- Job matching based on your CV content (simple logic, easily extendable)
- View matched jobs and their details

## Project Structure
```
app.py                  # Application entry point
requirements.txt        # Python dependencies
app/                    # Flask app package
    __init__.py         # App factory
blueprints/
    jobs.json           # List of available jobs
    cvs/                # Example CVs (PDF)
    routes/
        match.py        # Upload and matching routes
    services/
        matcher.py      # Matching logic
    static/             # Static files (JS)
    templates/          # HTML templates
```

## Setup & Installation
1. **Clone the repository:**
   ```sh
   git clone https://github.com/vidyawantstobattle/hackathon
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

## Extending the Matching Logic
The matching logic is currently a placeholder in `blueprints/services/matcher.py`. You can enhance it using NLP techniques or more advanced algorithms.

## Contributing
Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

## License
[MIT](LICENSE) (or specify your license here)

