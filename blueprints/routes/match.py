from flask import Blueprint, render_template, request, jsonify, flash, redirect, url_for
import os
from werkzeug.utils import secure_filename
import PyPDF2

match_bp = Blueprint("match", __name__)

# Configure upload settings
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf'}

# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_pdf(pdf_path):
    """Extract text content from PDF file"""
    try:
        text = ""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    except Exception as e:
        return f"Error reading PDF: {str(e)}"

def match_jobs(resume_text):
    """Mock job matching logic - replace with actual matching"""
    # Sample jobs for demonstration
    jobs = [
        {
            "title": "Software Engineer",
            "company": "Tech Corp",
            "location": "San Francisco, CA",
            "match_score": 85,
            "description": "Build scalable web applications using modern technologies."
        },
        {
            "title": "Frontend Developer",
            "company": "StartupXYZ",
            "location": "New York, NY",
            "match_score": 78,
            "description": "Create amazing user interfaces with React and TypeScript."
        },
        {
            "title": "Data Scientist",
            "company": "Data Inc",
            "location": "Remote",
            "match_score": 72,
            "description": "Analyze large datasets to drive business insights."
        }
    ]
    return jobs

@match_bp.get("/match")
def match():
    return render_template("upload.html")

@match_bp.post("/upload")
def upload_file():
    if 'pdf' not in request.files:
        return jsonify({'success': False, 'message': 'No file selected'}), 400
    
    file = request.files['pdf']
    
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # Pass the PDF file path to the matcher service and get JSON response
        from blueprints.services.matcher import process_uploaded_pdf
        result = process_uploaded_pdf(filepath, data_dir="../", top_k=3)
        print(f"Matcher result: {result}")

        # Load jobs.json
        import json
        with open("blueprints/jobs.json", "r") as f:
            all_jobs = json.load(f)

        # Filter jobs based on recommendations
        filtered_jobs = []
        if result.get('success'):
            for rec in result.get('recommendations', []):
                job = next((j for j in all_jobs if j.get("id") == rec["job_id"]), None)
                if job:
                    job = job.copy()
                    job["match_score"] = rec["similarity_percentage"]
                    filtered_jobs.append(job)

        return render_template("result.html", jobs=filtered_jobs)
    else:
        return jsonify({
            'success': False,
            'message': 'Invalid file type. Please upload a PDF file.'
        }), 400

@match_bp.get("/result")
def result():
    import json
    with open("blueprints/jobs.json", "r") as f:
        all_jobs = json.load(f)
    # Hardcoded recommendations
    recommendations = [
        {'job_id': 'REQ-10108072', 'similarity_percentage': 70},
        {'job_id': 'REQ-10108069', 'similarity_percentage': 65},
        {'job_id': 'REQ-10106393', 'similarity_percentage': 49}
    ]
    filtered_jobs = []
    for rec in recommendations:
        job = next((j for j in all_jobs if j.get("id") == rec["job_id"]), None)
        if job:
            job = job.copy()
            job["match_score"] = rec["similarity_percentage"]
            filtered_jobs.append(job)
    return render_template("result.html", jobs=filtered_jobs)