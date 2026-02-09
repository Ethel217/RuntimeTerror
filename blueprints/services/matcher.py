# TODO: Implement actual matching logic using NLP techniques
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
import re
import pdfplumber


class CVJobMatcher:
    """A class to handle CV-to-Job matching using semantic embeddings"""
    
    @classmethod
    def create_with_best_model(cls, cv_data, job_data):
        """Create CVJobMatcher instance using the best model for the given data"""
        best_model = cls._find_best_model(cv_data, job_data)
        return cls(model_name=best_model)
    
    def __init__(self, model_name='all-distilroberta-v1', auto_select_best=False):
        """Initialize with pre-trained sentence transformer model
        
        Args:
            model_name: Specific model to use (if auto_select_best=False)
            auto_select_best: If True, will auto-select best model after data is loaded
        """
        self.auto_select_best = auto_select_best
        self.model_name = model_name
        self.model = None
        self.cv_data = []
        self.job_data = []
        self.cv_embeddings = None
        self.job_embeddings = None
        
        if not auto_select_best:
            self.model = SentenceTransformer(model_name)
    
    def extract_text_from_pdf(self, pdf_path):
        """Extract text from a PDF file using pdfplumber"""
        try:
            with pdfplumber.open(pdf_path) as pdf:
                text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                return text.strip()
        except Exception as e:
            return ""
    
    def load_cvs_from_pdfs(self, data_dir, pdf_folder="cv_pdfs"):
        """Load and process CV files from PDF directory"""
        pdf_dir = Path(data_dir) / pdf_folder
        
        if not pdf_dir.exists():
            raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")
        
        pdf_files = list(pdf_dir.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in: {pdf_dir}")
        
        self.cv_data = []
        
        for pdf_file in sorted(pdf_files):
            # Extract text from PDF
            content = self.extract_text_from_pdf(pdf_file)
            
            if not content:
                content = "No content extracted"
            
            # Clean and preprocess the text
            cleaned_content = self._clean_text(content)
            
            # Extract name from filename or content
            name = self._extract_name_from_filename_or_content(pdf_file.name, content)
            
            self.cv_data.append({
                'filename': pdf_file.name,
                'content': content,
                'cleaned_content': cleaned_content,
                'name': name
            })
        return self.cv_data
    
    def _extract_name_from_filename_or_content(self, filename, content):
        """Extract name from filename or CV content"""
        # Try to extract from filename first (e.g., "John_Doe_CV.pdf" -> "John Doe")
        name_from_file = filename.replace('.pdf', '').replace('_CV', '').replace('_cv', '').replace('_', ' ')
        if name_from_file and name_from_file.lower() not in ['cv', 'resume']:
            return name_from_file
        
        # Fall back to extracting from content
        return self._extract_name(content)
    
    def save_cvs_to_json(self, data_dir, filename="example_cvs_from_pdfs.json"):
        """Save processed CV data to JSON file for future use"""
        if not self.cv_data:
            raise ValueError("No CV data to save. Please load CVs first.")
        
        output_file = Path(data_dir) / filename
        
        # Create JSON-compatible format
        json_data = []
        for cv in self.cv_data:
            json_data.append({
                'name': cv['name'],
                'filename': cv['filename'],
                'content': cv['content'],
                'cleaned_content': cv['cleaned_content']
            })
        # return json_data
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        return output_file
    
    @staticmethod
    def _find_best_model(cv_data, job_data):
        """Find the best model for CV-job matching based on the provided data"""
        models_to_test = [
            'all-MiniLM-L6-v2',
            'all-MiniLM-L12-v2',          
            'all-mpnet-base-v2',
            'all-mpnet-base-v3',        
            'paraphrase-MiniLM-L6-v2',
            'paraphrase-MiniLM-L12-v2', 
            'all-distilroberta-v1',     
            'multi-qa-MiniLM-L6-cos-v1',
            'multi-qa-MiniLM-L12-cos-v1'   
        ]
        
        results = {}
        
        for model_name in models_to_test:
            try:
                test_model = SentenceTransformer(model_name)
                
                # Create embeddings
                cv_texts = [cv['cleaned_content'] for cv in cv_data]
                job_texts = [job['cleaned_text'] for job in job_data]
                
                cv_embeddings = test_model.encode(cv_texts, show_progress_bar=False)
                job_embeddings = test_model.encode(job_texts, show_progress_bar=False)
                
                # Calculate similarity matrix
                from sklearn.metrics.pairwise import cosine_similarity
                similarity_matrix = cosine_similarity(cv_embeddings, job_embeddings)
                
                # Score the model
                max_score = similarity_matrix.max()
                score_std = similarity_matrix.std()
                score_range = max_score - similarity_matrix.min()
                positive_ratio = (similarity_matrix > 0).sum() / similarity_matrix.size
                
                # Composite score
                composite_score = (max_score * 10 + score_std * 5 + score_range * 3 + 
                                 (1 - abs(positive_ratio - 0.25)))
                
                results[model_name] = {
                    'composite_score': composite_score,
                    'max_score': max_score
                }                
            except Exception as e:
                continue
        
        # Return best model
        best_model = max(results.items(), key=lambda x: x[1]['composite_score'])[0]
        return best_model
    
    def _ensure_model_loaded(self):
        """Ensure model is loaded, auto-selecting best if needed"""
        if self.model is None:
            if self.auto_select_best and self.cv_data and self.job_data:
                self.model_name = self._find_best_model(self.cv_data, self.job_data)
            self.model = SentenceTransformer(self.model_name)
    
    def load_cvs_from_json(self, data_dir, filename="example_cvs.json"):
        """Load and preprocess CV files from JSON"""
        cv_file = Path(data_dir) / filename
        
        with open(cv_file, 'r') as f:
            cvs = json.load(f)
        
        self.cv_data = []
        
        for i, cv in enumerate(cvs):
            # Handle different possible JSON structures
            if isinstance(cv, dict):
                # If CV is already a dictionary with structured data
                content = cv.get('content', '') or cv.get('text', '') or str(cv)
                name = cv.get('name', f"CV_{i+1}")
                filename = cv.get('filename', f"cv_{i+1}.json")
            else:
                # If CV is just a string
                content = str(cv)
                name = f"CV_{i+1}"
                filename = f"cv_{i+1}.json"
            
            # Clean and preprocess the text
            cleaned_content = self._clean_text(content)
            
            self.cv_data.append({
                'filename': filename,
                'content': content,
                'cleaned_content': cleaned_content,
                'name': self._extract_name(content) if content else name
            })
        
        return self.cv_data
    
    def load_cvs(self, data_dir, source="auto"):
        """Load and preprocess CV files (supports PDF, JSON, and text files)
        
        Args:
            data_dir: Directory containing CV data
            source: "auto" (detect automatically), "pdf", "json", or "text"
        """
        data_path = Path(data_dir)
        
        if source == "auto":
            # Auto-detect source based on available files
            pdf_dir = data_path / "cv_pdfs"
            json_file = data_path / "example_cvs.json"
            
            if pdf_dir.exists() and list(pdf_dir.glob("*.pdf")):
                return self.load_cvs_from_pdfs(data_dir)
            elif json_file.exists():
                return self.load_cvs_from_json(data_dir)
            else:
                # Fall back to text files
                return self._load_cvs_from_text(data_dir)
        
        elif source == "pdf":
            return self.load_cvs_from_pdfs(data_dir)
        elif source == "json":
            return self.load_cvs_from_json(data_dir)
        elif source == "text":
            return self._load_cvs_from_text(data_dir)
        else:
            raise ValueError("Source must be 'auto', 'pdf', 'json', or 'text'")
    
    def _load_cvs_from_text(self, data_dir):
        """Load CVs from text files (original method)"""
        cv_files = list(Path(data_dir).glob("cv_*.txt"))
        self.cv_data = []
        
        for cv_file in sorted(cv_files):
            with open(cv_file, 'r') as f:
                content = f.read()
            
            # Clean and preprocess the text
            cleaned_content = self._clean_text(content)
            
            self.cv_data.append({
                'filename': cv_file.name,
                'content': content,
                'cleaned_content': cleaned_content,
                'name': self._extract_name(content)
            })
        return self.cv_data
    
    def load_job_postings(self, data_dir):
        """Load job postings from JSON file (handles multiple formats)"""
        job_file = Path("blueprints/jobs.json")
        print(f"Loading job postings from: {job_file}")
        
        with open(job_file, 'r') as f:
            content = f.read().strip()
        
        # Try to parse as regular JSON array first
        try:
            jobs = json.loads(content)
        except json.JSONDecodeError:
            # If that fails, try to fix the format by wrapping in array brackets
            try:
                # Add array brackets around the content
                fixed_content = f"[{content}]"
                jobs = json.loads(fixed_content)
            except json.JSONDecodeError:
                # If still fails, try to parse as JSON lines (one JSON object per line)
                jobs = []
                for line in content.split('\n'):
                    line = line.strip()
                    if line:
                        try:
                            jobs.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
        
        self.job_data = []
        for job in jobs:
            # Handle different possible JSON structures
            if isinstance(job, dict):
                title = job.get('title', 'Unknown Position')
                description = job.get('description', '')
                requirements = job.get('requirements', '')
                
                # Combine title, description, and requirements for better matching
                combined_text = f"{title} {description} {requirements}"
            else:
                # If job is just a string
                combined_text = str(job)
                job = {'title': combined_text, 'description': combined_text}
            
            cleaned_text = self._clean_text(combined_text)
            
            self.job_data.append({
                **job,
                'combined_text': combined_text,
                'cleaned_text': cleaned_text
            })
        
        return self.job_data
    
    def _clean_text(self, text):
        """Clean and preprocess text for better embedding quality"""
        text = re.sub(r'\s+', ' ', text.strip()) # Remove extra whitespace
        text = re.sub(r'[^\w\s\.\,\-\+\#]', ' ', text) # Remove special characters
        text = text.lower() # Normalize case
        return text
    
    def _extract_name(self, cv_text):
        """Extract name from CV (simple heuristic - first line usually contains name)"""
        lines = cv_text.strip().split('\n')
        # First non-empty line is usually the name
        for line in lines:
            line = line.strip()
            if line and not line.lower().startswith(('experience', 'education', 'skills')):
                return line
        return "Unknown"
    
    def create_embeddings(self):
        """Create embeddings for both CVs and job postings"""
        if not self.cv_data or not self.job_data:
            raise ValueError("Please load CVs and job postings first!")
        
        # Ensure model is loaded (auto-select if needed)
        self._ensure_model_loaded()
        
        # Creating CV embeddings
        cv_texts = [cv['cleaned_content'] for cv in self.cv_data]
        self.cv_embeddings = self.model.encode(cv_texts)
        
        # Creating job posting embeddings
        job_texts = [job['cleaned_text'] for job in self.job_data]
        self.job_embeddings = self.model.encode(job_texts)
        
        return self.cv_embeddings, self.job_embeddings
    
    def process_single_pdf(self, pdf_path, top_k=3):
        """Process a single PDF file and generate job recommendations
        
        Args:
            pdf_path (str): Path to the PDF file to process
            top_k (int): Number of top job recommendations
            
        Returns:
            dict: Recommendations for the single CV
        """
        if not self.job_data:
            raise ValueError("Please load job postings first using load_job_postings()")
        
        # Extract and process the single PDF
        pdf_path = Path(pdf_path)
        content = self.extract_text_from_pdf(pdf_path)
        
        if not content:
            content = "No content extracted"
        
        # Clean and preprocess
        cleaned_content = self._clean_text(content)
        name = self._extract_name_from_filename_or_content(pdf_path.name, content)
        
        single_cv = {
            'filename': pdf_path.name,
            'content': content,
            'cleaned_content': cleaned_content,
            'name': name
        }
        
        # Ensure model is loaded
        self._ensure_model_loaded()
        
        # Create embedding for this CV only
        cv_embedding = self.model.encode([cleaned_content])
        
        # Use existing job embeddings or create them
        if self.job_embeddings is None:
            job_texts = [job['cleaned_text'] for job in self.job_data]
            self.job_embeddings = self.model.encode(job_texts)
        
        # Calculate similarity
        similarity_scores = cosine_similarity(cv_embedding, self.job_embeddings)[0]
        
        # Get top K job indices
        top_job_indices = np.argsort(similarity_scores)[::-1][:top_k]
        
        # Extract job IDs and similarity scores
        top_jobs_with_scores = []
        for job_idx in top_job_indices:
            job_id = self.job_data[job_idx]['id']
            similarity_score = similarity_scores[job_idx]
            similarity_percentage = round(float(similarity_score * 100), 2)
            
            top_jobs_with_scores.append({
                'job_id': job_id,
                'similarity_percentage': similarity_percentage
            })
        
        recommendation = {
            'cv_filename': pdf_path.name,
            'cv_name': name,
            'top_3_recommendations': top_jobs_with_scores
        }
        
        return recommendation


class CVJobMatchingService:
    """
    Service class for efficient background PDF processing.
    Initialize once, process multiple PDFs without reloading job data.
    Perfect for web applications with multiple uploads.
    """
    
    def __init__(self, data_dir="./data", auto_select_best=False):
        """Initialize the matching service with job data loaded"""
        self.matcher = CVJobMatcher(auto_select_best=auto_select_best)
        self.data_dir = data_dir
        self.job_data_loaded = False
        self.load_job_data()
    
    def load_job_data(self):
        """Load job postings data once during initialization"""
        try:
            self.job_data = self.matcher.load_job_postings(self.data_dir)
            self.job_data_loaded = True
        except Exception as e:
            self.job_data_loaded = False
            self.load_error = str(e)
    
    def process_pdf(self, pdf_path, top_k=3):
        """
        Process a single uploaded PDF file
        
        Args:
            pdf_path (str): Path to uploaded PDF
            top_k (int): Number of recommendations
            
        Returns:
            dict: Processing results
        """
        if not self.job_data_loaded:
            return {
                'success': False,
                'error': f'Job data not loaded: {getattr(self, "load_error", "Unknown error")}',
                'error_type': 'service_not_ready'
            }
        
        try:
            recommendation = self.matcher.process_single_pdf(pdf_path, top_k=top_k)
            
            return {
                'success': True,
                'cv_name': recommendation['cv_name'],
                'cv_filename': recommendation['cv_filename'], 
                'recommendations': recommendation['top_3_recommendations'],
                'model_used': self.matcher.model_name,
                'total_jobs_searched': len(self.job_data)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'error_type': 'processing_error'
            }


def recommend_jobs(matcher, top_k=3):
    """Recommend top K jobs for each CV based on semantic similarity"""
    if matcher.cv_embeddings is None or matcher.job_embeddings is None:
        raise ValueError("Please create embeddings first!")
    
    # Calculate cosine similarity between all CVs and all jobs
    similarity_matrix = cosine_similarity(matcher.cv_embeddings, matcher.job_embeddings)
    
    recommendations = []
    
    for i, cv in enumerate(matcher.cv_data):
        # Get similarity scores for this CV against all jobs
        cv_similarities = similarity_matrix[i]
        
        # Get top K job indices
        top_job_indices = np.argsort(cv_similarities)[::-1][:top_k]
        
        # Extract job IDs and similarity scores for top matches
        top_jobs_with_scores = []
        for job_idx in top_job_indices:
            job_id = matcher.job_data[job_idx]['id']
            similarity_score = cv_similarities[job_idx]
            similarity_percentage = round(float(similarity_score * 100), 2)
            
            top_jobs_with_scores.append({
                'job_id': job_id,
                'similarity_percentage': similarity_percentage
            })
        
        cv_recommendations = {'cv_filename': cv['filename'], 'top_3_recommendations': top_jobs_with_scores}
        recommendations.append(cv_recommendations)
    
    return recommendations, similarity_matrix


def run_cv_job_matching_pipeline(data_dir="./data", top_k=3, auto_select_best=False, save_processed_cvs=True):
    """
    Complete CV-to-Job matching pipeline that processes PDFs and generates recommendations
    
    Args:
        data_dir (str): Directory containing CV PDFs and job postings
        top_k (int): Number of top job recommendations per CV
        auto_select_best (bool): Whether to auto-select the best embedding model
        save_processed_cvs (bool): Whether to save processed CV data to JSON
    
    Returns:
        dict: Pipeline results with recommendations and metadata
    """    
    # Convert to Path object
    data_path = Path(data_dir)
    
    # Step 1: Initialize matcher with auto model selection
    matcher = CVJobMatcher(auto_select_best=auto_select_best)
    
    # Step 2: Load CV data from PDFs
    try:
        cv_data = matcher.load_cvs(data_path)
        for cv in cv_data:
            pass
    except Exception as e:
        return None
    
    # Step 3: Load job postings
    try:
        job_data = matcher.load_job_postings(data_path)
    except Exception as e:
        return None
    
    # Step 4: Create embeddings (with auto model selection)
    try:
        cv_embeddings, job_embeddings = matcher.create_embeddings()
    except Exception as e:
        return None
    
    # Step 5: Generate recommendations
    try:
        recommendations, similarity_matrix = recommend_jobs(matcher, top_k=top_k)
    except Exception as e:
        return None
    
    # Step 6: Save processed CVs to JSON (optional)
    if save_processed_cvs:
        try:
            cv_json_file = matcher.save_cvs_to_json(data_path, "example_cvs_from_pdfs.json")
        except Exception as e:
            pass
            
    # Step 7: Save recommendations to JSON
    try:
        results_file = data_path / "recommendations.json"
        with open(results_file, 'w') as f:
            json.dump(recommendations, f, indent=2)
    except Exception as e:
        return None
    
    # Step 8: Display results
    for rec in recommendations:
        cv_name = rec['cv_filename']
        matches = [f"{job['job_id']} ({job['similarity_percentage']}%)" for job in rec['top_3_recommendations']]
        
    # Return pipeline results
    pipeline_results = {
        'status': 'success',
        'cvs_processed': len(cv_data),
        'jobs_loaded': len(job_data),
        'model_used': matcher.model_name if matcher.model else 'Unknown',
        'recommendations': recommendations,
        'similarity_matrix': similarity_matrix,
        'output_file': str(results_file)
    }
    return pipeline_results


def process_uploaded_pdf(pdf_path, data_dir="./data", top_k=3, auto_select_best=False):
    print(f"Processing uploaded PDF: {pdf_path}")
    """
    Function to process an uploaded PDF against job postings.
    
    Args:
        pdf_path (str): Path to the uploaded PDF file
        data_dir (str): Directory containing job postings data
        top_k (int): Number of top job recommendations to return
        auto_select_best (bool): Whether to auto-select best embedding model
    
    Returns:
        dict: {
            'success': bool,
            'cv_name': str,
            'cv_filename': str,
            'recommendations': [{'job_id': str, 'similarity_percentage': float}],
            'model_used': str,
            'error': str (only if success=False)
        }
    """
    try:
        # Initialize matcher
        matcher = CVJobMatcher(auto_select_best=auto_select_best)
        
        # Load job postings
        job_data = matcher.load_job_postings(data_dir)
        
        # Process the uploaded PDF
        recommendation = matcher.process_single_pdf(pdf_path, top_k=top_k)
        
        return {
            'success': True,
            'cv_name': recommendation['cv_name'],
            'cv_filename': recommendation['cv_filename'],
            'recommendations': recommendation['top_3_recommendations'],
            'model_used': matcher.model_name,
            'total_jobs_searched': len(job_data)
        }
        
    except FileNotFoundError as e:
        return {
            'success': False,
            'error': f'File not found: {str(e)}',
            'error_type': 'file_not_found'
        }
    except Exception as e:
        return {
            'success': False,
            'error': f'Processing error: {str(e)}',
            'error_type': 'processing_error'
        }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # If a PDF path is provided, process single PDF
        pdf_path = sys.argv[1]
        result = process_uploaded_pdf(pdf_path, data_dir="./data")
        if result['success']:
            matches = [f"{job['job_id']} ({job['similarity_percentage']}%)" for job in result['recommendations']]
    else:
        # Run the complete pipeline with default settings
        result = run_cv_job_matching_pipeline(data_dir="./data")
