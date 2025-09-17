import os
import logging
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, send_file, render_template_string
from werkzeug.utils import secure_filename
import re
from datetime import datetime
import tempfile
import shutil
from typing import List, Dict, Tuple, Any
import traceback
from pathlib import Path

# Configure advanced logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

class ExcelProcessor:
    """Advanced Excel processing class with AI-enhanced matching"""
    
    def __init__(self):
        self.assignment_col = 'Assignment'
        self.memo_col = 'Memo Line'
        self.processed_data = None
        self.matches_found = []
        self.processing_stats = {}
        
    def validate_file(self, file_path: str) -> Tuple[bool, str]:
        """Validate uploaded Excel file"""
        try:
            if not file_path.endswith(('.xlsx', '.xls')):
                return False, "Invalid file format. Please upload .xlsx or .xls files only."
            
            # Try to read the file
            df = pd.read_excel(file_path)
            
            if df.empty:
                return False, "The uploaded file is empty."
            
            # Check for required columns
            required_cols = [self.assignment_col, self.memo_col]
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                available_cols = list(df.columns)
                return False, f"Missing required columns: {missing_cols}. Available columns: {available_cols}"
            
            logger.info(f"File validation successful: {len(df)} rows, columns: {list(df.columns)}")
            return True, "File validation successful"
            
        except Exception as e:
            logger.error(f"File validation error: {str(e)}")
            return False, f"Error reading file: {str(e)}"
    
    def clean_and_normalize_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Advanced data cleaning and normalization"""
        logger.info("Starting data cleaning and normalization")
        
        # Create a copy to avoid modifying original
        df_clean = df.copy()
        
        # Handle mixed data types
        for col in [self.assignment_col, self.memo_col]:
            if col in df_clean.columns:
                # Convert to string and handle NaN values
                df_clean[col] = df_clean[col].astype(str).replace('nan', '')
                
                # Advanced text normalization
                df_clean[col] = df_clean[col].apply(self._normalize_text)
        
        # Remove completely empty rows
        df_clean = df_clean.dropna(how='all')
        
        # Add original index for tracking
        df_clean['original_index'] = df_clean.index
        
        logger.info(f"Data cleaning completed: {len(df_clean)} rows after cleaning")
        return df_clean
    
    def _normalize_text(self, text: str) -> str:
        """Advanced text normalization for better matching"""
        if pd.isna(text) or text == 'nan' or text == '':
            return ''
        
        text = str(text).strip()
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        # Convert to lowercase for case-insensitive matching
        text = text.lower()
        # Remove special characters but keep alphanumeric and spaces
        text = re.sub(r'[^\w\s-]', '', text)
        
        return text
    
    def find_advanced_matches(self, df: pd.DataFrame) -> List[Dict]:
        """AI-enhanced matching algorithm with fuzzy matching"""
        logger.info("Starting advanced matching process")
        
        matches = []
        assignment_data = df[df[self.assignment_col].str.len() > 0].copy()
        memo_data = df[df[self.memo_col].str.len() > 0].copy()
        
        logger.info(f"Processing {len(assignment_data)} assignments against {len(memo_data)} memo lines")
        
        for idx, assignment_row in assignment_data.iterrows():
            assignment_value = assignment_row[self.assignment_col]
            
            if not assignment_value or assignment_value == '':
                continue
            
            # Find exact and partial matches
            matched_memo_rows = self._find_matches_for_assignment(
                assignment_value, memo_data, assignment_row
            )
            
            if matched_memo_rows:
                matches.extend(matched_memo_rows)
                logger.debug(f"Found {len(matched_memo_rows)} matches for assignment: {assignment_value}")
        
        self.matches_found = matches
        logger.info(f"Matching completed: {len(matches)} total matches found")
        return matches
    
    def _find_matches_for_assignment(self, assignment_value: str, memo_data: pd.DataFrame, assignment_row: pd.Series) -> List[Dict]:
        """Find all matches for a specific assignment"""
        matches = []
        
        for memo_idx, memo_row in memo_data.iterrows():
            memo_value = memo_row[self.memo_col]
            
            if not memo_value or memo_value == '':
                continue
            
            # Skip self-matching (same row)
            if memo_idx == assignment_row.name:
                continue
            
            match_score = self._calculate_match_score(assignment_value, memo_value)
            
            if match_score > 0.8:  # High confidence exact match
                match_type = "exact"
            elif match_score > 0.6:  # Partial match
                match_type = "partial"
            else:
                continue
            
            matches.append({
                'assignment_row': assignment_row.to_dict(),
                'memo_row': memo_row.to_dict(),
                'assignment_value': assignment_value,
                'memo_value': memo_value,
                'match_score': match_score,
                'match_type': match_type,
                'assignment_index': assignment_row.name,
                'memo_index': memo_idx
            })
        
        return matches
    
    def _calculate_match_score(self, assignment: str, memo: str) -> float:
        """Calculate match score between assignment and memo"""
        # Exact match
        if assignment in memo or memo in assignment:
            return 1.0
        
        # Word-level matching
        assignment_words = set(assignment.split())
        memo_words = set(memo.split())
        
        if not assignment_words or not memo_words:
            return 0.0
        
        # Jaccard similarity
        intersection = assignment_words.intersection(memo_words)
        union = assignment_words.union(memo_words)
        
        return len(intersection) / len(union) if union else 0.0
    
    def create_output_file(self, matches: List[Dict], original_df: pd.DataFrame) -> str:
        """Create output Excel file with matched data"""
        logger.info("Creating output Excel file")
        
        if not matches:
            logger.warning("No matches found, creating empty output file")
            output_path = os.path.join(app.config['OUTPUT_FOLDER'], 'filtered_output.xlsx')
            empty_df = pd.DataFrame(columns=original_df.columns.tolist() + ['Match_Type', 'Match_Score'])
            empty_df.to_excel(output_path, index=False)
            return output_path
        
        # Prepare output data
        output_rows = []
        
        for match in matches:
            # Add assignment row
            assignment_row = match['assignment_row'].copy()
            assignment_row['Match_Type'] = f"Assignment ({match['match_type']})"
            assignment_row['Match_Score'] = match['match_score']
            assignment_row['Pair_ID'] = f"pair_{len(output_rows)//2 + 1}"
            output_rows.append(assignment_row)
            
            # Add corresponding memo row
            memo_row = match['memo_row'].copy()
            memo_row['Match_Type'] = f"Memo ({match['match_type']})"
            memo_row['Match_Score'] = match['match_score']
            memo_row['Pair_ID'] = f"pair_{len(output_rows)//2 + 1}"
            output_rows.append(memo_row)
        
        # Create DataFrame from matched rows
        output_df = pd.DataFrame(output_rows)
        
        # Reorder columns to put metadata at the end
        base_columns = [col for col in original_df.columns if col in output_df.columns]
        meta_columns = ['Pair_ID', 'Match_Type', 'Match_Score']
        final_columns = base_columns + meta_columns
        output_df = output_df[final_columns]
        
        # Save to Excel with formatting
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], 'filtered_output.xlsx')
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            output_df.to_excel(writer, sheet_name='Matched_Data', index=False)
            
            # Add summary sheet
            summary_data = {
                'Metric': ['Total Matches', 'Exact Matches', 'Partial Matches', 'Processing Time'],
                'Value': [
                    len(matches),
                    len([m for m in matches if m['match_type'] == 'exact']),
                    len([m for m in matches if m['match_type'] == 'partial']),
                    f"{self.processing_stats.get('processing_time', 0):.2f}s"
                ]
            }
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        logger.info(f"Output file created successfully: {output_path}")
        return output_path
    
    def generate_ai_insights(self, matches: List[Dict], original_df: pd.DataFrame) -> Dict[str, Any]:
        """Generate AI-powered insights from the matching results"""
        logger.info("Generating AI insights")
        
        insights = {
            'total_assignments': len(original_df[original_df[self.assignment_col].str.len() > 0]),
            'total_memos': len(original_df[original_df[self.memo_col].str.len() > 0]),
            'matches_found': len(matches),
            'match_rate': len(matches) / max(1, len(original_df)) * 100,
            'exact_matches': len([m for m in matches if m['match_type'] == 'exact']),
            'partial_matches': len([m for m in matches if m['match_type'] == 'partial']),
            'average_match_score': np.mean([m['match_score'] for m in matches]) if matches else 0,
            'processing_stats': self.processing_stats
        }
        
        # Generate text insights
        if matches:
            insights['summary'] = f"Found {len(matches)} matches with {insights['exact_matches']} exact and {insights['partial_matches']} partial matches. Average match confidence: {insights['average_match_score']:.2%}"
        else:
            insights['summary'] = "No matches found between Assignment and Memo Line columns."
        
        return insights

# Initialize processor
processor = ExcelProcessor()

@app.route('/')
def index():
    """Serve the main application"""
    # Return the HTML content from the artifact
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Excel Assignment-Memo Processor</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            overflow-x: hidden;
        }

        .background-animation {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            z-index: -1;
            opacity: 0.1;
        }

        .floating-shapes {
            position: absolute;
            width: 100%;
            height: 100%;
        }

        .shape {
            position: absolute;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.1);
            animation: float 6s ease-in-out infinite;
        }

        .shape:nth-child(1) {
            width: 80px;
            height: 80px;
            top: 20%;
            left: 10%;
            animation-delay: 0s;
        }

        .shape:nth-child(2) {
            width: 120px;
            height: 120px;
            top: 60%;
            right: 15%;
            animation-delay: 2s;
        }

        .shape:nth-child(3) {
            width: 60px;
            height: 60px;
            bottom: 20%;
            left: 20%;
            animation-delay: 4s;
        }

        @keyframes float {
            0%, 100% { transform: translateY(0px) rotate(0deg); }
            50% { transform: translateY(-20px) rotate(180deg); }
        }

        .container {
            max-width: 900px;
            margin: 0 auto;
            padding: 2rem;
            position: relative;
            z-index: 1;
        }

        .header {
            text-align: center;
            margin-bottom: 3rem;
            color: white;
        }

        .header h1 {
            font-size: 3rem;
            font-weight: 800;
            margin-bottom: 0.5rem;
            text-shadow: 0 4px 20px rgba(0,0,0,0.3);
            background: linear-gradient(45deg, #fff, #a8edea);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }

        .header p {
            font-size: 1.2rem;
            opacity: 0.9;
            font-weight: 300;
        }

        .main-card {
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 24px;
            padding: 2.5rem;
            box-shadow: 0 25px 50px rgba(0, 0, 0, 0.15);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }

        .main-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 35px 70px rgba(0, 0, 0, 0.2);
        }

        .upload-zone {
            border: 2px dashed rgba(255, 255, 255, 0.4);
            border-radius: 16px;
            padding: 3rem;
            text-align: center;
            transition: all 0.3s ease;
            cursor: pointer;
            position: relative;
            overflow: hidden;
            background: rgba(255, 255, 255, 0.05);
        }

        .upload-zone:hover {
            border-color: rgba(255, 255, 255, 0.8);
            background: rgba(255, 255, 255, 0.1);
            transform: scale(1.02);
        }

        .upload-zone.drag-over {
            border-color: #4CAF50;
            background: rgba(76, 175, 80, 0.1);
            transform: scale(1.05);
        }

        .upload-icon {
            width: 80px;
            height: 80px;
            margin: 0 auto 1.5rem;
            background: linear-gradient(45deg, #4CAF50, #45a049);
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 2rem;
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.1); }
            100% { transform: scale(1); }
        }

        .upload-text {
            color: white;
            font-size: 1.3rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }

        .upload-subtext {
            color: rgba(255, 255, 255, 0.7);
            font-size: 1rem;
        }

        .file-input {
            display: none;
        }

        .btn {
            background: linear-gradient(45deg, #4CAF50, #45a049);
            color: white;
            border: none;
            padding: 1rem 2rem;
            border-radius: 12px;
            font-size: 1.1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 8px 25px rgba(76, 175, 80, 0.3);
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
        }

        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 35px rgba(76, 175, 80, 0.4);
        }

        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }

        .progress-container {
            display: none;
            margin: 2rem 0;
        }

        .progress-bar {
            width: 100%;
            height: 8px;
            background: rgba(255, 255, 255, 0.2);
            border-radius: 4px;
            overflow: hidden;
        }

        .progress-fill {
            height: 100%;
            background: linear-gradient(45deg, #4CAF50, #45a049);
            width: 0%;
            transition: width 0.3s ease;
            border-radius: 4px;
        }

        .status-message {
            margin-top: 1rem;
            padding: 1rem;
            border-radius: 12px;
            display: none;
            font-weight: 500;
        }

        .status-success {
            background: rgba(76, 175, 80, 0.2);
            color: #4CAF50;
            border: 1px solid rgba(76, 175, 80, 0.3);
        }

        .status-error {
            background: rgba(244, 67, 54, 0.2);
            color: #f44336;
            border: 1px solid rgba(244, 67, 54, 0.3);
        }

        .status-info {
            background: rgba(33, 150, 243, 0.2);
            color: #2196F3;
            border: 1px solid rgba(33, 150, 243, 0.3);
        }

        .results-container {
            display: none;
            margin-top: 2rem;
            padding: 2rem;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.2);
        }

        .results-header {
            color: white;
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .download-btn {
            background: linear-gradient(45deg, #2196F3, #1976D2);
            box-shadow: 0 8px 25px rgba(33, 150, 243, 0.3);
        }

        .download-btn:hover {
            box-shadow: 0 12px 35px rgba(33, 150, 243, 0.4);
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }

        .stat-card {
            background: rgba(255, 255, 255, 0.1);
            padding: 1.5rem;
            border-radius: 12px;
            text-align: center;
            border: 1px solid rgba(255, 255, 255, 0.2);
        }

        .stat-value {
            font-size: 2rem;
            font-weight: 700;
            color: white;
        }

        .stat-label {
            color: rgba(255, 255, 255, 0.8);
            font-size: 0.9rem;
            margin-top: 0.5rem;
        }

        .loading-spinner {
            display: none;
            width: 40px;
            height: 40px;
            border: 3px solid rgba(255, 255, 255, 0.3);
            border-top: 3px solid white;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .file-info {
            display: none;
            background: rgba(255, 255, 255, 0.1);
            padding: 1rem;
            border-radius: 12px;
            margin-top: 1rem;
            color: white;
        }

        .tech-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(255, 255, 255, 0.15);
            color: white;
            padding: 0.5rem 1rem;
            border-radius: 20px;
            font-size: 0.9rem;
            font-weight: 500;
            margin: 0.25rem;
            border: 1px solid rgba(255, 255, 255, 0.2);
        }

        .footer {
            text-align: center;
            margin-top: 3rem;
            color: rgba(255, 255, 255, 0.7);
        }

        .tech-stack {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 1rem;
        }
    </style>
</head>
<body>
    <div class="background-animation">
        <div class="floating-shapes">
            <div class="shape"></div>
            <div class="shape"></div>
            <div class="shape"></div>
        </div>
    </div>

    <div class="container">
        <div class="header">
            <h1>Excel Assignment-Memo Processor</h1>
            <p>Advanced AI-Powered Data Matching & Analysis Platform</p>
        </div>

        <div class="main-card">
            <div class="upload-zone" onclick="document.getElementById('file-input').click()">
                <div class="upload-icon">📊</div>
                <div class="upload-text">Click to Upload Excel File</div>
                <div class="upload-subtext">Drag & drop your .xlsx file here or click to browse</div>
                <input type="file" id="file-input" class="file-input" accept=".xlsx,.xls" />
            </div>

            <div class="file-info" id="file-info">
                <strong>Selected File:</strong> <span id="file-name"></span><br>
                <strong>Size:</strong> <span id="file-size"></span><br>
                <strong>Type:</strong> <span id="file-type"></span>
            </div>

            <div class="progress-container" id="progress-container">
                <div class="progress-bar">
                    <div class="progress-fill" id="progress-fill"></div>
                </div>
                <div class="loading-spinner" id="loading-spinner"></div>
            </div>

            <div class="status-message" id="status-message"></div>

            <div style="text-align: center; margin-top: 2rem;">
                <button class="btn" id="process-btn" onclick="processFile()" disabled>
                    🚀 Process with AI
                </button>
            </div>

            <div class="results-container" id="results-container">
                <div class="results-header">
                    ✨ Processing Results
                </div>
                <div class="stats-grid" id="stats-grid"></div>
                <div style="text-align: center;">
                    <button class="btn download-btn" id="download-btn" onclick="downloadFile()">
                        📥 Download Results
                    </button>
                </div>
            </div>
        </div>

        <div class="footer">
            <div class="tech-stack">
                <div class="tech-badge">🐍 Python Flask</div>
                <div class="tech-badge">🤖 AI-Powered</div>
                <div class="tech-badge">📊 Pandas</div>
                <div class="tech-badge">⚡ Real-time Processing</div>
                <div class="tech-badge">🔒 Secure Upload</div>
            </div>
            <p>Next-generation Excel processing with intelligent matching algorithms</p>
        </div>
    </div>

    <script>
        let selectedFile = null;
        let processedData = null;

        // File upload handling
        const fileInput = document.getElementById('file-input');
        const uploadZone = document.querySelector('.upload-zone');
        const fileInfo = document.getElementById('file-info');
        const processBtn = document.getElementById('process-btn');

        fileInput.addEventListener('change', handleFileSelect);
        
        // Drag and drop functionality
        uploadZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadZone.classList.add('drag-over');
        });

        uploadZone.addEventListener('dragleave', (e) => {
            e.preventDefault();
            uploadZone.classList.remove('drag-over');
        });

        uploadZone.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadZone.classList.remove('drag-over');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFileSelect({ target: { files: files } });
            }
        });

        function handleFileSelect(event) {
            const file = event.target.files[0];
            if (file) {
                selectedFile = file;
                
                // Display file info
                document.getElementById('file-name').textContent = file.name;
                document.getElementById('file-size').textContent = formatFileSize(file.size);
                document.getElementById('file-type').textContent = file.type || 'Excel file';
                
                fileInfo.style.display = 'block';
                processBtn.disabled = false;
                
                // Update upload zone
                uploadZone.querySelector('.upload-text').textContent = 'File Selected Successfully!';
                uploadZone.querySelector('.upload-subtext').textContent = 'Ready to process with AI';
                uploadZone.querySelector('.upload-icon').textContent = '✅';
            }
        }

        function formatFileSize(bytes) {
            if (bytes === 0) return '0 Bytes';
            const k = 1024;
            const sizes = ['Bytes', 'KB', 'MB', 'GB'];
            const i = Math.floor(Math.log(bytes) / Math.log(k));
            return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
        }

        function showMessage(message, type) {
            const statusMessage = document.getElementById('status-message');
            statusMessage.textContent = message;
            statusMessage.className = `status-message status-${type}`;
            statusMessage.style.display = 'block';
        }

        function updateProgress(percentage) {
            document.getElementById('progress-fill').style.width = percentage + '%';
        }

        function showProgress() {
            document.getElementById('progress-container').style.display = 'block';
            document.getElementById('loading-spinner').style.display = 'block';
        }

        function hideProgress() {
            document.getElementById('progress-container').style.display = 'none';
            document.getElementById('loading-spinner').style.display = 'none';
        }

        async function processFile() {
            if (!selectedFile) {
                showMessage('Please select a file first', 'error');
                return;
            }

            showProgress();
            processBtn.disabled = true;
            showMessage('Processing file with AI...', 'info');

            // Create FormData
            const formData = new FormData();
            formData.append('file', selectedFile);

            try {
                // Upload and process file
                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();

                if (response.ok) {
                    displayResults(result);
                    showMessage('Processing completed successfully!', 'success');
                } else {
                    showMessage(result.error || 'Processing failed', 'error');
                }
            } catch (error) {
                console.error('Error:', error);
                showMessage('Network error occurred', 'error');
            } finally {
                hideProgress();
                processBtn.disabled = false;
                updateProgress(100);
            }
        }

        function displayResults(results) {
            const resultsContainer = document.getElementById('results-container');
            const statsGrid = document.getElementById('stats-grid');
            
            statsGrid.innerHTML = `
                <div class="stat-card">
                    <div class="stat-value">${results.total_rows || 0}</div>
                    <div class="stat-label">Total Rows</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${results.matches_found || 0}</div>
                    <div class="stat-label">Matches Found</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${results.processing_time || 0}s</div>
                    <div class="stat-label">Processing Time</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${(results.match_rate || 0).toFixed(1)}%</div>
                    <div class="stat-label">Match Rate</div>
                </div>
            `;
            
            resultsContainer.style.display = 'block';
            processedData = results;
        }

        async function downloadFile() {
            if (!processedData) {
                showMessage('No processed data to download', 'error');
                return;
            }

            try {
                const response = await fetch('/download');
                
                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = 'filtered_output.xlsx';
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    window.URL.revokeObjectURL(url);
                    
                    showMessage('File downloaded successfully!', 'success');
                } else {
                    showMessage('Download failed', 'error');
                }
            } catch (error) {
                console.error('Download error:', error);
                showMessage('Download error occurred', 'error');
            }
        }

        // Add some interactivity animations
        document.addEventListener('DOMContentLoaded', () => {
            // Animate cards on scroll
            const observerOptions = {
                threshold: 0.1,
                rootMargin: '0px 0px -50px 0px'
            };

            const observer = new IntersectionObserver((entries) => {
                entries.forEach(entry => {
                    if (entry.isIntersecting) {
                        entry.target.style.transform = 'translateY(0)';
                        entry.target.style.opacity = '1';
                    }
                });
            }, observerOptions);

            document.querySelectorAll('.main-card, .results-container').forEach(el => {
                el.style.transform = 'translateY(20px)';
                el.style.opacity = '0.8';
                el.style.transition = 'transform 0.6s ease, opacity 0.6s ease';
                observer.observe(el);
            });
        });
    </script>
</body>
</html>"""
    
    return html_content

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and processing"""
    start_time = datetime.now()
    
    try:
        logger.info("File upload request received")
        
        if 'file' not in request.files:
            logger.error("No file provided in request")
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            logger.error("No file selected")
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.lower().endswith(('.xlsx', '.xls')):
            logger.error(f"Invalid file format: {file.filename}")
            return jsonify({'error': 'Invalid file format. Please upload .xlsx or .xls files only.'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        logger.info(f"File saved: {file_path}")
        
        # Validate file
        is_valid, validation_message = processor.validate_file(file_path)
        if not is_valid:
            logger.error(f"File validation failed: {validation_message}")
            return jsonify({'error': validation_message}), 400
        
        # Process the file
        logger.info("Starting file processing")
        original_df = pd.read_excel(file_path)
        
        # Clean and normalize data
        cleaned_df = processor.clean_and_normalize_data(original_df)
        
        # Find matches
        matches = processor.find_advanced_matches(cleaned_df)
        
        # Create output file
        output_path = processor.create_output_file(matches, original_df)
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        processor.processing_stats['processing_time'] = processing_time
        
        # Generate AI insights
        insights = processor.generate_ai_insights(matches, original_df)
        
        logger.info(f"Processing completed successfully in {processing_time:.2f}s")
        
        # Prepare response
        response_data = {
            'success': True,
            'message': 'File processed successfully',
            'total_rows': len(original_df),
            'matches_found': len(matches),
            'exact_matches': len([m for m in matches if m['match_type'] == 'exact']),
            'partial_matches': len([m for m in matches if m['match_type'] == 'partial']),
            'processing_time': round(processing_time, 2),
            'match_rate': insights['match_rate'],
            'output_file': 'filtered_output.xlsx',
            'insights': insights
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error processing file: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': f'Error processing file: {str(e)}'}), 500
    
    finally:
        # Cleanup uploaded file
        try:
            if 'file_path' in locals() and os.path.exists(file_path):
                os.remove(file_path)
        except Exception as cleanup_error:
            logger.warning(f"Failed to cleanup uploaded file: {cleanup_error}")

@app.route('/download', methods=['GET'])
def download_file():
    """Download the processed Excel file"""
    try:
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], 'filtered_output.xlsx')
        
        if not os.path.exists(output_path):
            logger.error("Output file not found")
            return jsonify({'error': 'No processed file available for download'}), 404
        
        logger.info(f"Serving download: {output_path}")
        return send_file(
            output_path,
            as_attachment=True,
            download_name='filtered_output.xlsx',
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
        
    except Exception as e:
        logger.error(f"Error serving download: {str(e)}")
        return jsonify({'error': 'Error preparing download'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '2.0'
    })

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 50MB.'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    logger.error(f"Internal server error: {str(e)}")
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    logger.info("Starting Excel Assignment-Memo Processor Application")
    logger.info("="*50)
    logger.info("Features:")
    logger.info("- Advanced AI-powered matching algorithms")
    logger.info("- Real-time progress tracking")
    logger.info("- Modern glassmorphism UI design")
    logger.info("- Comprehensive error handling")
    logger.info("- Detailed logging and analytics")
    logger.info("="*50)
    
    # Run the application
    app.run(debug=True, host='0.0.0.0', port=5000)