"""Short-answer question generator: Flask web app.

The original 2024 final year project app, with these 2026 changes:
- The secret key and email settings come from environment variables instead of the code.
- It loads the retrained model (Jsaniole/t5-base-squad-question-generation) by default.
  The 2024 version used Joycet/t5-small. Set MODEL_ID to use a different model.
- The prompt prefix matches the one used in training ("generate question: ").
- Duplicate questions are removed, long questions wrap in the PDF, and only
  .docx, .pdf and .pptx uploads are accepted (the libraries can't read .doc or .ppt).
- Small template fixes: the username shows in the side menu, and the sign-up
  tick and cross icons load correctly.
"""
from flask import Flask, request, render_template, redirect, url_for, session, jsonify, send_file
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import nltk
import os
import time
from werkzeug.utils import secure_filename
from docx import Document
import PyPDF2
from pptx import Presentation
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import re
from flask_mail import Mail, Message
from fpdf import FPDF  # Import FPDF for PDF generation

# Initialize the Flask application
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.secret_key = os.environ.get('SECRET_KEY', 'dev-only-change-me')
db = SQLAlchemy(app)

# Configure Flask-Mail
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USE_SSL'] = False
# Email settings come from environment variables (for Gmail, MAIL_PASSWORD must be an App Password)
app.config['MAIL_USERNAME'] = os.environ.get('MAIL_USERNAME', '')
app.config['MAIL_PASSWORD'] = os.environ.get('MAIL_PASSWORD', '')
app.config['MAIL_DEFAULT_SENDER'] = ('Question Generator', os.environ.get('MAIL_USERNAME', ''))

mail = Mail(app)

# Define the User model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
# Define the GeneratedFile model
class GeneratedFile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), nullable=False)
    filename = db.Column(db.String(120), nullable=False)
    filepath = db.Column(db.String(120), nullable=False)
    timestamp = db.Column(db.DateTime, default=db.func.current_timestamp())


# Create the database tables
with app.app_context():
    db.create_all()

# Download necessary NLTK data
nltk.download('punkt')

# Configure file upload folder
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB

# Load the model and tokenizer directly from Hugging Face
model_name = os.environ.get("MODEL_ID", "Jsaniole/t5-base-squad-question-generation")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
max_input_length = 512

# Function to clean text
def clean_text(text):
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Function to generate questions from text
def generate_questions(text, num_questions):
    inputs = ["generate question: " + text]  # same prefix the model was trained with
    inputs = tokenizer(inputs, max_length=max_input_length, truncation=True, return_tensors="pt")
    # Over-generate, then drop duplicates so the user gets distinct questions
    output = model.generate(**inputs, num_return_sequences=num_questions * 2, do_sample=True, min_length=10, max_length=128)
    decoded_output = tokenizer.batch_decode(output, skip_special_tokens=True)
    unique = list(dict.fromkeys(q.strip() for q in decoded_output if q.strip()))
    return unique[:num_questions]

# Function to extract text from DOCX files
def extract_text_from_docx(file_path):
    doc = Document(file_path)
    full_text = [para.text for para in doc.paragraphs]
    return clean_text('\n'.join(full_text))

# Function to extract text from PDF files
def extract_text_from_pdf(file_path):
    with open(file_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        full_text = [page.extract_text() for page in pdf_reader.pages if page.extract_text() is not None]
        return clean_text('\n'.join(full_text))

# Function to extract text from PPTX files
def extract_text_from_pptx(file_path):
    try:
        prs = Presentation(file_path)
        # Process the PowerPoint presentation
        # Example: Extract text from slides
        text = ''
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, 'text'):
                    text += shape.text + '\n'
        return text
    except Exception:
        return ''

# Route to display the landing page
@app.route('/')
def landing():
    return render_template('/landing.html')

# Route to display the login page
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            session['username'] = username
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error='Invalid username or password.')
    return render_template('login.html')

# Route to handle user logout
@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

# Route to display the signup page
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        existing_user_by_username = User.query.filter_by(username=username).first()
        existing_user_by_email = User.query.filter_by(email=email).first()
        
        if existing_user_by_username and existing_user_by_email:
            return render_template('signup.html', error='That username and email are already registered.')
        elif existing_user_by_username:
            return render_template('signup.html', error='That username is already taken.')
        elif existing_user_by_email:
            return render_template('signup.html', error='That email is already registered.')

        new_user = User(username=username, email=email)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()

        session['username'] = username
        return redirect(url_for('index'))
    return render_template('signup.html')


def pdf_safe(text):
    # The built-in PDF fonts only cover basic Latin characters, so replace anything else
    return text.encode('latin-1', 'replace').decode('latin-1')


@app.route('/download_pdf', methods=['POST'])
def download_pdf():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    questions = request.form.getlist('questions')
    
    if not questions:
        return jsonify({'error': 'No questions available for download'}), 400

    # Create a PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.cell(200, 10, txt="Generated Questions", ln=True, align='C')

    for i, question in enumerate(questions, 1):
        pdf.multi_cell(0, 10, pdf_safe(f"{i}. {question}"))  # wraps long questions
        pdf.set_x(pdf.l_margin)  # start the next question at the left margin
    
    filename = f"generated_questions_{session['username']}_{int(time.time())}.pdf"
    pdf_output = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    pdf.output(pdf_output)

    # Save file metadata to the database
    generated_file = GeneratedFile(
        username=session['username'],
        filename=filename,
        filepath=pdf_output
    )
    db.session.add(generated_file)
    db.session.commit()

    return send_file(pdf_output, as_attachment=True, download_name=filename)



# Route to display the home page and handle file upload and question generation
@app.route('/index', methods=['GET', 'POST'])
def index():
    if 'username' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        file = request.files.get('file')
        text = request.form.get('textInput')
        num_questions = request.form.get('numQuestions')  # Retrieve number of questions
        
        if num_questions is None or not num_questions.isdigit():
            return jsonify({'error': 'Invalid number of questions'}), 400
        
        num_questions = int(num_questions)
        
        if num_questions <= 0:
            return jsonify({'error': 'Number of questions must be greater than zero'}), 400
        num_questions = min(num_questions, 20)
        
        if file and file.filename:
            filename = secure_filename(file.filename)
            if not filename.lower().endswith(('.docx', '.pdf', '.pptx')):
                return jsonify({'error': 'Unsupported file type. Please upload a .docx, .pdf or .pptx file.'}), 400
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            if filename.lower().endswith('.docx'):
                text = extract_text_from_docx(file_path)
            elif filename.lower().endswith('.pdf'):
                text = extract_text_from_pdf(file_path)
            elif filename.lower().endswith('.pptx'):
                text = extract_text_from_pptx(file_path)
            else:
                return jsonify({'error': 'Unsupported file type. Please upload a .docx, .pdf or .pptx file.'}), 400
            if not text.strip():
                return jsonify({'error': 'Could not read any text from that file'}), 400
        elif not text:
            return jsonify({'error': 'No text or file provided'}), 400

        questions = generate_questions(text, num_questions)
        return render_template('questions.html', questions=questions, message='Questions generated successfully.')

    return render_template('index.html', username=session['username'])

# Route to send the generated questions via email
@app.route('/send_email', methods=['POST'])
def send_email():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    recipient_email = request.form.get('email')
    questions = request.form.getlist('questions')

    if not recipient_email or not questions:
        return jsonify({'error': 'Email or questions missing'}), 400

    msg = Message('Generated Questions', recipients=[recipient_email])
    msg.body = "\n".join(questions)
    mail.send(msg)

    return jsonify({'success': 'Email sent successfully'})

@app.route('/questions')
def questions():
    return render_template('questions.html')

@app.route('/history')
def history():
    if 'username' not in session:
        return redirect(url_for('login'))

    user_files = GeneratedFile.query.filter_by(username=session['username']).order_by(GeneratedFile.timestamp.desc()).all()

    return render_template('history.html', user_files=user_files)

@app.route('/download_file/<int:file_id>')
def download_file(file_id):
    file = GeneratedFile.query.get(file_id)
    if file and file.username == session.get('username'):
        return send_file(file.filepath, as_attachment=True, download_name=file.filename)
    else:
        return redirect(url_for('history'))


if __name__ == '__main__':
    with app.app_context():
        db.create_all()  # Create the tables in the database
    app.run(debug=True)

