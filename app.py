from flask import Flask, render_template, request, jsonify, redirect, url_for, send_from_directory
import os
import sqlite3
from datetime import datetime
from werkzeug.utils import secure_filename
from PIL import Image
from transformers import pipeline
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['DATABASE'] = 'gallery.db'

# Initialize the captioning pipeline globally
logger.info("Loading BLIP model locally... This may take a minute on first run.")
try:
    # This will download the model (~900MB) to ~/.cache/huggingface if not present
    captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
    logger.info("Model loaded successfully!")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    captioner = None

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def get_db_connection():
    conn = sqlite3.connect(app.config['DATABASE'])
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS albums (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            description TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            album_id INTEGER,
            filename TEXT NOT NULL,
            original_name TEXT,
            caption TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (album_id) REFERENCES albums (id) ON DELETE CASCADE
        );
    ''')
    # Create a default album if none exists
    cursor = conn.cursor()
    cursor.execute('SELECT COUNT(*) FROM albums')
    if cursor.fetchone()[0] == 0:
        cursor.execute('INSERT INTO albums (name, description) VALUES (?, ?)', 
                      ('My First Album', 'A collection of my favorite moments.'))
    conn.commit()
    conn.close()

init_db()

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'gif', 'webp'}

def generate_local_caption(image_path):
    if captioner is None:
        return "Error: Model not loaded."
    
    try:
        logger.info(f"Generating local caption for {image_path}...")
        # Open image with PIL
        raw_image = Image.open(image_path).convert('RGB')
        # Run inference
        result = captioner(raw_image)
        
        if result and len(result) > 0:
            return result[0].get('generated_text', 'No caption generated.')
        return "No caption generated."
    except Exception as e:
        logger.error(f"Inference failed: {str(e)}")
        return f"Error: {str(e)}"

# --- ROUTES ---

@app.route('/')
def index():
    conn = get_db_connection()
    albums = conn.execute('SELECT * FROM albums ORDER BY created_at DESC').fetchall()
    conn.close()
    return render_template('index.html', albums=albums)

@app.route('/album/<int:album_id>')
def view_album(album_id):
    conn = get_db_connection()
    album = conn.execute('SELECT * FROM albums WHERE id = ?', (album_id,)).fetchone()
    images = conn.execute('SELECT * FROM images WHERE album_id = ? ORDER BY created_at DESC', (album_id,)).fetchall()
    conn.close()
    if not album:
        return "Album not found", 404
    return render_template('album.html', album=album, images=images)

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    conn = get_db_connection()
    if request.method == 'POST':
        album_id = request.form.get('album_id')
        files = request.files.getlist('files')
        
        if not files or files[0].filename == '':
            return "No files selected", 400
            
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(f"{datetime.now().timestamp()}_{file.filename}")
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Save to DB
                conn.execute('INSERT INTO images (album_id, filename, original_name) VALUES (?, ?, ?)',
                            (album_id, filename, file.filename))
        
        conn.commit()
        conn.close()
        return redirect(url_for('view_album', album_id=album_id))
        
    albums = conn.execute('SELECT * FROM albums').fetchall()
    conn.close()
    return render_template('upload.html', albums=albums)

@app.route('/create-album', methods=['POST'])
def create_album():
    name = request.form.get('name')
    description = request.form.get('description')
    if name:
        conn = get_db_connection()
        conn.execute('INSERT INTO albums (name, description) VALUES (?, ?)', (name, description))
        conn.commit()
        conn.close()
    return redirect(url_for('index'))

@app.route('/generate-caption/<int:image_id>', methods=['POST'])
def get_caption(image_id):
    conn = get_db_connection()
    image = conn.execute('SELECT * FROM images WHERE id = ?', (image_id,)).fetchone()
    
    if not image:
        conn.close()
        return jsonify({'error': 'Image not found'}), 404
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], image['filename'])
    caption = generate_local_caption(filepath)
    
    conn.execute('UPDATE images SET caption = ? WHERE id = ?', (caption, image_id))
    conn.commit()
    conn.close()
    
    return jsonify({'caption': caption})

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, port=5001)
