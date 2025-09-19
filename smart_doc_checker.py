import os
import json
import logging
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import re
from datetime import datetime
import sqlite3

# Document processing
import PyPDF2
import docx

# Vector database and embeddings
import chromadb
from sentence_transformers import SentenceTransformer

# NLP and similarity
import spacy
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Web framework for upload portal
from flask import Flask, request, jsonify, render_template_string, send_file
import werkzeug.utils
from werkzeug.datastructures import FileStorage

# For report generation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    """Represents a chunk of document content with metadata"""
    content: str
    source_file: str
    chunk_id: str

@dataclass
class Contradiction:
    """Represents a contradiction found between documents"""
    statement1: str
    statement2: str
    source1: str
    source2: str
    similarity_score: float
    contradiction_type: str
    explanation: str
    conflicting_values: Optional[str] = None
    confidence_score: float = 0.0
    suggested_fix: str = ""
    severity: str = "medium"

class DatabaseManager:
    """Manages SQLite database for usage tracking"""
    def __init__(self, db_path: str = "doc_checker.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS document_checks (id INTEGER PRIMARY KEY, timestamp TEXT, files_uploaded TEXT, contradictions_found INTEGER, report_generated BOOLEAN)")
            conn.execute("CREATE TABLE IF NOT EXISTS usage_stats (id INTEGER PRIMARY KEY, total_docs_checked INTEGER, total_reports_generated INTEGER, last_updated TEXT)")
            cursor = conn.execute("SELECT COUNT(*) FROM usage_stats")
            if cursor.fetchone()[0] == 0:
                conn.execute("INSERT INTO usage_stats (total_docs_checked, total_reports_generated, last_updated) VALUES (0, 0, ?)", (datetime.now().isoformat(),))
    
    def log_check(self, files: List[str], contradictions_count: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("INSERT INTO document_checks (timestamp, files_uploaded, contradictions_found) VALUES (?, ?, ?)", (datetime.now().isoformat(), json.dumps(files), contradictions_count))
            conn.execute("UPDATE usage_stats SET total_docs_checked = total_docs_checked + ?, last_updated = ?", (len(files), datetime.now().isoformat()))
    
    def log_report_generation(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("UPDATE usage_stats SET total_reports_generated = total_reports_generated + 1, last_updated = ?", (datetime.now().isoformat(),))
    
    def get_usage_stats(self) -> Dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT * FROM usage_stats ORDER BY id DESC LIMIT 1")
            stats = cursor.fetchone()
            if stats: return {'total_docs_checked': stats[1], 'total_reports_generated': stats[2], 'last_updated': stats[3]}
            return {'total_docs_checked': 0, 'total_reports_generated': 0, 'last_updated': 'Never'}

class SmartDocumentParser:
    """Parses documents into small, clean, semantically meaningful chunks."""
    def __init__(self):
        try: self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.error("spaCy model not found. Run: python -m spacy download en_core_web_sm")
            self.nlp = None
    
    def parse_document(self, file_path: str) -> List[DocumentChunk]:
        file_extension = Path(file_path).suffix.lower()
        content = ""
        if file_extension == '.pdf': content = self._parse_pdf(file_path)
        elif file_extension == '.docx': content = self._parse_docx(file_path)
        elif file_extension == '.txt': content = self._parse_txt(file_path)
        else: raise ValueError(f"Unsupported file format: {file_extension}")
        return self._create_chunks(content, file_path)

    def _parse_pdf(self, file_path: str) -> str:
        text = ""
        with open(file_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages: text += page.extract_text() + "\n"
        return text

    def _parse_docx(self, file_path: str) -> str:
        doc = docx.Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs if para.text])

    def _parse_txt(self, file_path: str) -> str:
        with open(file_path, 'r', encoding='utf-8') as file: return file.read()

    def _create_chunks(self, text: str, file_path: str) -> List[DocumentChunk]:
        """Creates small, sentence-based chunks from the full text, cleaning list markers."""
        if self.nlp is None: raise RuntimeError("spaCy model not loaded.")
        doc = self.nlp(text)
        chunks = []
        for i, sent in enumerate(doc.sents):
            sentence_text = sent.text.strip()
            if len(sentence_text) > 10:
                cleaned_sentence = re.sub(r'^\s*([\d\.]+|[a-zA-Z\)]+|\*|-)\s*', '', sentence_text)
                chunk_id = hashlib.md5(f"{file_path}_{i}".encode()).hexdigest()[:8]
                chunks.append(DocumentChunk(content=cleaned_sentence, source_file=os.path.basename(file_path), chunk_id=chunk_id))
        return chunks

class AdvancedContradictionDetector:
    """Detects contradictions using a hybrid semantic and entity-based approach."""
    
    def __init__(self, vector_db):
        self.vector_db = vector_db
        self.ordinals = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5}
        self.entity_patterns = {
            'time': r'(\d{1,2}:\d{2}\s*(?:AM|PM)|midnight)',
            'percentage': r'(\d+[%])',
            'quantity': r'(\d+)\s*(?:library books?|book issues?)',
            'duration': r'(\d+)\s*(day|week|month)s?',
            'ordinal': r'\b(first|second)\b'
        }
        self.negation_words = {'not', 'no', 'prohibited', 'forbidden', 'circumstances'}

    def find_contradictions(self, similarity_threshold: float = 0.60) -> List[Contradiction]:
        """Finds contradictions by first finding similar pairs, then analyzing them."""
        all_chunks = self.vector_db.get_all_documents()
        if len(all_chunks) < 2: return []
        
        contradictions = []
        processed_pairs = set()

        for i in range(len(all_chunks)):
            for j in range(i + 1, len(all_chunks)):
                chunk1, chunk2 = all_chunks[i], all_chunks[j]
                if chunk1['metadata']['source_file'] == chunk2['metadata']['source_file']: continue

                pair_key = tuple(sorted((chunk1['id'], chunk2['id'])))
                if pair_key in processed_pairs: continue

                similarity = self._calculate_similarity(chunk1, chunk2)
                if similarity < similarity_threshold: continue
                
                contradiction = self._analyze_pair(chunk1, chunk2, similarity)
                if contradiction:
                    processed_pairs.add(pair_key)
                    contradictions.append(contradiction)
        
        contradictions.sort(key=lambda x: x.confidence_score, reverse=True)
        return contradictions
    
    def _calculate_similarity(self, chunk1: Dict, chunk2: Dict) -> float:
        embeddings = self.vector_db.embedding_model.encode([chunk1['content'], chunk2['content']])
        return cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

    def _analyze_pair(self, chunk1: Dict, chunk2: Dict, similarity: float) -> Optional[Contradiction]:
        """Analyzes a pair of similar chunks with layered logic."""
        # Layer 1: Check for hard data conflicts (most reliable)
        entities1 = self._extract_entities(chunk1['content'])
        entities2 = self._extract_entities(chunk2['content'])
        for e1 in entities1:
            for e2 in entities2:
                if e1['type'] == e2['type'] and e1['value'] != e2['value']:
                    return Contradiction(
                        statement1=chunk1['content'], statement2=chunk2['content'],
                        source1=chunk1['metadata']['source_file'], source2=chunk2['metadata']['source_file'],
                        similarity_score=similarity, contradiction_type="Data Conflict",
                        explanation=f"Conflicting '{e1['type']}' data found.",
                        conflicting_values=f"'{e1['text']}' vs '{e2['text']}'",
                        confidence_score=similarity * 0.95, suggested_fix="Standardize the conflicting data points.",
                        severity="high"
                    )

        # Layer 2: Check for direct negation
        words1 = set(chunk1['content'].lower().split())
        words2 = set(chunk2['content'].lower().split())
        
        negation_in_1 = len(words1.intersection(self.negation_words)) > 0
        negation_in_2 = len(words2.intersection(self.negation_words)) > 0

        # XOR condition: one has negation, the other does not
        if negation_in_1 != negation_in_2:
            return Contradiction(
                statement1=chunk1['content'], statement2=chunk2['content'],
                source1=chunk1['metadata']['source_file'], source2=chunk2['metadata']['source_file'],
                similarity_score=similarity, contradiction_type="Logical Conflict",
                explanation="One statement makes a negative claim (e.g., 'not allowed') while the other makes a positive one on the same topic.",
                confidence_score=similarity * 0.9, suggested_fix="Clarify the policy to resolve the conflicting statements.",
                severity="medium"
            )

        return None

    def _extract_entities(self, text: str) -> List[Dict]:
        """Extracts and normalizes all known entity types from text."""
        extracted = []
        for type_name, pattern in self.entity_patterns.items():
            for match in re.finditer(pattern, text, re.IGNORECASE):
                value_text, normalized_value = match.group(1), None
                
                if type_name == 'time':
                    val = value_text.lower().replace(" ", "")
                    if val == 'midnight':
                        normalized_value = 2400
                    else:
                        time_parts = re.findall(r'(\d+)|(am|pm)', val)
                        hour = int(time_parts[0][0])
                        minute = int(time_parts[1][0]) if len(time_parts) > 1 and time_parts[1][0] else 0
                        period = time_parts[-1][-1] if len(time_parts) > 1 and time_parts[-1][-1] in ['am', 'pm'] else 'pm'
                        if period == 'pm' and hour != 12: hour += 12
                        if period == 'am' and hour == 12: hour = 0
                        normalized_value = hour * 100 + minute
                
                elif type_name == 'ordinal':
                    normalized_value = self.ordinals.get(value_text.lower())

                elif type_name == 'duration':
                    num = int(match.group(1))
                    unit = match.group(2).lower()
                    if unit == 'week': num *= 7
                    if unit == 'month': num *= 30 # Approximation
                    normalized_value = num

                else: # Percentage, Quantity
                    num_match = re.search(r'(\d+)', value_text)
                    if num_match: normalized_value = int(num_match.group(1))
                
                if normalized_value is not None:
                    extracted.append({'text': match.group(0), 'type': type_name, 'value': normalized_value})
        return extracted

class ReportGenerator:
    def __init__(self):
        self.styles = getSampleStyleSheet()
    
    def generate_pdf_report(self, contradictions: List[Dict], output_path: str = "contradiction_report.pdf") -> str:
        doc = SimpleDocTemplate(output_path, pagesize=letter)
        story = []
        styles = getSampleStyleSheet()
        
        story.append(Paragraph("Smart Doc Checker - Contradiction Report", styles['h1']))
        story.append(Spacer(1, 12))

        summary_data = {s: len([c for c in contradictions if c['severity'] == s]) for s in ['high', 'medium', 'low']}
        summary_text = f"""
        <b>Report Summary:</b><br/>
        • Total Contradictions Found: {len(contradictions)}<br/>
        • High Severity: {summary_data.get('high', 0)}<br/>
        • Medium Severity: {summary_data.get('medium', 0)}<br/>
        • Low Severity: {summary_data.get('low', 0)}<br/>
        • Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """
        story.append(Paragraph(summary_text, styles['Normal']))
        story.append(Spacer(1, 24))

        sorted_contradictions = sorted(contradictions, key=lambda c: {'high': 1, 'medium': 2, 'low': 3}.get(c['severity'], 4))

        for i, c in enumerate(sorted_contradictions, 1):
            story.append(Paragraph(f"Issue #{i}: {c['contradiction_type']} ({c['severity'].upper()})", styles['h2']))
            data = [
                ['Sources:', f"{c['source1']} vs {c['source2']}"],
                ['Explanation:', Paragraph(c['explanation'], styles['Normal'])],
                ['Confidence:', f"{c['confidence_score']:.2f} (Similarity: {c['similarity_score']:.2f})"],
                ['Suggested Fix:', Paragraph(c['suggested_fix'], styles['Normal'])]
            ]
            if c.get('conflicting_values'):
                data.insert(2, ['Conflicting Values:', c['conflicting_values']])

            table = Table(data, colWidths=[1.5*inch, 4.5*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(table)
            story.append(Spacer(1, 12))
            story.append(Paragraph(f"<b>{c['source1']}:</b> \"{c['statement1']}\"", styles['Italic']))
            story.append(Paragraph(f"<b>{c['source2']}:</b> \"{c['statement2']}\"", styles['Italic']))
            story.append(Spacer(1, 24))
            
        doc.build(story)
        return output_path

class SmartDocCheckerAgent:
    """Main agent orchestrating the document checking system"""
    
    def __init__(self, db_path: str = "./smart_doc_checker"):
        self.db_path = db_path
        os.makedirs(db_path, exist_ok=True)
        
        self.document_parser = SmartDocumentParser()
        self.vector_db = self._init_vector_db()
        self.contradiction_detector = AdvancedContradictionDetector(self.vector_db)
        self.report_generator = ReportGenerator()
        self.db_manager = DatabaseManager(os.path.join(db_path, "usage.db"))
        
        self.documents_loaded = False
        self.last_contradictions = []
    
    def _init_vector_db(self):
        try:
            client = chromadb.PersistentClient(path=os.path.join(self.db_path, "vectors"))
            embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            class VectorDB:
                def __init__(self, client, embedding_model):
                    self.client = client
                    self.embedding_model = embedding_model
                    self.collection_name = "documents"
                    self.collection = self.client.get_or_create_collection(name=self.collection_name)

                def add_documents(self, chunks: List[DocumentChunk]):
                    if not chunks: return
                    self.collection.add(
                        embeddings=self.embedding_model.encode([c.content for c in chunks]).tolist(),
                        documents=[c.content for c in chunks],
                        metadatas=[{'source_file': c.source_file} for c in chunks],
                        ids=[c.chunk_id for c in chunks]
                    )

                def get_all_documents(self) -> List[Dict]:
                    results = self.collection.get(include=["metadatas", "documents"])
                    if not results or not results.get('ids'): return []
                    return [{'content': doc, 'metadata': meta, 'id': id} for doc, meta, id in zip(results['documents'], results['metadatas'], results['ids'])]

                def clear_collection(self):
                    self.client.delete_collection(name=self.collection_name)
                    self.collection = self.client.get_or_create_collection(name=self.collection_name)
            
            return VectorDB(client, embedding_model)
        except Exception as e:
            logger.error(f"Failed to initialize vector database: {e}", exc_info=True)
            raise
    
    def upload_documents(self, files: List[str]) -> Dict[str, Any]:
        results = {'success': True, 'processed_files': [], 'errors': [], 'total_chunks': 0}
        start_time = datetime.now()
        self.vector_db.clear_collection()
        all_chunks = []
        for file_path in files:
            try:
                chunks = self.document_parser.parse_document(file_path)
                all_chunks.extend(chunks)
                results['processed_files'].append({'file': os.path.basename(file_path), 'chunks': len(chunks)})
            except Exception as e:
                results['errors'].append(f"Error processing {file_path}: {e}")
        
        if all_chunks:
            self.vector_db.add_documents(all_chunks)
            self.documents_loaded = True
            results['total_chunks'] = len(all_chunks)
            self.db_manager.log_check([os.path.basename(f) for f in files], 0)
        else: results['success'] = False
        results['processing_time'] = (datetime.now() - start_time).total_seconds()
        return results
    
    def check_contradictions(self, similarity_threshold: float = 0.60) -> List[Dict[str, Any]]:
        if not self.documents_loaded: return []
        contradictions = self.contradiction_detector.find_contradictions(similarity_threshold)
        self.last_contradictions = [asdict(c) for c in contradictions]
        if self.last_contradictions:
            self.db_manager.log_check([], len(self.last_contradictions))
        return self.last_contradictions
    
    def generate_report(self, format_type: str = "pdf") -> str:
        if not self.last_contradictions: raise ValueError("No contradictions to report.")
        timestamp = datetime.now().strftime("%Y%m%d_%H:%M:%S")
        report_path = os.path.join(self.db_path, f"contradiction_report_{timestamp}.pdf")
        self.report_generator.generate_pdf_report(self.last_contradictions, report_path)
        self.db_manager.log_report_generation()
        return report_path
    
    def get_usage_statistics(self) -> Dict[str, Any]:
        return self.db_manager.get_usage_stats()

def create_web_app(agent: SmartDocCheckerAgent):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
    UPLOAD_TEMPLATE = '''
    <!DOCTYPE html><html><head><title>Smart Doc Checker Agent</title><style>body{font-family:Arial,sans-serif;max-width:1200px;margin:0 auto;padding:20px;background-color:#f4f7f6}.header{background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);color:white;padding:20px;border-radius:10px;margin-bottom:30px;text-align:center}.upload-area{border:2px dashed #ccc;padding:40px;text-align:center;margin:20px 0;border-radius:10px;background-color:white}.btn{background:#667eea;color:white;padding:12px 24px;border:none;border-radius:5px;cursor:pointer;font-size:16px}.stats{background:#fff;padding:20px;border-radius:10px;margin:20px 0}.contradiction{border-left:5px solid;padding:15px;margin:15px 0;background:#fff;border-radius:5px}.severity{font-weight:700;text-transform:uppercase;float:right}</style></head><body><div class="header"><h1>🤖 Smart Doc Checker Agent</h1><p>Upload documents to find contradictions using semantic understanding.</p></div><div class="stats"><h3>📊 Usage Statistics</h3><p><strong>Documents Checked:</strong> {{ stats.total_docs_checked }} | <strong>Reports Generated:</strong> {{ stats.total_reports_generated }}</p></div><form method="post" enctype="multipart/form-data"><div class="upload-area"><h3>📁 Upload Documents</h3><input type="file" name="documents" multiple required><p>Supported: PDF, DOCX, TXT</p></div><div style="text-align:center"><button type="submit" class="btn">🔍 Check for Contradictions</button></div></form>{% if results %}<div style="margin-top:30px"><h2>📋 Analysis Results</h2>{% if results.success %}<div class="stats"><strong>Files Processed:</strong> {{ results.processed_files|length }} | <strong>Sentences Analyzed:</strong> {{ results.total_chunks }} | <strong>Time:</strong> {{ "%.2f"|format(results.processing_time) }}s</div>{% if contradictions %}<h3>⚠️ Contradictions Found ({{ contradictions|length }})</h3>{% for c in contradictions %}<div class="contradiction" style="border-color:{% if c.severity=='high' %}#dc3545{% else %}#ffc107{% endif %}"><span class="severity">{{ c.severity }}</span><h4>{{ c.contradiction_type }}</h4><p><strong>Explanation:</strong> {{ c.explanation }}</p>{% if c.conflicting_values %}<p><strong>Conflicting Values:</strong> {{ c.conflicting_values }}</p>{% endif %}<p><strong>Suggested Fix:</strong> {{ c.suggested_fix }}</p><details><summary>View Statements</summary><div style="padding:10px;background:#f8f9fa"><strong>{{ c.source1 }}:</strong> "{{ c.statement1 }}"<br><strong>{{ c.source2 }}:</strong> "{{ c.statement2 }}"</div></details></div>{% endfor %}<div style="text-align:center;margin:30px 0"><a href="/generate_report" class="btn">📄 Generate PDF Report</a></div>{% else %}<div style="background:#d4edda;padding:20px;border-radius:10px"><h3>✅ No Contradictions Found!</h3></div>{% endif %}{% else %}<div style="background:#f8d7da;padding:20px;border-radius:10px"><h3>❌ Errors</h3>{% for error in results.errors %}<p>{{ error }}</p>{% endfor %}</div>{% endif %}</div>{% endif %}</body></html>
    '''
    
    @app.route('/', methods=['GET', 'POST'])
    def index():
        stats = agent.get_usage_statistics()
        if request.method == 'POST':
            files = request.files.getlist('documents')
            if not files or len(files) < 2:
                return render_template_string(UPLOAD_TEMPLATE, stats=stats, results={'success': False, 'errors': ['Please upload at least 2 documents.']})
            
            temp_files = []
            upload_dir = os.path.join(agent.db_path, 'uploads')
            os.makedirs(upload_dir, exist_ok=True)
            try:
                for file in files:
                    if file and file.filename:
                        filepath = os.path.join(upload_dir, werkzeug.utils.secure_filename(file.filename))
                        file.save(filepath)
                        temp_files.append(filepath)
                
                upload_results = agent.upload_documents(temp_files)
                contradictions = agent.check_contradictions() if upload_results['success'] else []
                return render_template_string(UPLOAD_TEMPLATE, results=upload_results, contradictions=contradictions, stats=agent.get_usage_statistics())
            finally:
                for temp_file in temp_files:
                    if os.path.exists(temp_file): os.remove(temp_file)
        return render_template_string(UPLOAD_TEMPLATE, stats=stats)

    @app.route('/generate_report')
    def generate_report():
        try:
            report_path = agent.generate_report()
            return send_file(report_path, as_attachment=True)
        except Exception as e:
            return jsonify({'error': f'Report generation failed: {e}'}), 500
    
    return app

def main():
    print("🤖 Initializing Smart Doc Checker Agent (Definitive Version)...")
    agent = SmartDocCheckerAgent()
    print("\n🌐 Starting web application...")
    print("Visit http://127.0.0.1:5000 to use the document checker")
    app = create_web_app(agent)
    app.run(debug=False, host='127.0.0.1', port=5000)

if __name__ == "__main__":
    main()