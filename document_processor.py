"""
Document processing module for handling PDF, DOCX, and EML files.
Downloads documents from URLs and extracts clean text content.
"""
import os
import re
import tempfile
import requests
import fitz  # PyMuPDF
from docx import Document
from email import message_from_string
from email.policy import default
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Handles document downloading and text extraction."""
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def download_document(self, url: str) -> Tuple[bytes, str]:
        """
        Download document from URL and return content with file extension.
        
        Args:
            url: Document URL
            
        Returns:
            Tuple of (document_bytes, file_extension)
        """
        try:
            logger.info(f"Downloading document from: {url}")
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            # Determine file extension from URL or content-type
            file_ext = self._get_file_extension(url, response.headers.get('content-type', ''))
            
            logger.info(f"Successfully downloaded document, size: {len(response.content)} bytes, type: {file_ext}")
            return response.content, file_ext
            
        except Exception as e:
            logger.error(f"Error downloading document: {str(e)}")
            raise Exception(f"Failed to download document: {str(e)}")
    
    def _get_file_extension(self, url: str, content_type: str) -> str:
        """Extract file extension from URL or content type."""
        # Try to get extension from URL
        if url.lower().endswith('.pdf'):
            return '.pdf'
        elif url.lower().endswith('.docx'):
            return '.docx'
        elif url.lower().endswith('.eml'):
            return '.eml'
        elif url.lower().endswith('.doc'):
            return '.docx'  # Treat .doc as .docx for simplicity
        
        # Try to get from content type
        if 'pdf' in content_type.lower():
            return '.pdf'
        elif 'word' in content_type.lower() or 'document' in content_type.lower():
            return '.docx'
        elif 'email' in content_type.lower() or 'message' in content_type.lower():
            return '.eml'
        
        # Default to PDF if unclear
        return '.pdf'
    
    def extract_text(self, document_bytes: bytes, file_extension: str) -> str:
        """
        Extract text from document based on file type.
        
        Args:
            document_bytes: Raw document content
            file_extension: File extension (.pdf, .docx, .eml)
            
        Returns:
            Extracted clean text
        """
        try:
            if file_extension.lower() == '.pdf':
                return self._extract_pdf_text(document_bytes)
            elif file_extension.lower() == '.docx':
                return self._extract_docx_text(document_bytes)
            elif file_extension.lower() == '.eml':
                return self._extract_eml_text(document_bytes)
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
                
        except Exception as e:
            logger.error(f"Error extracting text from {file_extension}: {str(e)}")
            raise Exception(f"Failed to extract text: {str(e)}")
    
    def _extract_pdf_text(self, pdf_bytes: bytes) -> str:
        """Extract text from PDF using PyMuPDF."""
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_file.write(pdf_bytes)
            temp_file.flush()
            
            try:
                doc = fitz.open(temp_file.name)
                text_parts = []
                
                for page_num in range(doc.page_count):
                    page = doc[page_num]
                    text = page.get_text()
                    if text.strip():
                        text_parts.append(text)
                
                doc.close()
                full_text = '\n'.join(text_parts)
                
                # Clean up the text
                full_text = self._clean_text(full_text)
                logger.info(f"Extracted {len(full_text)} characters from PDF")
                return full_text
                
            finally:
                os.unlink(temp_file.name)
    
    def _extract_docx_text(self, docx_bytes: bytes) -> str:
        """Extract text from DOCX using python-docx."""
        with tempfile.NamedTemporaryFile(suffix='.docx', delete=False) as temp_file:
            temp_file.write(docx_bytes)
            temp_file.flush()
            
            try:
                doc = Document(temp_file.name)
                text_parts = []
                
                for paragraph in doc.paragraphs:
                    if paragraph.text.strip():
                        text_parts.append(paragraph.text)
                
                full_text = '\n'.join(text_parts)
                full_text = self._clean_text(full_text)
                logger.info(f"Extracted {len(full_text)} characters from DOCX")
                return full_text
                
            finally:
                os.unlink(temp_file.name)
    
    def _extract_eml_text(self, eml_bytes: bytes) -> str:
        """Extract text from EML using built-in email package."""
        try:
            email_content = eml_bytes.decode('utf-8', errors='ignore')
            msg = message_from_string(email_content, policy=default)
            
            text_parts = []
            
            # Extract subject
            if msg['subject']:
                text_parts.append(f"Subject: {msg['subject']}")
            
            # Extract body
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain":
                        try:
                            content = part.get_content()
                            if isinstance(content, str) and content.strip():
                                text_parts.append(content)
                        except AttributeError:
                            # Fallback to get_payload for older versions
                            content = part.get_payload(decode=True)
                            if content and isinstance(content, bytes):
                                content = content.decode('utf-8', errors='ignore')
                                if content.strip():
                                    text_parts.append(content)
            else:
                if msg.get_content_type() == "text/plain":
                    try:
                        content = msg.get_content()
                        if isinstance(content, str) and content.strip():
                            text_parts.append(content)
                    except AttributeError:
                        # Fallback to get_payload for older versions
                        content = msg.get_payload(decode=True)
                        if content and isinstance(content, bytes):
                            content = content.decode('utf-8', errors='ignore')
                            if content.strip():
                                text_parts.append(content)
            
            full_text = '\n'.join(text_parts)
            full_text = self._clean_text(full_text)
            logger.info(f"Extracted {len(full_text)} characters from EML")
            return full_text
            
        except Exception as e:
            logger.error(f"Error parsing EML: {str(e)}")
            # Fallback: try to extract any readable text
            try:
                text = eml_bytes.decode('utf-8', errors='ignore')
                text = self._clean_text(text)
                return text
            except:
                raise Exception("Could not extract text from EML file")
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove control characters except newlines and tabs
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
        
        # Normalize line breaks
        text = re.sub(r'\r\n|\r', '\n', text)
        
        # Remove excessive newlines
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        return text.strip()
    
    def segment_text(self, text: str) -> List[str]:
        """
        Segment text into meaningful clauses or paragraphs.
        
        Args:
            text: Full document text
            
        Returns:
            List of text segments
        """
        # Split by paragraphs first
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        segments = []
        
        for paragraph in paragraphs:
            # If paragraph is too long, split by sentences
            if len(paragraph) > 1000:
                sentences = re.split(r'[.!?]+', paragraph)
                current_segment = ""
                
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                    
                    # If adding this sentence would make segment too long, save current and start new
                    if len(current_segment) + len(sentence) > 800 and current_segment:
                        segments.append(current_segment.strip())
                        current_segment = sentence
                    else:
                        if current_segment:
                            current_segment += ". " + sentence
                        else:
                            current_segment = sentence
                
                if current_segment.strip():
                    segments.append(current_segment.strip())
            
            else:
                segments.append(paragraph)
        
        # Filter out very short segments
        segments = [seg for seg in segments if len(seg.strip()) > 50]
        
        logger.info(f"Segmented text into {len(segments)} segments")
        return segments

    def process_document(self, url: str) -> List[str]:
        """
        Complete document processing pipeline.
        
        Args:
            url: Document URL
            
        Returns:
            List of text segments
        """
        # Download document
        document_bytes, file_extension = self.download_document(url)
        
        # Extract text
        text = self.extract_text(document_bytes, file_extension)
        
        # Segment text
        segments = self.segment_text(text)
        
        return segments
