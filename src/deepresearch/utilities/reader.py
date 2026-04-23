
import PyPDF2

from docx import Document


def read_text(file_path: str) -> str:
    """
    Reads text content from a Markdown file.

    Args:
        file_path: Path to the Markdown file

    Returns:
        Extracted text from the Markdown file
    """
    text = ""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()
    except Exception as e:
        text = f"Error reading Markdown {file_path}: {str(e)}"
        print(text)

    return text.strip()


def read_pdf(file_path: str) -> str:
    """
    Reads text content from a PDF file.

    Args:
        file_path: Path to the PDF file

    Returns:
        Extracted text from the PDF
    """
    text = ""
    try:
        with open(file_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page_num in range(len(reader.pages)):
                page = reader.pages[page_num]
                text += page.extract_text() + "\n"
    except Exception as e:
        text = f"Error reading PDF {file_path}: {str(e)}"
        print(text)

    return text.strip()


def read_docx(file_path):
    """
    Reads text content from a DOCX file.

    Args:
        file_path (str): Path to the DOCX file.

    Returns:
        str: Extracted text from the DOCX, concatenated into a single string.
    """
    try:
        doc = Document(file_path)
        return "\n".join([paragraph.text for paragraph in doc.paragraphs if paragraph.text])
    except Exception as e:
        return f"Error reading DOCX {file_path}: {str(e)}"
