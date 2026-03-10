import pytesseract
from PIL import Image
from langchain_core.tools import tool

@tool
def ocr_tool(image_path: str) -> str:
    """
    Extracts text from an image file using OCR (Tesseract).
    Use this tool whenever the user asks questions about a specific image or provides an image path.
    Args:
        image_path: The absolute or relative path to the image file.
    Returns:
        The extracted text as a string.
    """
    try:
        # Load the image using Pillow and extract text via PyTesseract
        image = Image.open(image_path)
        text = pytesseract.image_to_string(image)
        return text if text.strip() else "No text found in the image."
    except Exception as e:
        return f"Error processing image: {str(e)}"
