import fitz  # PyMuPDF is imported as fitz


def pdf_to_txt(pdf_path, txt_path):
    """
    Extracts text from a PDF file using PyMuPDF and saves it to a TXT file.

    Args:
        pdf_path (str): The path to the input PDF file.
        txt_path (str): The path where the output TXT file will be saved.
    """
    doc = fitz.open(pdf_path)  # Open the PDF document
    text_content = ""

    # Iterate through each page and extract text
    for page in doc:
        # Use page.get_text() for basic text extraction
        text_content += page.get_text() + "\n"

    doc.close()

    # Write the extracted text to a TXT file
    with open(txt_path, "w", encoding="utf-8") as txt_file:
        txt_file.write(text_content)

    print(f"Successfully converted '{pdf_path}' to '{txt_path}'")

# Example usage:
# pdf_to_txt("input.pdf", "output.txt")

pdf_to_txt("input/ca7ce5c746fa7480804bbdeb6cb704f0.pdf", "output/ca7ce5c746fa7480804bbdeb6cb704f0.txt")