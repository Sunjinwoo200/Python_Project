import sys
from pathlib import Path
from pypdf import PdfWriter

# Increase recursion limit for complex PDFs
sys.setrecursionlimit(5000)

pdf_files = ["file1.pdf", "file2.pdf"]

merger = PdfWriter()

try:
    for filename in pdf_files:

        if not Path(filename).is_file():
            print("File not found:", filename)
            continue

        print("Adding:", filename)
        merger.append(filename)

    merger.write("merged.pdf")

    print("PDF files merged successfully!")

except RecursionError:
    print("Error: One PDF has deeply nested objects.")
    print("Try opening and saving that PDF again.")

except Exception as error:
    print("Error:", error)

finally:
    merger.close()