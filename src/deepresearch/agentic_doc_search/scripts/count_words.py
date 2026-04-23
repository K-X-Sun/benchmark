import os
from pathlib import Path

def count_words_in_file(file_path):
    """Count words in a single file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
            words = content.split()
            return len(words)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return 0

def count_words_in_folder(folder_path):
    """Count words in all text files in a folder."""
    total_words = 0
    file_counts = {}
    
    # Supported file extensions
    text_extensions = {'.txt', '.md', '.py', '.csv', '.json', '.xml'}
    
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if Path(file).suffix.lower() in text_extensions:
                file_path = os.path.join(root, file)
                word_count = count_words_in_file(file_path)
                file_counts[file_path] = word_count
                total_words += word_count
    
    return total_words, file_counts

# Usage
folder_path = "../assets/qasper_data/paper_contents/test"
total, file_counts = count_words_in_folder(folder_path)

print(f"Total words: {total}")
print("\nWord count per file:")
for file, count in file_counts.items():
    print(f"{file}: {count} words")
