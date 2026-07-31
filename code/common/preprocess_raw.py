"""
Preprocess raw .txt files into a structured JSONL for the research experiments.
Segments each document into Title/Source and multiple Body chunks.
"""
import os, json, re
from pathlib import Path

# Paths
RAW_DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
OUTPUT_PATH  = Path(__file__).parent.parent / "data" / "dataset_human.jsonl"
MIN_SENTENCE_WORDS = 10  # Target min size for sentence segments

def segment_text(text):
    """Split text into sentences using Arabic/general punctuation."""
    # Split on: period, Arabic question mark, question mark, exclamation, 
    # and newlines (paragraph boundaries)
    raw_sentences = re.split(r'(?<=[.!?؟۔])\s+|\n+', text)
    
    # Clean and merge short sentences
    sentences = []
    buffer = ""
    for s in raw_sentences:
        s = s.strip()
        if not s:
            continue
        if buffer:
            buffer += " " + s
        else:
            buffer = s
        
        if len(buffer.split()) >= MIN_SENTENCE_WORDS:
            sentences.append(buffer)
            buffer = ""
    
    # Append remaining buffer to last sentence or as new sentence
    if buffer:
        if sentences:
            sentences[-1] += " " + buffer
        else:
            sentences.append(buffer)
    
    return sentences

def main():
    print(f"Scanning: {RAW_DATA_DIR}")
    files = list(RAW_DATA_DIR.glob("*.txt"))
    print(f"Found {len(files)} files.")
    
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    documents = []
    for idx, fpath in enumerate(files):
        # Extract domain from filename (e.g. Finance_...)
        domain = fpath.name.split("_")[0].lower()
        
        try:
            content = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = fpath.read_text(encoding="latin-1")
            
        # Parse structure (Title, Source, Body)
        # Expected format:
        # Title
        # [Title]
        # Source
        # [Source]
        # Body
        # [Body]
        
        parts = re.split(r'(?:^|\n)(Title|Source|Body)\n', content, flags=re.IGNORECASE)
        # Handle cases where "Title" might be the first line
        if len(parts) < 2:
             # Fallback if no explicit markers
             title = fpath.stem
             source = "Unknown"
             body = content
        else:
            # Reconstruct dictionary from parts
            data = {}
            for i in range(1, len(parts), 2):
                key = parts[i].lower()
                val = parts[i+1].strip()
                data[key] = val
            
            title = data.get("title", "")
            source = data.get("source", "")
            body = data.get("body", "")
            
        # Create segments
        segments = []
        doc_id = f"DOC_{idx+1:05d}"
        
        # Body segments
        body_chunks = segment_text(body)
        for b_idx, chunk in enumerate(body_chunks):
            segments.append({
                "id": f"{doc_id}_{b_idx+1:04d}",
                "text": chunk,
                "label": "Human",
                "distortion_type": "none",
                "difficulty": "none",
                "word_count": len(chunk.split()),
                "domain": domain
            })
            
        doc_obj = {
            "doc_id": doc_id,
            "source_file": fpath.name,
            "domain": domain,
            "title": title,
            "source": source,
            "total_segments": len(segments),
            "segments": segments
        }
        documents.append(doc_obj)
        
        if (idx+1) % 100 == 0:
            print(f"  Processed {idx+1}/{len(files)}...")

    print(f"Writing to {OUTPUT_PATH}")
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            
    print("Done!")

if __name__ == "__main__":
    main()
