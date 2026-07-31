"""Quick script to compute AI ratios per dataset."""
import json, os

data_dir = r"C:\Users\PC\Desktop\PFE_2026_Research_v2\data"

for fname in sorted(os.listdir(data_dir)):
    if not fname.endswith(".jsonl"):
        continue
    path = os.path.join(data_dir, fname)
    total_segs = 0
    ai_segs = 0
    human_segs = 0
    total_docs = 0
    total_failures = 0
    
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            total_docs += 1
            total_failures += doc.get("generation_failures", 0)
            for seg in doc.get("segments", []):
                total_segs += 1
                if seg.get("label") == "AI":
                    ai_segs += 1
                else:
                    human_segs += 1
    
    ratio = ai_segs / total_segs * 100 if total_segs > 0 else 0
    print(f"\n{'='*50}")
    print(f"  {fname}")
    print(f"{'='*50}")
    print(f"  Documents:          {total_docs}")
    print(f"  Total segments:     {total_segs}")
    print(f"  AI segments:        {ai_segs}")
    print(f"  Human segments:     {human_segs}")
    print(f"  AI ratio:           {ratio:.2f}%")
    print(f"  Generation failures:{total_failures}")
