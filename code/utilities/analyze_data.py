"""Quick dataset analysis script."""
import json, os

data_dir = r"C:\Users\dell\Desktop\ppfe\data"

for fname in sorted(os.listdir(data_dir)):
    if not fname.endswith(".jsonl"):
        continue
    path = os.path.join(data_dir, fname)
    size_mb = os.path.getsize(path) / 1024 / 1024
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    
    n_docs = len(docs)
    total_segs = sum(len(d.get("segments", [])) for d in docs)
    ai_segs = sum(1 for d in docs for s in d.get("segments", []) if s.get("label") == "AI")
    human_segs = total_segs - ai_segs
    
    dist_types = {}
    difficulties = {}
    for d in docs:
        for s in d.get("segments", []):
            dt = s.get("distortion_type", "")
            if dt and dt != "none":
                dist_types[dt] = dist_types.get(dt, 0) + 1
            diff = s.get("difficulty", "")
            if diff:
                difficulties[diff] = difficulties.get(diff, 0) + 1
    
    print(f"{'='*60}")
    print(f"  {fname} ({size_mb:.2f} MB)")
    print(f"{'='*60}")
    print(f"  Documents:      {n_docs}")
    print(f"  Total segments: {total_segs}")
    print(f"  AI segments:    {ai_segs} ({ai_segs/total_segs*100:.1f}%)" if total_segs > 0 else "  AI segments: 0")
    print(f"  Human segments: {human_segs} ({human_segs/total_segs*100:.1f}%)" if total_segs > 0 else "  Human segments: 0")
    
    if dist_types:
        print(f"\n  Distortion types:")
        for dt, count in sorted(dist_types.items(), key=lambda x: -x[1]):
            print(f"    {dt:30} {count:5}")
    
    if difficulties:
        print(f"\n  Difficulty levels:")
        for diff, count in sorted(difficulties.items()):
            print(f"    {diff:10} {count:5}")
    
    # Sample segment lengths
    if docs:
        seg_lens = [len(s.get("text", "").split()) for d in docs for s in d.get("segments", [])]
        if seg_lens:
            print(f"\n  Segment length (words): min={min(seg_lens)}, max={max(seg_lens)}, avg={sum(seg_lens)/len(seg_lens):.0f}")
    
    print()
