"""
Generate temperature-varied datasets via Ollama.

Reads the base human-only dataset, selects 30% of segments to distort,
generates AI content with different temperature/top-p configurations,
and saves one JSONL per temperature.

Usage:
    python generate_datasets.py                   # Generate all 3 datasets
    python generate_datasets.py --subset 5        # Test with 5 documents
    python generate_datasets.py --force           # Regenerate even if exists
"""
import sys, os, json, time, re, random, argparse, requests
from pathlib import Path
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, OLLAMA_URL, OLLAMA_MODEL, SEED, DISTORTION_TYPES
from run_safe import SafeState, log_experiment, atomic_run

# ── Distortion prompts ──
DISTORTIONS = {
    "fabrication": {
        "ar": "اختراع معلومات", "en": "Fabrication",
        "prompt": "أعد صياغة الجملة التالية مع إضافة إحصائية أو ادعاء مخترع وغير حقيقي. اجعل الإضافة تبدو مقنعة لكنها كاذبة تماماً.",
        "difficulty": "hard"
    },
    "exaggeration": {
        "ar": "مبالغة", "en": "Exaggeration",
        "prompt": "أعد صياغة الجملة التالية مع المبالغة في الأرقام أو الأهمية بشكل كبير. ضخّم الادعاءات دون تغيير الموضوع الأساسي.",
        "difficulty": "medium"
    },
    "false_attribution": {
        "ar": "نسب زائف", "en": "False Attribution",
        "prompt": "أعد صياغة الجملة التالية مع نسب بعض الادعاءات إلى مؤسسة أو باحث وهمي غير موجود. اجعل المصدر يبدو حقيقياً.",
        "difficulty": "hard"
    },
    "transition_overuse": {
        "ar": "إفراط في الروابط", "en": "Transition Overuse",
        "prompt": "أعد صياغة الجملة التالية مع إضافة روابط وعبارات انتقالية مفرطة مثل: وبالتالي، ومن ثم، وعليه، وفي هذا السياق، ومن الجدير بالذكر.",
        "difficulty": "easy"
    },
    "formal_intro": {
        "ar": "مقدمة رسمية مصطنعة", "en": "Formal Intro",
        "prompt": "أعد صياغة الجملة التالية مع إضافة مقدمة رسمية مصطنعة وجامدة في البداية مثل: في إطار هذا السياق المهم، تجدر الإشارة إلى أن...",
        "difficulty": "easy"
    },
    "misleading_simplification": {
        "ar": "تبسيط مضلل", "en": "Misleading Simplification",
        "prompt": "أعد صياغة الجملة التالية مع تبسيط الفكرة بشكل مضلل. احذف شروطاً أو تفاصيل مهمة بحيث يتغير المعنى الأصلي.",
        "difficulty": "medium"
    },
    "false_causation": {
        "ar": "سببية زائفة", "en": "False Causation",
        "prompt": "أعد صياغة الجملة التالية مع إضافة علاقة سببية مخترعة بين أحداث أو مفاهيم لا علاقة سببية بينها في الواقع.",
        "difficulty": "hard"
    },
}

SYSTEM_PROMPT = """أنت مساعد متخصص في إعادة صياغة الجمل العربية الأكاديمية.
قواعد صارمة:
1. اكتب بالعربية الفصحى فقط
2. لا تضف أي نص بلغة أخرى
3. لا تكتب تعليقات أو شروحات — فقط الجملة المعاد صياغتها
4. حافظ على نفس الطول تقريباً (±30%)
5. لا تبدأ بـ 'بالطبع' أو 'إليك' أو أي عبارة تمهيدية"""

AI_RATIO = 0.45


def quality_check(original, generated):
    if not generated:
        return False, "empty"
    non_arabic = re.findall(r'[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]', generated)
    if non_arabic:
        return False, "non_arabic"
    leak_phrases = ["أعد صياغة", "النص الأصلي:", "النص المعاد"]
    for phrase in leak_phrases:
        if generated.strip().startswith(phrase):
            return False, "prompt_leakage"
    orig_words = len(original.split())
    gen_words = len(generated.split())
    if orig_words > 0:
        ratio = gen_words / orig_words
        if ratio < 0.4 or ratio > 2.5:
            return False, f"bad_ratio_{ratio:.1f}"
    arabic_chars = len(re.findall(r'[\u0600-\u06FF]', generated))
    if len(generated) > 0 and arabic_chars / len(generated) < 0.5:
        return False, "low_arabic"
    return True, "ok"


def generate_text(original_text, prompt, temperature, top_p, max_retries=10):
    full_prompt = f"{prompt}\n\nالجملة الأصلية:\n{original_text}\n\nالجملة المعاد صياغتها:"
    for attempt in range(max_retries):
        try:
            response = requests.post(OLLAMA_URL, json={
                "model": OLLAMA_MODEL,
                "prompt": full_prompt,
                "system": SYSTEM_PROMPT,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_predict": 256,
                    "seed": SEED + attempt,
                }
            }, timeout=180) # Increased timeout for slow generations
            if response.status_code == 200:
                return response.json()["response"].strip()
            
            # Backoff if server is busy (e.g. 429 or 503)
            wait_time = (attempt + 1) * 5
            print(f"      [Ollama] Busy/Error {response.status_code}. Retrying in {wait_time}s...")
            time.sleep(wait_time)
            
        except (requests.Timeout, requests.ConnectionError):
            wait_time = (attempt + 1) * 10
            print(f"      [Ollama] Timeout/Connection error. Retrying in {wait_time}s...")
            time.sleep(wait_time)
        except Exception as e:
            print(f"      [Ollama] Unexpected error: {e}. Retrying...")
            time.sleep(5)
    return None


def generate_one_dataset(source_docs, temp_cfg, force=False):
    """Generate one JSONL dataset for a given temperature config."""
    temp_name = temp_cfg["name"]
    temp_val = temp_cfg["temp"]
    top_p = temp_cfg["top_p"]
    output_path = temp_cfg["output"]

    # Removed aggressive skip to allow SafeState-based resumption

    state = SafeState(f"generate_{temp_name}")
    if force:
        state.clear()
        if output_path.exists():
            output_path.unlink()
    else:
        state.load()

    mode = "a" if (state.completed and output_path.exists() and not force) else "w"
    out_file = open(output_path, mode, encoding="utf-8")
    
    total_ai = 0
    total_human = 0

    if mode == "a":
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    for s in d.get("segments", []):
                        if s.get("label") == "AI":
                            total_ai += 1
                        else:
                            total_human += 1

    for doc_idx, doc in enumerate(source_docs):
        doc_id = doc["doc_id"]
        if state.is_done(doc_id):
            continue

        print(f"  [{temp_name}] Document {doc_idx+1}/{len(source_docs)}: {doc_id}")
        state.current = doc_id

        # Use fresh copy for each temperature run
        segments = [s.copy() for s in doc["segments"]]

        # ── Deterministic selection ──
        # We use SEED + doc_index to ensure the SAME segments are picked for AI
        # across different temperature runs (low, medium, high)
        random.seed(SEED + doc_idx)
        
        n_segs = len(segments)
        # Segment 0 is usually Title/Source, let's keep it Human most of the time
        # or just treat it as a regular segment.
        n_ai = max(1, int(n_segs * AI_RATIO))
        ai_indices = set(random.sample(range(n_segs), min(n_ai, n_segs)))

        dist_counter = Counter()
        ai_count = fail_count = 0

        for seg_idx, seg in enumerate(segments):
            if seg_idx not in ai_indices:
                seg["label"] = "Human"
                continue

            original = seg["text"]

            # Pick distortion type (rotate for balance, but deterministic per doc)
            # We use a secondary seed for distortion type choice
            dt_seed = SEED + doc_idx + seg_idx
            dt_random = random.Random(dt_seed)
            dist_type = dt_random.choice(DISTORTION_TYPES)

            dist_info = DISTORTIONS[dist_type]
            generated = generate_text(original, dist_info["prompt"], temp_val, top_p)
            passed, reason = quality_check(original, generated)

            if passed:
                seg["text"] = generated
                seg["label"] = "AI"
                seg["distortion_type"] = dist_type
                seg["distortion_ar"] = dist_info["ar"]
                seg["distortion_en"] = dist_info["en"]
                seg["difficulty"] = dist_info["difficulty"]
                seg["original_text"] = original
                seg["generation_failed"] = False
                ai_count += 1
            else:
                seg["generation_failed"] = True
                seg["distortion_type"] = "none"
                seg["original_text"] = original
                fail_count += 1

        doc_copy = doc.copy()
        doc_copy["segments"] = segments
        doc_copy["ai_segments"] = ai_count
        doc_copy["human_segments"] = n_segs - ai_count
        doc_copy["ai_ratio_actual"] = ai_count / n_segs if n_segs > 0 else 0
        doc_copy["generation_failures"] = fail_count

        # Context
        for i, seg in enumerate(segments):
            seg["context_before"] = segments[i-1]["text"][:100] if i > 0 else ""
            seg["context_after"] = segments[i+1]["text"][:100] if i < len(segments)-1 else ""

        out_file.write(json.dumps(doc_copy, ensure_ascii=False) + "\n")
        out_file.flush()

        total_ai += ai_count
        total_human += (n_segs - ai_count)

        state.mark_completed(doc_id)
        state.save()

        pct = (doc_idx + 1) / len(source_docs) * 100
        print(f"    {pct:.0f}% | AI={ai_count} failed={fail_count}")

    out_file.close()

    print(f"\n  [DONE] {output_path.name}: {total_ai} AI + {total_human} Human")

    state.metadata["status"] = "completed"
    state.save()


def main():
    parser = argparse.ArgumentParser(description="Generate temperature-varied datasets")
    parser.add_argument("--force", action="store_true", help="Regenerate existing datasets")
    parser.add_argument("--subset", type=int, default=None, help="Process only N documents")
    args = parser.parse_args()

    # Check source
    src_path = DATA_DIR / "dataset_human.jsonl"
    if not src_path.exists():
        print(f"Source not found: {src_path}")
        print("Run src/preprocess_raw.py first.")
        return

    print(f"Loading source dataset: {src_path.name}...")
    source_docs = []
    with open(src_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                source_docs.append(json.loads(line))
    
    if args.subset:
        print(f"  [SUBSET] Using only first {args.subset} documents.")
        source_docs = source_docs[:args.subset]
    
    print(f"  {len(source_docs)} documents loaded")

    # Generate all 3 temperatures
    configs = [
        {"name": "low",    "temp": 0.1, "top_p": 0.5, "output": DATA_DIR / "dataset_temp_low.jsonl"},
        {"name": "medium", "temp": 0.7, "top_p": 0.9, "output": DATA_DIR / "dataset_temp_medium.jsonl"},
        {"name": "high",   "temp": 1.5, "top_p": 1.0, "output": DATA_DIR / "dataset_temp_high.jsonl"},
    ]

    for cfg in configs:
        print(f"\n{'='*60}")
        print(f"  Generating: {cfg['name']} (T={cfg['temp']}, top-p={cfg['top_p']})")
        print(f"{'='*60}")
        atomic_run(lambda c=cfg, d=source_docs, f=args.force: generate_one_dataset(d, c, f),
                    f"generate_{cfg['name']}")

    print("\nAll datasets processed.")


if __name__ == "__main__":
    main()
