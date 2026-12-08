"""Make a small TEST batch from train.txt (never from test.txt).
Usage: python tools/make_test_batch.py train.txt data/batch_test.csv [rows]
Do NOT name it batch_01.csv - the grader uses that name."""
import random, sys
src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
lines = [l.strip() for l in open(src) if l.strip()]
random.Random(1).shuffle(lines)
with open(dst, "w", newline="") as f:
    f.write("image_id,label\n")
    for r in lines[:n]:
        f.write(f"{r},{r.split('/')[0]}\n")
print("wrote", dst, n, "rows")
