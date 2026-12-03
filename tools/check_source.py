"""ตรวจไวยากรณ์ ตัวอย่าง JSON และลิงก์ Markdown ภายใน โดยไม่โหลดโมเดล"""
import ast
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
scripts = sorted(root.rglob("*.py"))
scripts = [p for p in scripts if not any(x in {".venv", "venv", ".git"} for x in p.parts)]
for path in scripts:
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
dialogues = json.loads((root / "thai_duplex_dataset/dialogues.json").read_text(encoding="utf-8"))
assert len(dialogues) >= 2
assert len({d["id"] for d in dialogues}) == len(dialogues)
for dialogue in dialogues:
    assert dialogue["persona"] and dialogue["turns"]
    for turn in dialogue["turns"]:
        assert turn["speaker"] in {"SPEAKER_MAIN", "SPEAKER_USER"}
        assert turn["text"] and turn["gap"] >= 0
for path in root.rglob("*.md"):
    # ตรวจตำแหน่งคำสั่งในคู่มือหลังแยกโฟลเดอร์สคริปต์
    for script in re.findall(r"\bpython(?:3)?\s+((?:scripts|tools)/[\w/.-]+\.py)", path.read_text(encoding="utf-8")):
        assert (root / script).is_file(), (path, script)
    for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
        if not target.startswith(("http://", "https://", "#")):
            assert (path.parent / target.split("#", 1)[0]).exists(), (path, target)
print(f"ผ่าน: Python {len(scripts)} ไฟล์, JSON {len(dialogues)} บทสนทนา และลิงก์ไฟล์ภายใน")
print("การตรวจนี้ไม่ได้รันการฝึกหรือ inference บน GPU")
