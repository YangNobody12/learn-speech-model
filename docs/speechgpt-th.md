# ทดลองแนวทาง SpeechGPT

## หลักการ

แปลงคลื่นเสียงเป็นโทเคน SNAC แล้วเพิ่มโทเคนเสียงลงใน tokenizer ของ Qwen ฝึก LoRA พร้อม embedding และหัวทำนายที่ต้องรองรับ vocabulary ใหม่ จากนั้นถอดโทเคนที่โมเดลสร้างกลับเป็น WAV

งาน `s2s_com` ใช้ Chain-of-Modality: `[tq]` แทนข้อความที่ถอดจากคำถาม, `[ta]` แทนข้อความคำตอบ และ `[ua]` แทนโทเคนเสียงคำตอบ แนวคิดอ้างอิงจาก [SpeechGPT](https://github.com/0nutation/SpeechGPT) แต่ชุดนี้เปลี่ยนมาใช้ Qwen และ SNAC จึงไม่ใช่ checkpoint หรือสูตรฝึกของต้นฉบับ

## รุ่นเริ่มต้น

ใช้เสียง stereo จากสคริปต์สร้างข้อมูลเดียวกับฝั่ง Moshi แล้วแยกเป็นท่อนและแปลงเป็น SNAC:

```bash
python scripts/data/build_duplex_dataset.py
python scripts/data/build_speechgpt_dataset.py
python -m zipfile -c /tmp/thai_speechgpt_dataset.zip thai_speechgpt_dataset
WORK_DIR="$PWD/runs/speechgpt-toy" \
DATASET_ZIP=/tmp/thai_speechgpt_dataset.zip \
NUM_EPOCHS=1 python scripts/speechgpt/train_speechgpt_vast.py
```

ผลอยู่ใน `runs/speechgpt-toy/outputs/` มี adapter, tokenizer และผลสร้างเสียง/ข้อความ ต้องเก็บ tokenizer ที่ขยาย vocabulary ไว้คู่กับ adapter รุ่นนี้ใช้ข้อมูลฝึกในการลอง inference จึงใช้ยืนยันความสามารถกับข้อมูลใหม่ไม่ได้

## รุ่นแบ่ง train/validation

`scripts/speechgpt/train_speechgpt_500_vast.py` รับ ZIP ซึ่งมีโฟลเดอร์ `data_stereo` อยู่ระดับบนสุด สร้างตัวอย่าง ASR, TTS, s2t และ s2s_com ภายใน และแยกบทสนทนาสำหรับ validation ก่อนสร้างตัวอย่างงานย่อย

```bash
python -m zipfile -c /tmp/data_stereo.zip thai_duplex_dataset/data_stereo
WORK_DIR="$PWD/runs/speechgpt-split" \
DATASET_ZIP=/tmp/data_stereo.zip \
VAL_COUNT=1 NUM_EPOCHS=1 BATCH_SIZE=1 GRAD_ACCUM=1 \
python scripts/speechgpt/train_speechgpt_500_vast.py
```

กับข้อมูลเต็มใช้ `VAL_COUNT` ตามขนาดข้อมูลและตรวจจำนวนตัวอย่างที่พิมพ์ก่อนเริ่มฝึก หากเปลี่ยนข้อมูล ให้ใช้ `WORK_DIR` ใหม่เพื่อไม่ให้อ่าน SNAC cache จากการทดลองเก่า ตัวอย่าง 3 บทสนทนามีไว้ตรวจ pipeline เท่านั้น

## สิ่งที่ต้องสังเกต

- loss ที่ลดลงยังไม่ได้ยืนยันว่าเสียงฟังรู้เรื่อง ต้องฟัง WAV และตรวจข้อความด้วย
- `MAX_LENGTH` จำกัดความยาวรวมของ prompt และคำตอบ หากตั้งน้อยอาจตัดคำตอบหรือโทเคนเสียง
- ลำดับโทเคน SNAC ต้องตรงกันทั้ง encode และ decode และต้องได้รหัสครบตามสัดส่วนแต่ละระดับ
- โมเดลสร้างเสียงเป็นท่อน วิธีนี้ยังไม่มีระบบรับไมโครโฟนและพูดแทรกแบบสด

