# ทดลองแนวทาง Moshi

## หลักการ

Mimi แปลงเสียงเป็นรหัสหลาย codebooks สคริปต์นี้ใช้เสียง 24 kHz และเฟรม 12.5 Hz หรือประมาณ 80 มิลลิวินาทีต่อเฟรม ฝั่ง Qwen เรียนรู้ความสัมพันธ์ตามเวลา ส่วน Depformer ทำนายรหัสเสียงภายในเฟรม การมีสองช่องช่วยแทนเสียง AI กับผู้ใช้ที่พูดทับกันได้

รุ่นพื้นฐานใช้ Qwen + LoRA และฝึก Depformer เพิ่มเอง จึงไม่ได้โหลด Moshi เต็มโมเดล รุ่น Omni แยกโหลดส่วน Depformer ของ Moshi มาเชื่อมกับ Qwen2.5-Omni โดยต้องตรวจสอบความเข้ากันได้และผลจริงอีกครั้ง อ่านแนวคิดต้นฉบับได้ที่ [Moshi](https://github.com/kyutai-labs/moshi)

## ทดลองรุ่นเริ่มต้น

สร้างเสียงจากตัวอย่าง 3 บทสนทนาด้วย Edge-TTS ซึ่งต้องใช้อินเทอร์เน็ต แล้วบีบอัดโดยรักษาโฟลเดอร์ `thai_duplex_dataset` ไว้ใน ZIP:

```bash
python scripts/data/build_duplex_dataset.py
python -m zipfile -c /tmp/thai_duplex_dataset.zip thai_duplex_dataset
WORK_DIR="$PWD/runs/moshi-toy" \
DATASET_ZIP=/tmp/thai_duplex_dataset.zip \
NUM_EPOCHS=1 \
python scripts/moshi/train_qwen_moshi_vast.py
```

หนึ่ง epoch มีไว้ตรวจเส้นทางการทำงาน ไม่คาดหวังเสียงพูดที่มีคุณภาพจากข้อมูลเพียง 3 บทสนทนา รุ่นเริ่มต้นมีการสร้างเสียงจากข้อมูลที่ใช้ฝึก จึงใช้วัดความสามารถกับข้อมูลใหม่ไม่ได้ ผลอยู่ใน `runs/moshi-toy/outputs/`

## รุ่น 500 และ v2

จัด ZIP ที่มี `data_stereo/dialogue_*.wav` และ JSON คู่กันไว้ที่ระดับบนสุด รุ่นเหล่านี้แบ่ง validation ตาม `VAL_COUNT` ซึ่งค่าเริ่มต้นคือ 25 ต้องมีข้อมูลมากกว่านั้น สำหรับข้อมูลทดลองขนาดเล็กให้กำหนด `VAL_COUNT=1` และตรวจว่ามีทั้ง train/validation จริง

```bash
python -m zipfile -c /tmp/data_stereo.zip thai_duplex_dataset/data_stereo
WORK_DIR="$PWD/runs/moshi-v2" \
DATASET_ZIP=/tmp/data_stereo.zip \
VAL_COUNT=1 NUM_EPOCHS=1 BATCH_SIZE=1 \
python scripts/moshi/train_qwen_moshi_v2_vast.py
```

## รุ่น v3 สองภาษา

ต้องเตรียม repository ชุดข้อมูลภาษาไทยที่โครงสร้างตรงกับฟังก์ชันโหลดข้อมูลใน `scripts/moshi/prepare_bilingual_tokens_v3.py` โครงสร้างเฉพาะนี้ไม่ใช่ตัวอย่าง 3 บทสนทนาด้านบน สคริปต์ยังโหลดชุดภาษาอังกฤษและอาจใช้พื้นที่กับเวลามาก ค่า `TARGET_EN_SPOKENWOZ_HOURS=0` ข้ามเป้าหมาย SpokenWOZ แต่ไม่ได้ปิดการโหลดแหล่งภาษาอังกฤษอื่น

```bash
# แทนค่าด้วย repository ที่คุณมีสิทธิ์และจัดโครงสร้างตรงกับ loader
export TH_REPO_ID="YOUR_ACCOUNT/YOUR_THAI_DATASET"
# หากเป็นชุดข้อมูล private ให้กำหนด HF_TOKEN ใน environment ของเครื่องเอง
WORK_DIR="$PWD/runs/v3-data" python scripts/moshi/prepare_bilingual_tokens_v3.py
DATA_DIR="$PWD/runs/v3-data" OUTPUT_DIR="$PWD/runs/v3-output" \
STAGE1_EPOCHS=1 STAGE2_EPOCHS=1 SAMPLES_PER_EPOCH=12 \
BATCH_SIZE=1 GRAD_ACCUM=1 python scripts/moshi/train_qwen_moshi_v3_vast.py
```

## รุ่น Qwen2.5-Omni + Moshi Depformer

ขั้นเตรียมข้อมูลดาวน์โหลด checkpoint ต้นทางของ Moshi เพื่อแยกน้ำหนักที่ใช้ และสร้าง audio embedding cache ต้องเตรียมพื้นที่สำหรับโมเดลต้นทางเต็มไฟล์รวมถึง cache และต้องมีสิทธิ์ดาวน์โหลดทุกแหล่ง รุ่นนี้ยังไม่ได้รับรองการเทียบผลกับ Moshi ต้นฉบับ

```bash
export TH_REPO_ID="YOUR_ACCOUNT/YOUR_THAI_DATASET"
WORK_DIR="$PWD/runs/omni-data" python scripts/moshi/prepare_omni3b_moshi_cache.py
DATA_DIR="$PWD/runs/omni-data" OUTPUT_DIR="$PWD/runs/omni-output" \
STAGE_A_EPOCHS=1 STAGE_B_EPOCHS=1 SAMPLES_PER_EPOCH=8 \
BATCH_SIZE=1 GRAD_ACCUM=1 python scripts/moshi/train_qwen25_omni_moshi_vast.py
DATA_DIR="$PWD/runs/omni-data" OUTPUT_DIR="$PWD/runs/omni-output" \
python scripts/moshi/eval_omni3b_moshi_vast.py
```

เครื่องมือประเมินอ่าน `best_stageB_thai.pt` และ `meta_val.pt` พร้อมไฟล์ mmap จากการฝึกและเตรียมข้อมูลชุดเดียวกัน ต้องใช้ค่ารูปแบบโมเดลและ `LORA_RANK` ให้ตรงกัน การตั้งจำนวนตัวอย่างน้อยมีไว้ตรวจการทำงานของโค้ด ไม่ใช่การประเมินคุณภาพเต็มรูปแบบ

