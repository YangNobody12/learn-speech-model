# Learn Speech Model — เรียนรู้และทดลองโมเดลเสียง

รวมสคริปต์ทดลอง **Moshi-style** และ **SpeechGPT-style** สำหรับศึกษาการสร้างระบบสนทนาด้วยเสียงภาษาไทย ใช้เพื่อเรียนรู้และทดสอบเท่านั้น ยังไม่ใช่ระบบพร้อมใช้งานจริง และไม่ใช่ repository ทางการของโครงการต้นฉบับ

## สองแนวทางต่างกันอย่างไร

| หัวข้อ | Moshi-style ในโปรเจกต์นี้ | SpeechGPT-style ในโปรเจกต์นี้ |
| --- | --- | --- |
| แนวคิด | รับเสียงผู้ใช้และทำนายข้อความกับเสียง AI ตามเฟรมเวลา | แปลงเสียงเป็นโทเคน แล้วให้ LLM เรียนรู้งานหลายรูปแบบ |
| โมเดลภาษา | Qwen2.5 หรือ Qwen2.5-Omni ตามรุ่น | Qwen2.5-1.5B-Instruct + LoRA |
| ตัวแปลงเสียง | Mimi 24 kHz, ใช้ 8 codebooks | SNAC 24 kHz, เรียงโทเคน 3 ระดับ |
| การสร้างเสียง | Temporal backbone และ Depth Transformer | สร้างโทเคนเสียงต่อเนื่องแบบ autoregressive |
| งานทดลอง | สนทนาเสียงสองช่องตามเวลา | ASR, TTS, ตอบคำถามจากเสียง และ Chain-of-Modality |
| ข้อจำกัด | จำลองสตรีมจากไฟล์ ยังไม่มีแอปไมโครโฟนสด | ประมวลผลเป็นท่อน ยังไม่มี full-duplex สด |

Moshi ต้นฉบับเป็นกรอบสนทนาด้วยเสียงแบบ full-duplex ที่ใช้ Mimi ([ต้นฉบับ](https://github.com/kyutai-labs/moshi)) ส่วน SpeechGPT ศึกษาความสามารถสนทนาข้ามข้อความและเสียง ([ต้นฉบับ](https://github.com/0nutation/SpeechGPT)) โค้ดชุดนี้ดัดแปลงแนวคิดมาใช้กับ Qwen จึงไม่ใช่การทำซ้ำงานวิจัยที่ยืนยันผลแล้ว

## เริ่มต้น

ใช้ Linux และ Python 3.10 ขึ้นไปสำหรับเครื่องฝึก เลือกติดตั้ง PyTorch ที่ตรงกับ CUDA ของเครื่องก่อนติดตั้งรายการที่เหลือ สคริปต์ฝึกต้องใช้ NVIDIA GPU; รุ่น Omni/v3 ตั้งต้นสำหรับเครื่องระดับ A100/H100 80 GB และไม่ได้รับประกันว่าจะรันได้บน GPU ขนาดเล็ก

```bash
git clone https://github.com/YangNobody12/learn-speech-model.git
cd learn-speech-model
python3 -m venv .venv
source .venv/bin/activate
# ติดตั้ง PyTorch ให้ตรงกับเครื่องตาม https://pytorch.org/get-started/locally/
python -m pip install -r requirements.txt
python tools/check_source.py
```

`requirements.txt` เป็นรายการแพ็กเกจเริ่มต้น ยังไม่ใช่ lockfile ของสภาพแวดล้อมที่ทดสอบ GPU แล้ว API ของ Transformers/PEFT อาจแตกต่างตามรุ่น หากรันสำเร็จให้บันทึกเวอร์ชันด้วย `python -m pip freeze > requirements-tested.txt` ของเครื่องทดลองนั้น

## เลือกคู่มือ

- [Moshi-style: ข้อมูลเสียง เฟรมเวลา และการฝึก](docs/moshi-th.md)
- [SpeechGPT-style: โทเคนเสียงและ Chain-of-Modality](docs/speechgpt-th.md)
- [รูปแบบข้อมูลและการประเมินผล](docs/data-and-evaluation-th.md)

## ไฟล์สำคัญ

แยกสคริปต์ตามโมเดลและหน้าที่ โดยรันคำสั่งจากโฟลเดอร์หลักของ repository:

```text
learn-speech-model/
├── scripts/
│   ├── moshi/             # ฝึก เตรียม cache และประเมิน Moshi-style ทุกรุ่น
│   ├── speechgpt/         # ฝึก SpeechGPT-style รุ่นเริ่มต้นและรุ่นแบ่ง validation
│   └── data/              # สร้างเสียง stereo และแปลงเป็นข้อมูล SpeechGPT
├── thai_duplex_dataset/   # บทสนทนาตัวอย่างและข้อมูล stereo ที่สร้างขึ้น
├── thai_speechgpt_dataset/ # ข้อมูล SpeechGPT ที่สร้างขึ้นเมื่อรันสคริปต์
├── docs/                  # คู่มือภาษาไทย
└── tools/                 # เครื่องมือตรวจซอร์สโค้ด
```

สคริปต์สร้างข้อมูลเขียนผลลงโฟลเดอร์ข้อมูลด้านบนเสมอ แม้เรียกจากไดเรกทอรีอื่น ส่วนโฟลเดอร์ `thai_speechgpt_dataset/` จะถูกสร้างเมื่อรันตัวแปลงข้อมูลครั้งแรก ไฟล์ข้อมูลที่สร้างขึ้นถูกละเว้นจาก Git ตาม `.gitignore`

| ไฟล์ | หน้าที่ |
| --- | --- |
| `scripts/moshi/train_qwen_moshi_vast.py` | รุ่นเริ่มต้น Qwen + Mimi + Depformer สำหรับชุดข้อมูลขนาดเล็ก |
| `scripts/moshi/train_qwen_moshi_500_vast.py` | รุ่นทดลองชุดข้อมูล stereo ขนาดใหญ่ขึ้น มี validation |
| `scripts/moshi/train_qwen_moshi_v2_vast.py` | รุ่นต่อยอดของการทดลอง Qwen-Moshi |
| `scripts/moshi/train_qwen_moshi_v3_vast.py` | รุ่นสองภาษา ใช้ cache และฝึกสองช่วง |
| `scripts/moshi/prepare_bilingual_tokens_v3.py` | เตรียม cache สำหรับรุ่น v3 |
| `scripts/moshi/train_qwen25_omni_moshi_vast.py` | รุ่นผสม Qwen2.5-Omni กับน้ำหนัก Depformer ของ Moshi |
| `scripts/moshi/prepare_omni3b_moshi_cache.py` | เตรียม Mimi codes, audio embeddings และน้ำหนัก Depformer |
| `scripts/moshi/eval_omni3b_moshi_vast.py` | ประเมิน checkpoint ของรุ่น Omni จาก validation cache |
| `scripts/speechgpt/train_speechgpt_vast.py` | รุ่นเริ่มต้น Qwen + SNAC + LoRA |
| `scripts/speechgpt/train_speechgpt_500_vast.py` | สร้างงานฝึกจาก stereo โดยแบ่ง train/validation ตามบทสนทนา |
| `scripts/data/` | สคริปต์สร้างเสียงและแปลงข้อมูลสำหรับทั้งสองแนวทาง |
| `thai_duplex_dataset/` | ตัวอย่างบทสนทนาและข้อมูลเสียงที่สร้างขึ้น |
| `thai_speechgpt_dataset/` | ข้อมูลฝึกและเสียงที่สร้างสำหรับ SpeechGPT-style |

ชื่อไฟล์ที่มี `500` เป็นชื่อรุ่นการทดลองเดิม ไม่ได้หมายความว่า repository นี้มีข้อมูล 500 บทสนทนา มีเพียงตัวอย่างข้อความสังเคราะห์ 3 บทสนทนาให้เริ่มสร้างข้อมูลเอง

## สถานะการตรวจสอบ

ตรวจไวยากรณ์ Python, JSON ตัวอย่าง และลิงก์ไฟล์ภายในด้วย `python tools/check_source.py` ได้โดยไม่โหลดโมเดล การตรวจนี้ไม่ได้ยืนยันความเข้ากันได้ของแพ็กเกจ คุณภาพเสียง การใช้ VRAM หรือความเร็ว และยังไม่ได้ฝึกหรือประเมินบน GPU ใหม่จาก repository นี้

ไฟล์สคริปต์เดิมบางส่วนมีคำอธิบายภาษาอังกฤษและตัวเลขเป้าหมายการทดลอง ตัวเลขเหล่านั้นไม่ใช่ผล benchmark ที่รับรอง โดยเฉพาะคำว่า “bit-for-bit” ในรุ่น Omni ยังไม่มีการทดสอบเทียบกับ implementation ต้นฉบับในชุดเผยแพร่นี้

## ข้อมูลและสิทธิ์การใช้งาน

เก็บเฉพาะซอร์สโค้ดและคำอธิบาย ไม่รวม `.env`, API keys, น้ำหนักโมเดล, cache, ZIP ชุดข้อมูล หรือไฟล์เสียงผลทดลอง ต้องเตรียมข้อมูลและสิทธิ์เข้าถึงเอง ใช้เฉพาะเสียงที่มีสิทธิ์นำมาทดลอง และตรวจเงื่อนไขของโมเดล ชุดข้อมูล และบริการสังเคราะห์เสียงแต่ละแหล่งก่อนใช้ต่อ โครงการนี้ยังไม่ได้กำหนดใบอนุญาตรวมแทนสิทธิ์ของส่วนประกอบเหล่านั้น

