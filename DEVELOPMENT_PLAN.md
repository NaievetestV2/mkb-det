# DEVELOPMENT_PLAN.md — แผนพัฒนา

| Phase | งาน | ผลลัพธ์ | สถานะ |
|---|---|---|---|
| 1 | อ่านรายงาน 41 หน้า, ตรวจ workspace, ตรวจรุ่นแพ็กเกจบน PyPI, ทดลอง MediaPipe จริง | PROJECT_ANALYSIS / REQUIREMENTS / TECHNICAL_SPECIFICATION / DEVELOPMENT_PLAN | ✅ |
| 2 | ออกแบบสถาปัตยกรรม, โมดูล, data flow, error handling, กลยุทธ์ทดสอบ | TECHNICAL_SPECIFICATION.md | ✅ |
| 3.1 | แกนตรรกะ: config, geometry, filters, timing, commands | `gesturectl/*.py` | ✅ |
| 3.2 | HandControl / FaceControl ตามตาราง 6–7 + การแก้ C3/C5/C6 | | ✅ |
| 3.3 | Executor + backends, keyboard layouts, VirtualKeyboard | | ✅ |
| 3.4 | Detector, Camera, Overlay, Pipeline, App, main.py | | ✅ |
| 3.4b | รองรับ Windows / macOS / Linux (ผู้ใช้ขอเพิ่ม): platform_support, พรีวิวใน Tk, x11_typer | | ✅ |
| 3.5 | tools: download_models, benchmark | | ✅ |
| 4 | unit / regression / integration / functional (MediaPipe จริง) / GUI (Xvfb) / performance | `tests/`, TEST_REPORT.md — 139 ผ่าน | ✅ |
| 5 | README (คู่มือ), TEST_REPORT, DEVELOPMENT_LOG | | ✅ |
| 6 (ผู้จัดทำ) | ทดสอบบน Windows/macOS จริง, ทดลองกับเว็บแคม + ผู้ใช้จริง, เติมตาราง 11–16 | – | ⏳ นอกขอบเขต container |

## ลำดับความสำคัญ
1. ความถูกต้องตามตาราง 6–7 (วัตถุประสงค์ข้อ 1–2)
2. ความปลอดภัยการสั่งงาน (ไม่คลิกเอง, ปล่อยปุ่มเสมอ)
3. เครื่องมือให้ผู้จัดทำเก็บผลทดลองเอง (วัตถุประสงค์ข้อ 3) — benchmark, dry-run, config

## ความเสี่ยง
| ความเสี่ยง | ผลกระทบ | การลด |
|---|---|---|
| ทดสอบบน Windows/macOS จริงไม่ได้ | ส่วน no-activate / DPI / สิทธิ์ อาจมีปัญหา | แยกไว้ใน `platform_support.py`, รายการตรวจด้วยมือใน TEST_REPORT §7 |
| ไม่มีเว็บแคม | ไม่รู้ FPS/ความแม่นยำจริง | ใช้ภาพจริงของ MediaPipe + benchmark; ระบุชัดว่าตัวเลขเป็นของ container |
| ค่าเกณฑ์ไม่เหมาะกับผู้ใช้แต่ละคน | จำแนกพลาด | config JSON + `--dry-run` แสดงค่า R/EAR/MAR บนจอ |
