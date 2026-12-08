# ระบบควบคุมคอมพิวเตอร์ด้วยท่าทางใบหน้าและมือ (เมาส์และคีย์บอร์ดเสมือน)

ควบคุมเคอร์เซอร์ คลิก ลากวาง เลื่อนหน้าจอ และพิมพ์ไทย/อังกฤษ ด้วย **ท่ามือ** หรือ **ท่าใบหน้า**
ผ่านกล้องเว็บแคมตัวเดียว — Python + OpenCV + MediaPipe + pynput + Tkinter
รองรับ **Windows 10/11, macOS และ Linux (X11)**

โครงงานคอมพิวเตอร์ โรงเรียนเตรียมอุดมศึกษาพัฒนาการ ปีการศึกษา 2569 (ดูรายละเอียดใน `PROJECT_ANALYSIS.md`)

> ภาพจากกล้องประมวลผลในเครื่องเท่านั้น โปรแกรม **ไม่บันทึกและไม่ส่งภาพ** ออกภายนอก

---

## 1. ติดตั้ง (ครั้งแรก)

ต้องมี Python 3.12 หรือ 3.13 (ทดสอบแล้วทั้งสองรุ่น) และกล้องเว็บแคม

```bash
# 1) สร้าง virtual environment (แนะนำ)
python -m venv .venv
#    Windows:      .venv\Scripts\activate
#    macOS/Linux:  source .venv/bin/activate

# 2) ติดตั้งไลบรารี (mediapipe 1.2.3, opencv-contrib-python 5.1.0, pynput 1.8.2)
pip install -r requirements.txt

# 3) ดาวน์โหลดโมเดล MediaPipe ไว้ในโฟลเดอร์ models/
python tools/download_models.py
```

### เพิ่มเติมตามระบบปฏิบัติการ

| OS | ต้องทำเพิ่ม |
|---|---|
| **Windows** | ไม่มี (Tkinter มากับ Python จาก python.org) |
| **macOS** | System Settings → Privacy & Security → อนุญาต Terminal (หรือ Python) ทั้ง **Camera** และ **Accessibility** แล้วเปิด Terminal ใหม่ — ถ้าไม่อนุญาต Accessibility เมาส์จะไม่ขยับ |
| **Linux** | ต้องใช้ session แบบ **X11/Xorg** (pynput ควบคุมแอปบน Wayland ไม่ได้ — เลือก "Ubuntu on Xorg" ที่หน้า login) · ติดตั้ง Tk: `sudo apt install python3-tk` · ฟอนต์ไทย: `sudo apt install fonts-thai-tlwg` หรือ `fonts-noto` · ถ้าเปิดกล้องไม่ได้: `sudo usermod -aG video $USER` แล้ว logout |

> อย่าติดตั้ง `opencv-python` เพิ่ม — mediapipe ติดตั้ง `opencv-contrib-python` ให้แล้ว ถ้ามีทั้งสองแพ็กเกจจะเขียนทับโฟลเดอร์ `cv2` กัน

## 2. ใช้งาน

```bash
python main.py hand        # โหมดมือ
python main.py face        # โหมดใบหน้า (มองตรงกลางจอตอนเริ่ม)
```

1. จัดแสงให้สว่างจากด้านหน้า วางกล้องให้เห็นมือหรือใบหน้าเต็มกรอบ
2. ตรวจว่ามีจุดสีฟ้าบนมือ/ใบหน้าในหน้าต่าง Gesture Control
3. ใช้ท่าตามตารางด้านล่าง
4. การพิมพ์: คลิกช่องข้อความก่อน → เปิดคีย์บอร์ดเสมือน → เลื่อนเคอร์เซอร์ไปที่ปุ่มแล้วคลิกซ้าย
5. ออกจากโปรแกรม: คลิกหน้าต่าง Gesture Control แล้วกด **Esc** (หรือปิดหน้าต่าง)

### ปุ่มในหน้าต่าง Gesture Control

| ปุ่ม | หน้าที่ |
|---|---|
| `Esc` | ออก (ปล่อยปุ่มเมาส์ที่ค้างและปิดกล้องให้อัตโนมัติ) |
| `P` | หยุด/เริ่มการสั่งงานชั่วคราว (เช่น ตอนจะพักมือหรือคุยกับคนอื่น) |
| `C` | (โหมดใบหน้า) บันทึกตำแหน่งหน้าตรงใหม่ |

### ตารางท่าทาง

| คำสั่ง | โหมดมือ | โหมดใบหน้า |
|---|---|---|
| เลื่อนเคอร์เซอร์ | ชูนิ้วชี้ | หันศีรษะ |
| คลิกซ้าย | จีบโป้งกับชี้ (นาง+ก้อยเหยียด) แล้วปล่อยภายใน 0.6 วิ | หลับตาซ้ายค้าง 0.5 วิ |
| คลิกขวา | จีบโป้งกับกลาง (นาง+ก้อยเหยียด) | หลับตาขวาค้าง 0.5 วิ |
| ลากและวาง | จีบโป้งกับชี้ค้าง ≥ 0.6 วิ แล้วขยับ ปล่อยนิ้วเพื่อวาง | – |
| เลื่อนหน้าจอ | ชูนิ้วชี้+กลาง เลื่อนมือขึ้นลง | – |
| เปิด/ปิดคีย์บอร์ด | กำมือค้าง 1 วิ | อ้าปากค้าง 1 วิ |
| พัก | แบมือ | – |

ข้อควรรู้
- มือออกนอกกรอบกล้องขณะจีบ = **ยกเลิก** (ไม่คลิก) ถ้ากำลังลากอยู่จะปล่อยปุ่มให้
- ท่า **ชูนิ้วโป้ง (thumbs-up) ถูกอ่านเป็นกำมือ** — ค้าง 1 วิจะเปิด/ปิดคีย์บอร์ด
- โหมดใบหน้า: กระพริบตาปกติ (< 0.5 วิ) และหลับตาสองข้างจะไม่คลิก
- ควรพักสายตาและกล้ามเนื้อเป็นระยะ หยุดใช้ทันทีหากรู้สึกเมื่อยหรือไม่สบายตา

### ตัวเลือกบรรทัดคำสั่ง

```
python main.py hand --camera 1           # ใช้กล้องตัวที่ 2
python main.py face --dry-run            # แสดงคำสั่งในหน้าจอ แต่ไม่ขยับเมาส์จริง (ใช้ปรับค่า)
python main.py hand --no-preview         # ไม่แสดงภาพกล้อง
python main.py --write-config my.json    # สร้างไฟล์ค่าเริ่มต้นไว้แก้ไข
python main.py hand --config my.json     # ใช้ค่าเกณฑ์จากไฟล์
```

## 3. ปรับค่าเกณฑ์ให้เหมาะกับผู้ใช้

ค่าปัจจุบันแสดงบนหน้าต่างกล้อง (เช่น `pinch R index 0.24`, `EAR L 0.21 R 0.20`) ใช้ดูว่าควรตั้งค่าเท่าไร
แก้ในไฟล์ JSON (ใส่เฉพาะค่าที่ต้องการเปลี่ยน) ดูตัวอย่าง `config.example.json`

| คีย์ | ค่าเริ่มต้น | ความหมาย | ปรับเมื่อ |
|---|---|---|---|
| `pinch` | 0.35 | ระยะจีบ / ความกว้างฝ่ามือ | จีบแล้วไม่ติด → เพิ่ม · คลิกเองบ่อย → ลด |
| `ear` | 0.18 | ต่ำกว่านี้ = หลับตา | ตาเล็ก/ยิ้มแล้วคลิกเอง → ลด (เช่น 0.15) |
| `mar` | 0.50 | สูงกว่านี้ = อ้าปาก | |
| `hold_blink` | 0.5 | วินาทีหลับตาก่อนคลิก | |
| `hold_toggle` | 1.0 | วินาทีกำมือ/อ้าปากก่อนเปิดคีย์บอร์ด | |
| `hold_drag` | 0.6 | วินาทีจีบก่อนเป็นการลาก | |
| `gain` | 6.0 | อัตราขยายการหันศีรษะ | หันนิดเดียวเคอร์เซอร์ไปไกล → ลด |
| `scroll_step` | 0.03 | ระยะมือต่อการเลื่อน 1 ครั้ง (สัดส่วนความสูงภาพ) | |
| `active_margin` | 0.2 | ใช้พื้นที่กลางภาพ 20–80 % ในโหมดมือ | |
| `stable_frames` | 2 | ท่าต้องคงที่กี่เฟรมจึงนับ (1 = แบบโค้ดต้นแบบในรายงาน) | |
| `min_cutoff`, `beta` | 1.0, 0.01 | ตัวกรอง One Euro (สั่น ↔ หน่วง) | เคอร์เซอร์สั่น → ลด `min_cutoff` · หน่วง → เพิ่ม `beta` |

## 4. วัดผลสำหรับบทที่ 4 ของรายงาน

```bash
python tools/benchmark.py hand --camera 0 --seconds 30   # FPS จริงบนเครื่องที่ใช้ (ตาราง 15)
python tools/benchmark.py face --camera 0 --seconds 30
python main.py hand --dry-run                            # นับคำสั่งที่เกิดเองขณะนั่งปกติ 5 นาที (ตาราง 12)
```

## 5. แก้ปัญหา

| อาการ | วิธีแก้ |
|---|---|
| `model file not found` | `python tools/download_models.py` |
| `cannot open camera index 0` | ปิดโปรแกรมอื่นที่ใช้กล้อง, ลอง `--camera 1`, macOS: อนุญาต Camera |
| เคอร์เซอร์ไม่ขยับ (macOS) | อนุญาต Accessibility แล้วเปิด Terminal ใหม่ |
| เคอร์เซอร์ไม่ขยับ (Linux) | ต้องเป็น X11 ไม่ใช่ Wayland (`echo $XDG_SESSION_TYPE`) |
| ตำแหน่งเคอร์เซอร์เพี้ยน (Windows ตั้ง scale 125–150 %) | โปรแกรมเปิด DPI awareness ให้แล้ว ถ้ายังเพี้ยนให้แจ้งค่าการตั้ง scale |
| พิมพ์ไทยบน Linux แล้วตัวอักษรผิด | ใช้ตัวพิมพ์ X11 ในตัวโปรแกรมอยู่แล้ว ถ้าเห็นคำเตือน `X11 Unicode typer unavailable` ให้แจ้ง |
| ปุ่มคีย์บอร์ดแสดงเป็นสี่เหลี่ยม | ติดตั้งฟอนต์ไทย (ดูหัวข้อ 1) |

## 6. โครงสร้างโปรแกรม

```
main.py                      CLI
gesturectl/
  config.py                  ค่าเกณฑ์ + โหลด/บันทึก JSON
  geometry.py                ระยะ, EAR, MAR, ดัชนีจุดสังเกต
  filters.py                 One Euro filter
  timing.py                  Hold (เวลาค้าง), Debouncer
  commands.py                ชนิดคำสั่ง Move/Click/Press/Release/Scroll/ToggleKeyboard
  hand_control.py            จำแนกท่ามือ → คำสั่ง (ตาราง 6)
  face_control.py            ท่าใบหน้า → คำสั่ง (ตาราง 7)
  keyboard_layouts.py        ผังเกษมณี / QWERTY
  virtual_keyboard.py        หน้าต่างคีย์บอร์ด (Tk)
  output.py                  Executor + PynputBackend / RecordingBackend
  x11_typer.py               พิมพ์ภาษาไทยบน Linux/X11 ให้ถูกต้อง
  platform_support.py        ส่วนต่างของ Windows / macOS / Linux
  detector.py, camera.py     MediaPipe, เว็บแคม
  pipeline.py                เฟรม → จุดสังเกต → คำสั่ง (ไม่มี GUI ทดสอบได้)
  overlay.py, app.py         ภาพพรีวิว + ลูปหลัก (Tk)
tools/                       download_models, benchmark, fetch_test_assets, run_tests.sh
tests/                       ชุดทดสอบ (ดู TEST_REPORT.md)
reference/report_gestures.py โค้ดต้นแบบจากภาคผนวกรายงาน (ใช้เปรียบเทียบในการทดสอบเท่านั้น)
```

## 7. สำหรับนักพัฒนา: รันชุดทดสอบ

```bash
pip install -r requirements-dev.txt
python tools/download_models.py
python tools/fetch_test_assets.py      # ภาพตัวอย่างสาธารณะของ MediaPipe สำหรับทดสอบ
tools/run_tests.sh                     # Linux ไม่มีจอ: เปิด Xvfb + openbox ให้อัตโนมัติ
python -m pytest                       # Windows/macOS: รันบนเดสก์ท็อปตามปกติ
```

เอกสารอื่น: `PROJECT_ANALYSIS.md`, `REQUIREMENTS.md`, `TECHNICAL_SPECIFICATION.md`,
`DEVELOPMENT_PLAN.md`, `TEST_REPORT.md`, `DEVELOPMENT_LOG.md`

## 8. ข้อจำกัด

- ทดสอบอัตโนมัติบน Linux เท่านั้น — ส่วนเฉพาะ Windows (WS_EX_NOACTIVATE, DPI) และ macOS (noActivates, สิทธิ์) **ยังไม่ได้ทดสอบบนเครื่องจริง**
- ยังไม่ได้ทดสอบกับกล้องและผู้ใช้จริง (ตาราง 11–16 ในรายงานต้องเก็บผลเอง)
- ผู้ใช้ 1 คน มือ 1 ข้าง จอหลักจอเดียว; ต้องมีแสงพอ
- ไม่ใช่เครื่องมือแพทย์ ไม่เหมาะกับงานที่ต้องการความแม่นยำหรือความปลอดภัยสูง
