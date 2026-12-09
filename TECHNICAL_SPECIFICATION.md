# TECHNICAL_SPECIFICATION.md — สถาปัตยกรรมและข้อกำหนดทางเทคนิค (Phase 2)

## 1. System Architecture

แบ่ง 3 ส่วนตามภาพที่ 4 ของรายงาน โดยแยก "ตรรกะ" (ไม่ขึ้นกับกล้อง/OS) ออกจาก "อุปกรณ์" (กล้อง, MediaPipe, pynput, Tk)
เพื่อให้ทดสอบตรรกะด้วยจุดสังเกตจำลองได้ (3.4)

```
┌──────────── ส่วนรับข้อมูล ────────────┐
│ camera.Camera  (cv2.VideoCapture)     │──frame(BGR)──┐
└───────────────────────────────────────┘              ▼
┌──────────── ส่วนประมวลผล ──────────────────────────────────────────────┐
│ detector.LandmarkDetector  (MediaPipe Tasks, VIDEO mode)              │
│      └─► points: list[(x_px, y_px)]  (21 หรือ 478 จุด) หรือ None        │
│ hand_control.HandControl / face_control.FaceControl   ← config.Config │
│      ใช้ geometry (dist, EAR, MAR), timing (Hold, Debouncer)           │
│      └─► list[Command]  (Move(x,y∈0..1), Click, Press, Release,        │
│                           Scroll, ToggleKeyboard)                      │
└───────────────────────────────────────────────────────────────────────┘
┌──────────── ส่วนสั่งงาน ──────────────────────────────────────────────┐
│ output.Executor ─ Move: clamp → ×(screen−1) → OneEuro x,y → backend   │
│                  └ backend = PynputBackend | DryRunBackend            │
│ virtual_keyboard.VirtualKeyboard (Tk Toplevel, topmost, no-activate)  │
└───────────────────────────────────────────────────────────────────────┘
pipeline.Pipeline ─ detect → control → execute (ไม่มี GUI)
app.App  ─ ลูป Tk: read → Pipeline → overlay → แสดงใน Tk Label (PPM) → ปุ่ม Esc/P/C
```

## 2. Technology Stack (ตามรายงาน และเหตุผล)

| ชั้น | เทคโนโลยี | เหตุผล |
|---|---|---|
| ภาษา | Python 3.13 | MediaPipe/OpenCV มี binding ตรง, Tkinter มากับภาษา (2.3) |
| ภาพ | OpenCV 5.1 (opencv-contrib-python, ติดมากับ mediapipe) | VideoCapture, cvtColor, วาดจุด, เข้ารหัส PPM ให้ Tk (ไม่ใช้ imshow — ดู C13) |
| ตรวจจับ | MediaPipe Tasks 1.2.3 | Hand 21 จุด / Face 478 จุด จาก RGB กล้องเดียว ทำงานบน CPU (2.5) |
| สั่งงาน OS | pynput 1.8.2 | ห่อ SendInput บน Windows; มี backend X11/macOS ทำให้ทดสอบบน Linux ได้ (2.7) |
| GUI | Tkinter | ไม่ต้องติดตั้งเพิ่ม, พอสำหรับปุ่มคีย์บอร์ด |
| ทดสอบ | pytest | มาตรฐาน, รองรับ skip เมื่อไม่มี Tk/display/ภาพตัวอย่าง |

ไม่ได้เลือก: PyAutoGUI (ซ้ำซ้อนกับ pynput), Qt (หนักเกินจำเป็น), โมเดล deep learning สำหรับจำแนกท่า
(กฎเรขาคณิตอธิบายได้และปรับค่าเกณฑ์ตามผู้ใช้ได้ ตรงกับหลักการออกแบบใน 2.1)

## 3. Module Breakdown

| โมดูล (`gesturectl/`) | หน้าที่ | ขึ้นกับ |
|---|---|---|
| `config.py` | `Config` dataclass ค่าเริ่มต้นตามตาราง 6–7, โหลด/บันทึก JSON, ตรวจค่า | – |
| `geometry.py` | `dist`, `ear`, `mar`, ดัชนีจุดตา/ปาก/จมูก, ป้องกันหารศูนย์ | – |
| `filters.py` | `OneEuro` (Casiez 2012) | – |
| `timing.py` | `Hold` (ยิงครั้งเดียวเมื่อค้างครบเวลา), `Debouncer` (ท่าต้องคงที่ N เฟรม) | – |
| `commands.py` | ชนิดคำสั่ง (frozen dataclass) | – |
| `hand_control.py` | `classify_hand`, `HandControl` (state machine คลิก/ลาก/scroll/toggle) | geometry, timing |
| `face_control.py` | `FaceControl` (neutral, EAR, MAR, hold) | geometry, timing |
| `keyboard_layouts.py` | ผัง TH/EN ปกติ/Shift, อักขระผสม | – |
| `virtual_keyboard.py` | หน้าต่าง Tk, no-activate (Windows), ส่งอักขระผ่าน backend | Tk, keyboard_layouts |
| `output.py` | `Executor`, `PynputBackend`, `DryRunBackend`, `RecordingBackend` | filters, pynput (lazy import) |
| `detector.py` | `LandmarkDetector` ห่อ MediaPipe, timestamp เพิ่มขึ้นเสมอ, context manager | mediapipe, cv2 |
| `camera.py` | เปิดกล้อง + ตรวจว่าเปิดได้, อ่านซ้ำเมื่อพลาด | cv2 |
| `overlay.py` | วาดจุด, ชื่อท่า, สถานะ pause | cv2 |
| `app.py` | ประกอบทุกส่วน, ลูปหลัก, ปุ่ม Esc/P/C | ทั้งหมด |
| `cv_landmarks.py` | สำรองสำหรับ CPU ไม่มี AVX: อ่านโมเดล .tflite จากไฟล์ .task ด้วย `cv2.dnn.readNetFromTFLite`, ทำกราฟของ MediaPipe เอง (SSD anchors + weighted NMS, ROI หมุนตามมือ/หน้า, ติดตามจากจุดของเฟรมก่อน) | cv2, numpy |
| `detector.choose_backend` / `make_detector` | `auto` = mediapipe ถ้า CPU มี AVX หรือไม่รู้, OpenCV ถ้าไม่มี (`platform_support.cpu_has_avx`); `--backend`, env `GESTURECTL_BACKEND` | – |
| `head.py` | `head_angles` (จมูกเทียบโครงหน้า หน่วยความกว้างหน้า), `HeadTracker` (ตั้งหน้าตรงจากค่ากลาง 20 เฟรม + One Euro), `HeadMouse` (เมาส์โหมด air, ขยิบตาเทียบค่าตาเปิดของผู้ใช้) | – |
| `hand_pose.PoseTracker` | ท่ามือจากมุมข้อนิ้ว 3D (world landmarks) + hysteresis + โหวต 3/5 เฟรม, ท่า `pinch` | – |
| `detector.HandSides` / `SearchRegion` / `FaceRegion` | มือซ้าย/ขวาจากตำแหน่ง; หามือรอบตัว; ซูมหาหน้าเมื่อหาไม่เจอ (นั่งไกล) | – |
| `recording.py` | บันทึก/อ่านจุดสังเกตเป็น JSON lines (`--record`, `tools/replay.py`) | – |
| `platform_support.py` | ส่วนต่างของ Windows/macOS/Linux: no-activate, DPI, backend กล้อง, ฟอนต์ไทย, คำเตือน | ctypes / Tk |
| `x11_typer.py` | พิมพ์ Unicode (ไทย) บน X11 ผ่าน XTest | python-xlib (มากับ pynput) |
| `pipeline.py` | เฟรม → จุดสังเกต → คำสั่ง, pause, shutdown (ไม่มี GUI) | controls, output |
| **โหมด air** (ส่วนเสริมตามคำขอผู้ใช้ ไม่อยู่ในรายงาน) | | |
| `air_control.py` | `AirControl`: หน้า→เมาส์ (ใช้ `FaceControl`), มือเขียน→หมึก→ตัวอักษร, มืออีกข้าง→ปุ่มค้าง; `PoseKeys` | face_control, hand_pose, recognizer |
| `air_keymap.py`, `keys.py` | ชื่อท่า 5 นิ้ว, ตารางท่า→การกระทำ (ค่าเริ่มต้น + ตรวจค่า), ชื่อปุ่มที่รองรับ | – |
| `hand_pose.py` | นิ้วที่เหยียด 5 นิ้ว (โป้ง: ระยะปลายโป้ง–P9 / ความกว้างฝ่ามือ) | hand_control, geometry |
| `recognizer.py` | ตัวจำ $P point-cloud (Vatavu, Anthony & Wobbrock, ICMI 2012) แบบ vectorised, โหลด/บันทึกแม่แบบ JSON | numpy |
| `charsets.py`, `data/templates.json` | ชุดตัวอักษร en/th/num; แม่แบบจากฟอนต์ 9–11 แบบ (`tools/build_templates.py`) | – |
| `detector.AirDetector` | HandLandmarker (2 มือ + handedness) + FaceLandmarker ในเฟรมเดียว; `assign_hands` กลับฉลากซ้าย/ขวาเพราะเฟรมไม่กลับด้าน | mediapipe |
| `tools/eval_recognizer.py` | วัดความแม่นยำแบบตัวแทน leave-one-font-out | build_templates |
| **โหมด game / gamepad** (ส่วนเสริมตามคำขอผู้ใช้) | | |
| `game_control.py` | `GameControl`: `FaceStick` (หัน = ความเร็วกล้อง → `MoveBy` สัมพัทธ์, สะสมเศษพิกเซล), `HandStick` (มือซ้าย = จอยเดิน → W/A/S/D มี hysteresis), `PoseAction` (ท่า → การกระทำหลังค้าง `pose_hold`); `GamepadControl` → `PadUpdate` | hand_pose, gamepad |
| `game_keymap.py` | ตารางท่าค่าเริ่มต้น + ตรวจค่า (`walk/sprint/sneak`, `key:`, `tap:`, `mouse:`, `scroll:`, `pad:`) | air_keymap, keys |
| `gamepad.py` | `PadState`, `VGamepadBackend` (vgamepad, ไม่บังคับติดตั้ง), `RecordingGamepad` | vgamepad (optional) |
| `hotkeys.py` | F8/F9 ทั้งระบบ ด้วย pynput listener ใน **โปรเซสแยก** | pynput |
| `main.py` (ราก) | CLI | app |
| `tools/download_models.py` | ดาวน์โหลดโมเดล + แสดง SHA-256 | urllib |
| `tools/benchmark.py` | วัดเวลาอนุมาน/FPS จากภาพ, วิดีโอ หรือกล้อง | detector |
| `tools/fetch_test_assets.py`, `tools/run_tests.sh` | ภาพทดสอบสาธารณะของ MediaPipe; รันเทสต์ (Linux: Xvfb + Openbox) | – |

## 4. Data Flow & I/O

| ขั้น | Input | Output |
|---|---|---|
| Camera.read | – | `ndarray (H,W,3) uint8 BGR` หรือ None |
| Detector.detect | frame, t (วินาที) | `list[tuple[float,float]]` พิกัดพิกเซล หรือ None |
| *Control.update | points, (W,H), t | `list[Command]` |
| Executor.execute | Command, t | เรียก backend: move(x_px,y_px), click(btn), press/release, scroll(dy), toggle keyboard |
| Config | JSON `{ "pinch": 0.35, ... }` | `Config` (คีย์ไม่รู้จัก/ค่าผิดช่วง → `ValueError` พร้อมข้อความ) |

คำสั่ง (Command):
`Move(x,y)` x,y ∈ [0,1] (ตำแหน่งบนจอแบบสัดส่วน) · `Click("left"|"right")` · `Press()` · `Release()` · `Scroll(+1|-1)` · `ToggleKeyboard()`

## 5. ค่าเริ่มต้น (Config)

| คีย์ | ค่า | ที่มา |
|---|---|---|
| pinch | 0.35 | ตาราง 6 |
| ear | 0.18 | ตาราง 7 |
| mar | 0.50 | ตาราง 7 |
| hold_blink | 0.5 s | ตาราง 7 |
| hold_toggle | 1.0 s | ตาราง 6–7 |
| hold_drag | 0.6 s | ตาราง 6 |
| gain | 6.0 | ตาราง 7 |
| scroll_step | 0.03 | ตาราง 6 (3 % ความสูงภาพ) |
| active_margin | 0.2 | โค้ดต้นแบบ (ใช้ช่วง 0.2–0.8) |
| stable_frames | 2 | **[เพิ่ม]** debounce (1 = พฤติกรรมเดิม) |
| min_cutoff / beta / d_cutoff | 1.0 / 0.01 / 1.0 | โค้ดต้นแบบ OneEuro |
| camera_retries | 10 | **[เพิ่ม]** |

## 6. Error Handling

| สถานการณ์ | การจัดการ |
|---|---|
| ไม่มีไฟล์โมเดล | แจ้งข้อความภาษาไทยพร้อมคำสั่ง `python tools/download_models.py` แล้วออก (exit 2) |
| เปิดกล้องไม่ได้ | แจ้ง index ที่ลอง และให้ลอง `--camera 1` แล้วออก (exit 3) |
| อ่านเฟรมพลาด | ลองใหม่สูงสุด `camera_retries` ครั้งติดกัน จากนั้นออกอย่างปลอดภัย |
| ไม่พบมือ/หน้า | รีเซ็ต timer; ถ้ากำลังลาก → ส่ง Release; ไม่คลิก |
| หารด้วยศูนย์ (จุดซ้อนกัน) | `dist` ตัวหาร = 0 → คืนค่าที่ถือว่า "ไม่ผ่านเกณฑ์" (ratio = inf, EAR = 0 ถือว่า**ไม่**คำนวณ) |
| timestamp ไม่เพิ่ม | ดันขึ้นเป็น last+1 ms |
| ปิดโปรแกรม (Esc, Ctrl+C, exception) | `finally`: ปล่อยปุ่มเมาส์, ปิดตัวตรวจจับ, ปล่อยกล้อง, ปิดหน้าต่าง |
| pynput/Tk ไม่มี (เช่น Linux ไม่มี display) | import แบบ lazy; `--dry-run` ไม่ต้องใช้ pynput |
| config ผิด | `ValueError` ระบุคีย์ |

## 7. Testing Strategy

| ระดับ | สิ่งที่ทดสอบ | วิธี |
|---|---|---|
| Unit | geometry, OneEuro, Hold, Debouncer, Config, layouts | pytest ค่าคำนวณมือ |
| Unit (ตรรกะท่า) | ทุกแถวตาราง 6–7 + edge cases | จุดสังเกตจำลอง (`tests/synth.py`) |
| Regression เทียบต้นฉบับ | พฤติกรรมที่เปลี่ยน (C3, C5) | โค้ดต้นแบบจากภาคผนวกคัดลอกไว้ใน `reference/` แล้วรันชุดข้อมูลเดียวกัน |
| Integration | Control → Executor → RecordingBackend; App ทั้งลูปด้วย FakeCamera + MediaPipe จริง | pytest |
| Functional (จริง) | MediaPipe จริงบนภาพตัวอย่างสาธารณะ (pointing_up, victory, fist, thumb_up, portrait) | pytest, ข้ามถ้าไม่มีภาพ |
| GUI | VirtualKeyboard สร้างปุ่มครบ, กดแล้วส่งอักขระ | Xvfb + RecordingBackend |
| OS output | pynput ขยับ/คลิกเมาส์จริงบน X server | Xvfb, อ่านตำแหน่งกลับ |
| Performance | เวลาอนุมานต่อเฟรมของแต่ละโมเดล | `tools/benchmark.py` |
| ผู้ใช้จริง | ตาราง 11–16 | **ผู้จัดทำทำบน Windows + เว็บแคม** (เกินขอบเขต container) |
