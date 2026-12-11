"""
robot_bnu_yolo26n.py
====================
Deteksi objek YOLO26n + kendali Robot BNU lewat serial.

Logika baseline dipertahankan persis seperti program YOLOv8 sebelumnya:
    - ada objek dengan confidence >= 0.70  ->  kirim '0' (STOP)
    - tidak ada objek yang memenuhi        ->  kirim '1' (FORWARD)

Port serial dideteksi otomatis, jadi tidak perlu ditulis di dalam kode.

Protokol firmware (Robot.ino):
    '0' = berhenti     '1' = maju
    '2' = belok kiri   '3' = belok kanan   '4' = mundur

Cara pakai:
    python robot_bnu_yolo26n.py
    python robot_bnu_yolo26n.py --port COM11
    python robot_bnu_yolo26n.py --conf 0.60 --camera 1
    python robot_bnu_yolo26n.py --list-ports
    python robot_bnu_yolo26n.py --no-window          # tanpa jendela (uji cepat)
    python robot_bnu_yolo26n.py --dry-run            # tanpa robot

Tekan q pada jendela untuk keluar. Robot selalu dihentikan lebih dulu.
"""

from __future__ import annotations

import argparse
import time

import cv2
import serial
from serial.tools import list_ports
from ultralytics import YOLO

# ===========================================================================
# KONFIGURASI — ubah di sini kalau perlu
# ===========================================================================
MODEL_PATH = "yolo26n.pt"

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CONFIDENCE_THRESHOLD = 0.70    # sama seperti baseline
IMAGE_SIZE = 640

BAUDRATE = 115200
SERIAL_TIMEOUT = 1

COMMAND_FORWARD = b"1"
COMMAND_STOP = b"0"

# Kirim ulang perintah yang sama setiap 0.5 detik. Ini menjaga robot tetap
# bergerak pada firmware yang punya fail-safe (berhenti bila 1 detik tanpa
# perintah). Pada firmware tanpa fail-safe, pengiriman ulang ini tidak
# berpengaruh apa pun.
RESEND_INTERVAL = 0.5


# ===========================================================================
# AUTODETECT PORT SERIAL
# ===========================================================================
KNOWN_USB_VIDS = {
    0x10C4,  # Silicon Labs CP210x
    0x1A86,  # WCH CH340/CH341
    0x0403,  # FTDI
    0x2341,  # Arduino
    0x2A03,  # Arduino-compatible
    0x303A,  # Espressif
    0x067B,  # Prolific
}

SERIAL_HINTS = (
    "usb serial", "usb-serial", "uart", "serial", "cp210", "ch340", "ch341",
    "ftdi", "silicon labs", "arduino", "esp32", "espressif", "wch", "prolific",
)


def describe_port(port_info) -> str:
    parts = [port_info.description or "Unknown device",
             port_info.manufacturer or "",
             port_info.product or ""]
    if port_info.vid is not None and port_info.pid is not None:
        parts.append(f"VID:PID={port_info.vid:04X}:{port_info.pid:04X}")
    return " | ".join(dict.fromkeys(p for p in parts if p))


def score_port(port_info) -> int:
    """Beri nilai tinggi untuk USB-serial yang kemungkinan besar robot."""
    text = " ".join(str(v or "") for v in (
        port_info.device, port_info.description, port_info.manufacturer,
        port_info.product, port_info.hwid,
    )).lower()

    score = 0
    if port_info.vid in KNOWN_USB_VIDS:
        score += 5
    if port_info.vid is not None and port_info.pid is not None:
        score += 2
    if any(hint in text for hint in SERIAL_HINTS):
        score += 4
    if "bluetooth" in text:
        score -= 3
    return score


def is_bluetooth(info) -> bool:
    """True kalau port ini tautan Bluetooth, bukan board USB-serial."""
    text = " ".join(str(v or "") for v in (
        info.device, info.description, info.manufacturer,
        info.product, info.hwid,
    )).lower()
    return "bthenum" in text or "bluetooth" in text


def select_serial_port(manual_port: str | None = None) -> str:
    if manual_port:
        print(f"Menggunakan port manual: {manual_port}")
        return manual_port

    all_ports = sorted(list_ports.comports(), key=lambda p: p.device.lower())
    # Port Bluetooth selalu dibuang: Windows sering memunculkannya sebagai COM,
    # tetapi itu bukan robot. Inilah sebabnya COM3/COM4 tidak boleh dipilih.
    ports = [p for p in all_ports if not is_bluetooth(p)]
    skipped = [p.device for p in all_ports if is_bluetooth(p)]

    if skipped:
        print(f"Port Bluetooth diabaikan (bukan robot): {', '.join(skipped)}")

    if not ports:
        raise RuntimeError(
            "Tidak ada board robot terdeteksi.\n"
            "  Yang ada hanya port Bluetooth, dan itu bukan robot.\n"
            "  Periksa: kabel USB harus kabel DATA (bukan kabel charger),\n"
            "  coba port USB lain, dan pastikan driver CH340/CP210x terpasang.\n"
            "  Jalankan 'python cek_serial.py' untuk diagnosa lengkap, atau\n"
            "  'python cek_serial.py --watch' lalu cabut-colok kabel."
        )

    print("Port serial terdeteksi:")
    for i, info in enumerate(ports, start=1):
        print(f"  [{i}] {info.device} — {describe_port(info)}")

    if len(ports) == 1:
        print(f"Hanya satu port. Dipilih otomatis: {ports[0].device}")
        return ports[0].device

    ranked = sorted(ports, key=score_port, reverse=True)
    best, second = score_port(ranked[0]), score_port(ranked[1])
    if best >= 5 and best > second:
        print(f"Kandidat USB-serial terkuat dipilih: {ranked[0].device}")
        return ranked[0].device

    print("Beberapa port terdeteksi. Pilih port robot.")
    while True:
        choice = input(f"Nomor port [1-{len(ports)}] atau q: ").strip()
        if choice.lower() == "q":
            raise RuntimeError("Pemilihan port dibatalkan.")
        if choice.isdigit() and 1 <= int(choice) <= len(ports):
            return ports[int(choice) - 1].device
        print("Pilihan tidak valid.")


# ===========================================================================
# PROGRAM UTAMA
# ===========================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO26n + kendali Robot BNU")
    parser.add_argument("--port", default=None, help="port manual, mis. COM11 (default: autodetect)")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--no-window", action="store_true", help="jalan tanpa jendela OpenCV")
    parser.add_argument("--dry-run", action="store_true", help="jangan buka port serial")
    parser.add_argument("--list-ports", action="store_true", help="tampilkan port lalu keluar")
    args = parser.parse_args()

    if args.list_ports:
        ports = list(list_ports.comports())
        if not ports:
            print("Tidak ada port serial terdeteksi.")
        for p in ports:
            print(f"  {p.device} — {describe_port(p)}")
        return 0

    # ---------------- model ----------------
    print(f"Memuat model: {args.model}")
    model = YOLO(args.model)
    class_names = model.names
    print(f"Model siap. {len(class_names)} kelas.")

    # ---------------- kamera ----------------
    # CAP_DSHOW lebih cepat dibuka di Windows; kalau gagal, coba backend default.
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    if not cap.isOpened():
        print(f"Gagal membuka kamera index {args.camera}. Coba --camera 1.")
        return 2

    ok, frame = cap.read()
    if not ok:
        cap.release()
        print("Kamera terbuka tetapi frame tidak terbaca.")
        return 2
    frame_h, frame_w = frame.shape[:2]
    print(f"Kamera siap: {frame_w}x{frame_h}")

    # ---------------- serial ----------------
    ser = None
    if args.dry_run:
        print("Mode dry-run: port serial tidak dibuka.")
    else:
        try:
            port = select_serial_port(args.port)
            ser = serial.Serial(port=port, baudrate=BAUDRATE,
                                timeout=SERIAL_TIMEOUT, write_timeout=SERIAL_TIMEOUT)
            time.sleep(2)          # sebagian board reset saat port dibuka
            ser.write(COMMAND_STOP)
            ser.flush()
            print(f"Terhubung ke {port} pada {BAUDRATE} baudrate. Command awal: STOP.")
        except Exception as exc:
            print(f"Gagal membuka serial: {type(exc).__name__}: {exc}")
            print("Deteksi tetap berjalan tanpa mengendalikan robot.")
            ser = None

    # ---------------- loop deteksi ----------------
    last_command = None
    last_send = 0.0
    fps_time = time.perf_counter()
    start_all = fps_time
    fps_count = 0
    fps = 0.0

    print("\nTekan q pada jendela untuk keluar.\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame gagal dibaca. Mengirim STOP.")
                break

            started = time.perf_counter()
            results = model.predict(source=frame, conf=args.conf,
                                    imgsz=args.imgsz, verbose=False)

            detected = False
            count = 0
            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    confidence = float(box.conf[0].item())
                    if confidence < args.conf:
                        continue
                    detected = True
                    count += 1

                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    class_id = int(box.cls[0].item())
                    name = (class_names.get(class_id, str(class_id))
                            if isinstance(class_names, dict) else class_names[class_id])

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                    cv2.putText(frame, f"{name} {confidence:.2f}",
                                (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255, 0, 0), 2)

            # Logika baseline: deteksi -> STOP, tidak ada -> FORWARD.
            command = COMMAND_STOP if detected else COMMAND_FORWARD

            now = time.perf_counter()
            if ser is not None and (command != last_command
                                    or now - last_send >= RESEND_INTERVAL):
                try:
                    ser.write(command)
                    ser.flush()
                    last_command, last_send = command, now
                    if command == COMMAND_FORWARD:
                        print("Kirim: 1 (FORWARD)")
                    else:
                        print("Kirim: 0 (STOP)")
                except Exception as exc:
                    print(f"Serial gagal: {exc}")

            # HUD
            fps_count += 1
            if now - fps_time >= 0.5:
                fps = fps_count / (now - fps_time)
                fps_count, fps_time = 0, now

            status = (f"OBJECT DETECTED ({count}) - STOP" if detected
                      else "NO OBJECT - FORWARD")
            cv2.putText(frame, f"FPS {fps:5.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.putText(frame, status, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 255) if detected else (0, 150, 0), 2)

            # Tanpa jendela, cetak status berkala supaya progresnya terlihat.
            if args.no_window and fps_count == 1:
                print(f"[{time.perf_counter() - start_all:6.1f}s] FPS {fps:5.2f}  {status}")

            if not args.no_window:
                cv2.imshow("BNU - YOLO26n", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    print("Dihentikan pengguna.")
                    break

    except KeyboardInterrupt:
        print("\nDihentikan (Ctrl+C).")
    except Exception as exc:
        print(f"Kesalahan: {type(exc).__name__}: {exc}")
    finally:
        # Robot harus selalu berhenti sebelum perangkat dilepas.
        if ser is not None and ser.is_open:
            try:
                ser.write(COMMAND_STOP)
                ser.flush()
            except Exception as exc:
                print(f"Peringatan: STOP gagal dikirim: {exc}")
            ser.close()
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()
        print("Kamera dan serial ditutup. Robot diperintahkan STOP.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
