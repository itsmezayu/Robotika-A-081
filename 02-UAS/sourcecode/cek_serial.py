"""
cek_serial.py
=============
Alat diagnosa: kenapa robot tidak terdeteksi di port serial?

Menjawab tiga pertanyaan:
  1. Port COM apa saja yang ada, dan mana yang benar-benar robot?
  2. Apakah ada perangkat USB yang belum punya driver (tanda board tercolok
     tetapi tidak muncul sebagai COM)?
  3. Kalau tidak ada apa-apa, apa yang harus diperiksa?

Cara pakai:
    python cek_serial.py            # sekali jalan
    python cek_serial.py --watch    # pantau; colok cabut kabel untuk melihat
                                    # perangkat apa yang muncul

Tidak perlu robot untuk menjalankan file ini.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

# VID USB yang biasa dipakai board ESP32 / Arduino
KNOWN_BOARDS = {
    "1A86": "WCH CH340/CH341 (paling umum pada ESP32 clone)",
    "10C4": "Silicon Labs CP210x (umum pada ESP32 DevKit)",
    "0403": "FTDI",
    "2341": "Arduino resmi",
    "2A03": "Arduino compatible",
    "303A": "Espressif (ESP32 native USB)",
    "1A0A": "???",
    "067B": "Prolific PL2303",
    "8888": "board dengan chip USB generik (VID tidak standar)",
}


def classify_port(device: str, description: str, hwid: str) -> tuple[str, str]:
    """Kembalikan (kategori, keterangan)."""
    text = f"{description} {hwid}".lower()

    if "bthenum" in text or "bluetooth" in text:
        return "BLUETOOTH", "BUKAN robot — diabaikan"
    for vid, label in KNOWN_BOARDS.items():
        if vid.lower() in text:
            return "BOARD", label

    if "usb" in text:
        return "USB-SERIAL", "kemungkinan board, tapi VID tidak dikenali"
    return "LAIN", "tidak jelas"


def list_ports() -> list[dict]:
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        print("!! pyserial belum terpasang. Jalankan: pip install pyserial")
        return []

    rows = []
    for p in lp.comports():
        vid = f"{p.vid:04X}" if p.vid is not None else "-"
        pid = f"{p.pid:04X}" if p.pid is not None else "-"
        category, note = classify_port(p.device, p.description or "", p.hwid or "")
        rows.append({
            "device": p.device,
            "description": p.description or "(tanpa deskripsi)",
            "vid": vid, "pid": pid,
            "category": category, "note": note,
            "hwid": p.hwid or "",
        })
    return rows


def list_usb_problem_devices() -> list[str]:
    """Perangkat PnP yang berstatus error / belum punya driver."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-PnpDevice -PresentOnly | Where-Object { $_.Status -ne 'OK' } | "
             "Select-Object -First 20 Status,Class,FriendlyName,InstanceId | "
             "ConvertTo-Csv -NoTypeInformation"],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except Exception as exc:
        return [f"gagal memeriksa: {exc}"]

    problems = []
    for line in out.splitlines()[1:]:
        parts = [c.strip('"') for c in line.split('","')]
        if len(parts) >= 4 and parts[3]:
            status = parts[0].strip('"')
            name = parts[2]
            instance = parts[3].strip('"')
            if instance.startswith("USB\\"):
                problems.append(f"{status} | {name} | {instance}")
    return problems


def present_usb_serial_vids() -> list[str]:
    """VID/PID perangkat USB yang sedang tersambung (untuk diagnosa)."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like 'USB\\*' } | "
             "Select-Object -ExpandProperty InstanceId"],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except Exception:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def report() -> bool:
    """Cetak laporan. Kembalikan True kalau ada kandidat board."""
    print("=" * 70)
    print("DIAGNOSA PORT SERIAL ROBOT BNU")
    print("=" * 70)

    ports = list_ports()
    print(f"\n[1] Port COM ditemukan: {len(ports)}")
    if not ports:
        print("    (tidak ada port sama sekali)")
    for r in ports:
        mark = {"BOARD": "[+]", "USB-SERIAL": "[?]",
                "BLUETOOTH": "[-]", "LAIN": "[-]"}[r["category"]]
        print(f"    {mark} {r['device']:6s} {r['description']}")
        print(f"        VID:PID = {r['vid']}:{r['pid']}   -> {r['category']}: {r['note']}")

    boards = [r for r in ports if r["category"] in ("BOARD", "USB-SERIAL")]
    bluetooth = [r for r in ports if r["category"] == "BLUETOOTH"]

    print("\n[2] Perangkat USB yang belum punya driver / bermasalah")
    problems = list_usb_problem_devices()
    if problems:
        for p in problems:
            print(f"    ! {p}")
    else:
        print("    (tidak ada)")

    print("\n[3] Kesimpulan")
    if boards:
        for r in boards:
            print(f"    ROBOT DIDUGA di {r['device']}  ({r['note']})")
        print(f"\n    Jalankan:  python robot_bnu_yolo26n.py --port {boards[0]['device']}")
        return True

    if bluetooth:
        names = ", ".join(r["device"] for r in bluetooth)
        print(f"    Tidak ada board terdeteksi.")
        print(f"    Port {names} adalah BLUETOOTH, bukan robot — jadi program")
        print(f"    otomatis menolaknya. Ini perilaku yang benar.")

    print("\n    Artinya board ESP32 BELUM tersambung ke komputer,")
    print("    atau tersambung tetapi belum dikenali Windows.")
    print("\n    Periksa berurutan:")
    print("      1. KABEL USB — harus kabel DATA, bukan kabel charger.")
    print("         Ini penyebab paling sering. Coba kabel lain yang dipakai")
    print("         untuk transfer file.")
    print("      2. Coba port USB lain di laptop (hindari hub).")
    print("      3. Lihat LED di board: menyala? kalau mati, tidak ada daya.")
    print("      4. Kalau di Device Manager muncul 'Unknown device' atau")
    print("         'USB Serial' dengan tanda seru kuning, berarti DRIVER")
    print("         belum ada:")
    print("           - board pakai CH340  -> pasang driver CH340")
    print("           - board pakai CP210x -> pasang driver CP210x")
    print("      5. Jalankan ulang dengan:  python cek_serial.py --watch")
    print("         lalu cabut-colok kabel, untuk melihat apa yang muncul.")
    return False


def watch(seconds: int = 60) -> None:
    """Pantau perubahan port selama beberapa detik."""
    print(f"\nMemantau port serial selama {seconds} detik.")
    print("CABUT lalu COLOK kabel USB robot sekarang...\n")

    previous = {r["device"] for r in list_ports()}
    before_usb = set(present_usb_serial_vids())
    started = time.time()
    seen_change = False

    while time.time() - started < seconds:
        time.sleep(1.0)
        current = {r["device"] for r in list_ports()}
        added, removed = current - previous, previous - current

        if added:
            seen_change = True
            print(f"  + PORT BARU: {', '.join(sorted(added))}")
            for r in list_ports():
                if r["device"] in added:
                    print(f"    {r['device']}: {r['description']} "
                          f"[VID:PID {r['vid']}:{r['pid']}] -> {r['category']}")
        if removed:
            seen_change = True
            print(f"  - PORT HILANG: {', '.join(sorted(removed))}")

        now_usb = set(present_usb_serial_vids())
        new_usb = now_usb - before_usb
        if new_usb:
            seen_change = True
            print("  + PERANGKAT USB BARU terdeteksi (belum tentu jadi COM):")
            for u in sorted(new_usb):
                print(f"      {u}")

        previous, before_usb = current, now_usb

    print()
    if not seen_change:
        print("  Tidak ada perubahan sama sekali selama pemantauan.")
        print("  Kalau kabel sudah dicabut-colok dan tetap tidak ada reaksi,")
        print("  hampir pasti kabelnya kabel charger (tanpa jalur data),")
        print("  atau port USB board bermasalah.")
    else:
        print("  Ada perubahan. Kalau muncul board tetapi belum ada COM,")
        print("  berarti driver-nya belum terpasang (lihat langkah 4).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Cek kenapa robot tidak terdeteksi")
    parser.add_argument("--watch", action="store_true", help="pantau cabut/colok kabel")
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()

    found = report()
    if args.watch:
        watch(args.seconds)
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())
