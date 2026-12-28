import json, statistics, sys, time
import numpy as np

try:
    import smart_cane as cane
except Exception as e:
    sys.exit(f"Could not open the sensors ({e}). Stop the cane first: systemctl --user stop smart-cane")

def ask(text):
    return input(text).strip()

def number(text):
    while True:
        try:
            return float(ask(text))
        except ValueError:
            print("Please type a number.")

def save(part, values):
    cane.calibration[part].update(values)
    with open(cane.CALIBRATION_FILE, "w") as f:
        json.dump(cane.calibration, f, indent=2)
    print("Saved:", values)

def raw_distance():
    time.sleep(1)
    return statistics.median((time.sleep(0.07), cane.sensor.distance * 100)[1] for _ in range(40))

def fit_distance(pairs):
    scale, offset = np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)
    return float(scale), float(offset)

def distance():
    print("\nULTRASONIC: use a ruler and a flat wall or box facing the sensor.")
    pairs = []
    for real in (20, 50, 100):
        ask(f"Put the wall exactly {real} cm from the sensor, then press Enter ")
        raw = raw_distance()
        print(f"  sensor says {raw:.1f} cm")
        pairs.append((raw, real))
    if len({round(p[0]) for p in pairs}) < 3:
        return print("The readings did not change. Check the wiring. Not saved.")
    scale, offset = fit_distance(pairs)
    if not 0.85 <= scale <= 1.15 or abs(offset) > 8:
        return print(f"Result looks wrong (scale {scale:.3f}, offset {offset:.1f}). Not saved, try again.")
    save("distance", {"scale": round(scale, 4), "offset": round(offset, 2)})

def still_accel():
    while True:
        rows = np.array([(time.sleep(0.01), cane.read_accel())[1] for _ in range(200)])
        if rows.std(axis=0).max() < 0.03:
            return rows.mean(axis=0)
        print("  It moved, hold still...")

def fit_accel(rows):
    low, high = rows.min(axis=0), rows.max(axis=0)
    return (low + high) / 2, 2 / (high - low)

def tilt():
    print("\nTILT: six positions, keep the cane still in each one. Start with the normal walking position.")
    cane.mpu_init()
    rows = []
    for pose in ("standing upright as when walking", "upside down", "lying on its front", "lying on its back",
                 "lying on its left side", "lying on its right side"):
        ask(f"Hold the cane {pose}, then press Enter ")
        rows.append(still_accel())
        print("  ", np.round(rows[-1], 3))
    rows = np.array(rows)
    if (rows.max(axis=0) - rows.min(axis=0)).min() < 1.4:
        return print("Not every side was measured. Not saved, try again.")
    offset, scale = fit_accel(rows)
    up = (rows[0] - offset) * scale
    up = up / np.linalg.norm(up)
    save("accel", {"offset": offset.round(4).tolist(), "scale": scale.round(4).tolist(), "up": up.round(4).tolist()})

def pulse_level(seconds=1.5):
    cane.max_read()
    values = []
    end = time.time() + seconds
    while time.time() < end:
        values += cane.max_read()
        time.sleep(0.05)
    return statistics.mean(v[1] for v in values[-50:]), max(max(v) for v in values[-50:])

def pulse():
    print("\nPULSE: finger sensor.")
    ask("Take your finger OFF the sensor, then press Enter ")
    cane.max_init()
    idle, _ = pulse_level()
    ask("Rest your finger gently on the sensor and keep it there, then press Enter ")
    led = 0x24
    for _ in range(8):
        cane.calibration["pulse"]["led"] = led
        cane.max_init()
        level, top = pulse_level()
        print(f"  light {led}: level {level:.0f}")
        if 90000 <= level <= 180000 and top < 250000:
            break
        led = max(4, min(255, round(led * 130000 / max(level, 1000))))
    if level < idle * 3 or level < 20000:
        return print("No finger found. Not saved.")
    values = {"led": led, "finger": round(idle + 0.4 * (level - idle))}
    print("Keep your finger still for 12 seconds...")
    samples, end = [], time.time() + 12
    while time.time() < end:
        samples += cane.max_read()
        time.sleep(0.05)
    bpm, spo2 = cane.analyze([s[0] for s in samples[-500:]], [s[1] for s in samples[-500:]])
    print(f"Cane: heart {bpm and round(bpm)} bpm, oxygen {spo2 and round(spo2)}%")
    if spo2 and ask("Do you have a real oximeter to compare with? (y/n) ").lower() == "y":
        values["spo2_offset"] = round(number("Oxygen on the oximeter now: ") - spo2, 1)
    save("pulse", values)

def touch():
    print("\nTOUCH")
    ask("Do NOT touch the sensor, then press Enter ")
    idle = round(statistics.mean((time.sleep(0.005), cane.touch.value)[1] for _ in range(200)))
    ask("Touch and keep holding, then press Enter ")
    held = statistics.mean((time.sleep(0.005), cane.touch.value)[1] for _ in range(200))
    if abs(held - idle) < 0.2:
        return print("No difference between touch and no touch. Check the wiring. Not saved.")
    save("touch", {"active": 1 - idle})

if __name__ == "__main__":
    steps = {"1": distance, "2": tilt, "3": pulse, "4": touch}
    while True:
        choice = ask("\n1 distance   2 tilt   3 pulse   4 touch   a all   q quit : ").lower()
        if choice == "q":
            break
        for key in steps if choice == "a" else [choice]:
            if key in steps:
                try:
                    steps[key]()
                except Exception as e:
                    print("Failed:", e)
