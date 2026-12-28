from flask import Flask, jsonify, send_file
import logging
logging.getLogger('werkzeug').setLevel(logging.ERROR)
import lgpio
from gpiozero import PWMOutputDevice, DigitalInputDevice
from smbus2 import SMBus
import threading, time, math, os, re, signal, subprocess, wave
from collections import deque
from datetime import datetime, timedelta, timezone
import socket
import urllib.request
import urllib.parse
import urllib.error
import json
import numpy as np
import cv2
from phrases import PHRASES, ARABIC_NAMES, arabic_number, clip_name

BASE_DIR = os.path.dirname(os.path.realpath(__file__))
CALIBRATION_FILE = os.path.join(BASE_DIR, "calibration.json")
SETTINGS_FILE = os.path.join(BASE_DIR, "settings.json")

TRIG, ECHO = 23, 24
BUZZER_PIN = 18
TOUCH_PIN = 17
TOUCH_ACTIVE = 1
OBSTACLE_CM = 50
OBSTACLE_CLEAR_CM = 53
OBSTACLE_LOG_GAP = 5.0
BUZZER_FREQ = 200
BUZZER_MIN = 0.15
BUZZER_FULL_CM = 10
BUZZER_SMOOTH = 0.35
TILT_LIMIT = 70
TILT_SECONDS = 1.0
TILT_RESET = 50
FALL_ALERT_DELAY = 5.0
UP_AXIS = "z"
SOS_HOLD = 5.0
LANGUAGE_HOLD = 10.0
SOS_FORCE_HOLD = 15.0
TAPS_FOR_WALK = 3
TAP_LONGEST = 0.6
TAP_BREAK = 0.1
TAP_GRACE = 0.8
FIND_LIMIT = 600
TOUCH_GRACE = 0.5
HR_HIGH, HR_LOW = 100, 50
SPO2_LOW = 94
FINGER_IR = 50000
MPU_ADDR, MAX_ADDR, BATTERY_ADDR = 0x68, 0x57, 0x36

TELEGRAM_TOKEN = "8900884409:AAE3DQ4ywLuDTzRos2uxd4FldGQZ0Tg49-o"
TELEGRAM_CHAT_ID = "7042578299"

SUPABASE_URL = "https://esnabujitwqsqasedvge.supabase.co"
SUPABASE_SECRET = "sb_secret_sgUWh34z5S4Olg8qJ4owYQ_DagvTJ8Y"
CLOUD_INTERVAL = 2.0
CLOUD_ON = "YOUR-PROJECT" not in SUPABASE_URL

CAMERA_URL = "http://10.54.156.140:8080/shot.jpg"
MODEL_PATH = os.path.join(BASE_DIR, "yolo26n.pt")
MIN_CONF = 0.30
DETECT_HOLD = 1.0
DETECT_COOLDOWN = 3.0
LAST_IMG = "/tmp/last_detect.jpg"
USE_PHONE_CAMERA = False
CAM_SIZE = (1280, 720)
CAM_SENSOR = (1640, 1232)

WALK_CONF = 0.45
WALK_MOVING = {
    "person": 0.45, "bicycle": 0.30, "motorcycle": 0.30, "car": 0.25, "bus": 0.30, "truck": 0.30, "train": 0.30,
    "dog": 0.20, "cat": 0.15, "horse": 0.30, "cow": 0.30, "sheep": 0.25,
}
WALK_STILL = {
    "traffic light": 0.08, "stop sign": 0.12, "fire hydrant": 0.20, "parking meter": 0.25,
    "chair": 0.30, "couch": 0.25, "bench": 0.20, "bed": 0.25, "dining table": 0.20, "toilet": 0.30, "sink": 0.15,
    "refrigerator": 0.45, "oven": 0.30, "tv": 0.20, "potted plant": 0.30, "suitcase": 0.25, "backpack": 0.25,
    "laptop": 0.15, "cell phone": 0.10,
}
WALK_NEAR = {**WALK_MOVING, **WALK_STILL}
WALK_OTHER = 0.10
WALK_PAUSE = 0.2
WALK_GAP = 2.5
WALK_REPEAT = 8.0
WALK_REPEAT_STILL = 20.0
WALK_CLOSER = 1.4
WALK_MAX = 2

GPS_PORT = "/dev/serial0"
GPS_BAUD = 9600
GPS_FRESH = 15

SPEAKER_MAC = "F8:5C:7D:92:D9:5C"
SPEAKER_NAME = "JBL GO 2"
SPEAKER_VOLUME = 0.70
VOICE_FILES = {
    "en": os.path.join(BASE_DIR, "voice", "en_US-hfc_female-medium.onnx"),
    "ar": os.path.join(BASE_DIR, "voice", "ar_JO-kareem-medium.onnx"),
}
VOICE_SPEED = 1.05
ARABIC_CLIPS = os.path.join(BASE_DIR, "voice", "en-US-EmmaMultilingualNeural")
CLIP_BREAK = " | "

WIFI_CHECK = 10
WIFI_WEAK = 40
WIFI_BETTER = 25
WIFI_NO_INTERNET = 45
WIFI_AVOID = 300

POWER_PIN = 6
BATTERY_WARNINGS = (20, 10, 5)
BATTERY_SHUTDOWN = 5
SHUTDOWN_GRACE = 60
PACK_WH = 4 * 3.0 * 3.6
PACK_EFFICIENCY = 0.85

SIDE_LEFT, SIDE_RIGHT = 0.38, 0.62

calibration = {
    "distance": {"scale": 1.0, "offset": 0.0},
    "accel": {"offset": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "up": None},
    "pulse": {"led": 0x24, "finger": FINGER_IR, "spo2_offset": 0.0},
    "touch": {"active": TOUCH_ACTIVE},
}
try:
    with open(CALIBRATION_FILE) as f:
        for part, values in json.load(f).items():
            calibration[part].update(values)
except FileNotFoundError:
    pass
except Exception as e:
    print("Calibration file ignored:", e, flush=True)

state = {
    "distance": None, "obstacle": False,
    "tilt": None, "fallen": False,
    "touch": False, "sos": None,
    "finger": False, "hr": None, "spo2": None, "hr_status": "--",
    "detect": {"status": "Loading model...", "time": None, "text": "", "items": [], "stamp": 0},
}

state["gps"] = {"fix": False, "lat": None, "lon": None, "sats": 0, "updated": -1000}
state["battery"] = None
state["battery_v"] = None
state["battery_min"] = None
state["charging"] = None
state["speaker"] = False
state["walk"] = False
state["finding"] = False
state["language"] = "en"
try:
    with open(SETTINGS_FILE) as f:
        saved = json.load(f)["language"]
    if saved in PHRASES:
        state["language"] = saved
except FileNotFoundError:
    pass
except Exception as e:
    print("Settings file ignored:", e, flush=True)
events = []
event_queue = deque(maxlen=500)
event_ready = threading.Event()
telegram_queue = deque(maxlen=100)
telegram_ready = threading.Event()

def log(msg):
    line = time.strftime("%H:%M:%S") + "  " + msg
    print(line, flush=True)
    events.insert(0, line)
    del events[30:]
    if CLOUD_ON:
        event_queue.append((time.monotonic(), {"kind": msg.split(" ")[0], "message": msg}))
        event_ready.set()

def phrase(key, **values):
    language = state["language"]
    if language == "ar" and "n" in values:
        values["n"] = arabic_number(values["n"])
    return PHRASES[language][key].format(**values)

class Ultrasonic:
    def __init__(self, echo, trigger):
        self.trigger = trigger
        self.recent = deque(maxlen=7)
        self.updated = time.monotonic()
        self.edges = deque(maxlen=20)
        self.fell = threading.Event()
        self.chip = lgpio.gpiochip_open(0)
        lgpio.gpio_claim_output(self.chip, trigger, 0)
        lgpio.gpio_claim_alert(self.chip, echo, lgpio.BOTH_EDGES, lgpio.SET_PULL_NONE)
        self.callback = lgpio.callback(self.chip, echo, lgpio.BOTH_EDGES, self.edge)
        threading.Thread(target=self.loop, daemon=True).start()

    def edge(self, chip, gpio, level, tick):
        self.edges.append((level, tick))
        if level == 0:
            self.fell.set()

    def ping(self):
        self.edges.clear()
        self.fell.clear()
        lgpio.gpio_write(self.chip, self.trigger, 1)
        end = time.perf_counter() + 0.000015
        while time.perf_counter() < end:
            pass
        lgpio.gpio_write(self.chip, self.trigger, 0)
        if self.fell.wait(0.25):
            edges = list(self.edges)
            if len(edges) == 2 and edges[0][0] == 1 and edges[1][0] == 0:
                cm = (edges[1][1] - edges[0][1]) * 34326 / 2 / 1e9
                if cm >= 2:
                    self.recent.append(min(200.0, cm))
                    self.updated = time.monotonic()

    def loop(self):
        while True:
            try:
                self.ping()
            except Exception as e:
                print("Ultrasonic error:", e, flush=True)
                time.sleep(1)
            time.sleep(0.035)

    @staticmethod
    def settle(recent):
        near = [cm for cm in recent if cm < 200]
        if len(near) < 3:
            return 200.0
        near = sorted(near[-5:])
        return near[len(near) // 2]

    @property
    def distance(self):
        if time.monotonic() - self.updated > 1.5:
            raise OSError("ultrasonic sensor is not answering")
        return self.settle(list(self.recent)) / 100

sensor = Ultrasonic(echo=ECHO, trigger=TRIG)
buzzer = PWMOutputDevice(BUZZER_PIN, frequency=BUZZER_FREQ, initial_value=0)
touch = DigitalInputDevice(TOUCH_PIN, pull_up=None, active_state=True)
power = DigitalInputDevice(POWER_PIN, pull_up=None, active_state=True)

class LockedBus:
    def __init__(self, b):
        self._b = b
        self._lock = threading.Lock()
    def write_byte_data(self, *a):
        with self._lock:
            return self._b.write_byte_data(*a)
    def read_byte_data(self, *a):
        with self._lock:
            return self._b.read_byte_data(*a)
    def read_i2c_block_data(self, *a):
        with self._lock:
            return self._b.read_i2c_block_data(*a)

bus = LockedBus(SMBus(1))

def mpu_init():
    bus.write_byte_data(MPU_ADDR, 0x6B, 0)
    bus.write_byte_data(MPU_ADDR, 0x1A, 3)
    bus.write_byte_data(MPU_ADDR, 0x1C, 0)

def read_word(reg):
    hi, lo = bus.read_i2c_block_data(MPU_ADDR, reg, 2)
    v = (hi << 8) | lo
    return v - 65536 if v > 32767 else v

def read_accel():
    raw = [read_word(reg) / 16384 for reg in (0x3B, 0x3D, 0x3F)]
    if not any(raw):
        raise OSError("MPU6050 returned no data")
    return raw

def tilt_angle():
    cal = calibration["accel"]
    g = [(v - o) * k for v, o, k in zip(read_accel(), cal["offset"], cal["scale"])]
    total = math.hypot(*g)
    if cal["up"]:
        cos = sum(a * b for a, b in zip(g, cal["up"])) / total
    else:
        cos = abs(g["xyz".index(UP_AXIS)]) / total
    return math.degrees(math.acos(max(-1, min(1, cos))))

def true_distance(raw_cm):
    if raw_cm >= 199:
        return raw_cm
    cal = calibration["distance"]
    return max(0.0, raw_cm * cal["scale"] + cal["offset"])

def max_init():
    bus.write_byte_data(MAX_ADDR, 0x09, 0x40)
    time.sleep(0.1)
    bus.write_byte_data(MAX_ADDR, 0x08, 0x1F)
    bus.write_byte_data(MAX_ADDR, 0x09, 0x03)
    bus.write_byte_data(MAX_ADDR, 0x0A, 0x27)
    bus.write_byte_data(MAX_ADDR, 0x0C, calibration["pulse"]["led"])
    bus.write_byte_data(MAX_ADDR, 0x0D, calibration["pulse"]["led"])
    for r in (0x04, 0x05, 0x06):
        bus.write_byte_data(MAX_ADDR, r, 0)

def max_read():
    wr = bus.read_byte_data(MAX_ADDR, 0x04)
    rd = bus.read_byte_data(MAX_ADDR, 0x06)
    n = (wr - rd) & 0x1F
    out = []
    for _ in range(n):
        d = bus.read_i2c_block_data(MAX_ADDR, 0x07, 6)
        red = ((d[0] << 16) | (d[1] << 8) | d[2]) & 0x3FFFF
        ir = ((d[3] << 16) | (d[4] << 8) | d[5]) & 0x3FFFF
        out.append((red, ir))
    return out

def detrend(x, w=50):
    out = []
    for i in range(len(x)):
        s = x[max(0, i - 2):i + 3]
        b = x[max(0, i - w):i + w + 1]
        out.append(sum(s) / len(s) - sum(b) / len(b))
    return out

def analyze(red, ir):
    n = len(ir)
    dc_ir = sum(ir) / n
    dc_red = sum(red) / n
    sig_ir = detrend(ir)[50:-50]
    sig_red = detrend(red)[50:-50]
    m = len(sig_ir)
    rms_ir = (sum(v * v for v in sig_ir) / m) ** 0.5
    rms_red = (sum(v * v for v in sig_red) / m) ** 0.5
    if dc_ir == 0 or dc_red == 0 or rms_ir / dc_ir < 0.001:
        return None, None
    thr = 0.6 * rms_ir
    peaks = []
    for i in range(1, m - 1):
        if sig_ir[i] > thr and sig_ir[i] >= sig_ir[i - 1] and sig_ir[i] > sig_ir[i + 1]:
            if not peaks or i - peaks[-1] >= 40:
                peaks.append(i)
    bpm = None
    if len(peaks) >= 4:
        gaps = sorted(peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1))
        med = gaps[len(gaps) // 2]
        good = [g for g in gaps if abs(g - med) <= 0.25 * med]
        if len(good) >= 3:
            bpm = 60 * 100 / (sum(good) / len(good))
            if not 40 <= bpm <= 180:
                bpm = None
    spo2 = None
    if rms_red > 0 and rms_ir > 0:
        r = (rms_red / dc_red) / (rms_ir / dc_ir)
        spo2 = min(100, 110 - 25 * r)
        if spo2 < 70:
            spo2 = None
    return bpm, spo2

def make_status(bpm, spo2):
    msgs = []
    if bpm is not None:
        if bpm > HR_HIGH:
            msgs.append("HIGH heart rate")
        elif bpm < HR_LOW:
            msgs.append("LOW heart rate")
    if spo2 is not None and spo2 < SPO2_LOW:
        msgs.append("LOW oxygen")
    return ", ".join(msgs) or "Normal"

def read_power():
    out = subprocess.run(["vcgencmd", "pmic_read_adc"], capture_output=True, text=True, timeout=5).stdout
    rails = {}
    for name, kind, value in re.findall(r"(\w+)_([AV]) \w+\(\d+\)=([\d.]+)", out):
        rails.setdefault(name, {})[kind] = float(value)
    total = sum(r["A"] * r["V"] for r in rails.values() if len(r) == 2)
    return 1.1451 * total + 0.5879 if total > 0 else None

def minutes_left(percent, watts, history):
    if len(history) > 1:
        dropped = history[0][1] - percent
        hours = (time.monotonic() - history[0][0]) / 3600
        if dropped >= 5 and hours > 0.1:
            return round(percent / (dropped / hours) * 60)
    if not watts:
        return None
    return round(percent / 100 * PACK_WH * PACK_EFFICIENCY / watts * 60)

def shut_down():
    log("BATTERY critical, shutting down")
    speak_on_pi(phrase("shutdown"))
    buzzer.off()
    time.sleep(3)
    os.sync()
    result = subprocess.run(["systemctl", "poweroff"], capture_output=True, text=True, timeout=20)
    if result.returncode:
        log("SHUTDOWN not allowed, run the setup command once")

def battery_loop():
    started = time.monotonic()
    history = []
    watts = None
    warned = None
    critical = 0
    while True:
        try:
            hi, lo = bus.read_i2c_block_data(BATTERY_ADDR, 0x04, 2)
            vh, vl = bus.read_i2c_block_data(BATTERY_ADDR, 0x02, 2)
            exact = max(0.0, min(100.0, hi + lo / 256))
            percent = round(exact)
            volts = (((vh << 8) | vl) >> 4) * 0.00125
            charging = bool(power.value)
            state["battery"] = percent
            state["battery_v"] = round(volts, 2)
            state["charging"] = charging
            now_watts = read_power()
            if now_watts:
                watts = now_watts if watts is None else watts + 0.1 * (now_watts - watts)
            if charging:
                history.clear()
                warned = None
                critical = 0
                state["battery_min"] = None
            else:
                history.append((time.monotonic(), exact))
                state["battery_min"] = minutes_left(exact, watts, history)
                level = min((w for w in BATTERY_WARNINGS if percent <= w), default=None)
                empty = percent <= BATTERY_SHUTDOWN and volts < 3.6
                critical = critical + 1 if empty else 0
                if critical >= 2 and time.monotonic() - started > SHUTDOWN_GRACE:
                    shut_down()
                    critical = -30
                elif level is not None and (warned is None or level < warned):
                    warned = level
                    log(f"BATTERY low: {percent}%")
                    speak_later(phrase("battery_low", n=percent))
        except Exception as e:
            state["battery"] = state["battery_v"] = state["battery_min"] = state["charging"] = None
            print("Battery error:", e, flush=True)
        time.sleep(10)

def max_loop():
    red_buf, ir_buf = [], []
    last = 0
    hr_hist, sp_hist = [], []
    outlier_n = 0
    prev_status = "Normal"
    ready = False
    last_sample = 0
    while True:
        try:
            if not ready:
                max_init()
                ready = True
                last_sample = time.monotonic()
            samples = max_read()
            if samples:
                last_sample = time.monotonic()
            elif time.monotonic() - last_sample > 3:
                raise OSError("no samples")
            for r, i in samples:
                red_buf.append(r)
                ir_buf.append(i)
            del red_buf[:-500]
            del ir_buf[:-500]
            finger = len(ir_buf) >= 3 and sum(ir_buf[-3:]) / 3 > calibration["pulse"]["finger"]
            if finger and not state["finger"]:
                del red_buf[:-20]
                del ir_buf[:-20]
            state["finger"] = finger
            if not finger:
                red_buf.clear()
                ir_buf.clear()
                state["hr"] = state["spo2"] = None
                hr_hist.clear()
                sp_hist.clear()
                state["hr_status"] = "Place finger on sensor"
            elif len(ir_buf) >= 300 and time.time() - last > 1:
                last = time.time()
                bpm, spo2 = analyze(red_buf, ir_buf)
                if bpm is not None:
                    cur = state["hr"]
                    if cur is None or abs(bpm - cur) <= 12:
                        hr_hist.append(bpm)
                        outlier_n = 0
                    else:
                        outlier_n += 1
                        if outlier_n >= 5:
                            hr_hist[:] = [bpm]
                            outlier_n = 0
                    if hr_hist:
                        del hr_hist[:-9]
                        state["hr"] = round(sorted(hr_hist)[len(hr_hist) // 2])
                if spo2 is not None:
                    sp_hist.append(min(100, spo2 + calibration["pulse"]["spo2_offset"]))
                    del sp_hist[:-7]
                    state["spo2"] = round(sorted(sp_hist)[len(sp_hist) // 2])
                status = make_status(state["hr"], state["spo2"])
                state["hr_status"] = status
                if status != "Normal" and status != prev_status:
                    log(f"HEALTH WARNING: {status} (HR={state['hr']}, SpO2={state['spo2']})")
                prev_status = status
        except Exception as e:
            print("MAX30102 error:", e, flush=True)
            ready = False
            red_buf.clear()
            ir_buf.clear()
            hr_hist.clear()
            sp_hist.clear()
            state["finger"] = False
            state["hr"] = state["spo2"] = None
            state["hr_status"] = "Sensor not connected"
            time.sleep(2)
        time.sleep(0.05)

detect_request = threading.Event()
SPEAK_ON_PI = True
SPEAK_CONF = True
SPEAK_MAX = 3

speak_lock = threading.Lock()

def where(item):
    name = item["name"].capitalize()
    return f"{name} ahead" if item["side"] == "ahead" else f"{name} on the {item['side']}"

def say_where(item):
    name = item["name"]
    name = ARABIC_NAMES.get(name, name) if state["language"] == "ar" else name.capitalize()
    return phrase(item["side"], name=name)

def build_speech(items, conf=True, most=SPEAK_MAX):
    if not items:
        return phrase("nothing")
    best = {}
    for i in items:
        best.setdefault(say_where(i), i["conf"])
    comma, stop = (CLIP_BREAK, CLIP_BREAK) if state["language"] == "ar" else (", ", ". ")
    return stop.join(name + (comma + phrase("percent", n=c) if conf and SPEAK_CONF else "") for name, c in list(best.items())[:most])

voices = {}

def is_arabic(text):
    return any("\u0600" <= ch <= "\u06ff" for ch in text)

def join_clips(text, path):
    clips = [os.path.join(ARABIC_CLIPS, clip_name(part)) for part in text.split(CLIP_BREAK)]
    if not all(os.path.exists(clip) for clip in clips):
        return False
    with wave.open(path, "wb") as out:
        for n, clip in enumerate(clips):
            with wave.open(clip) as source:
                if n == 0:
                    out.setparams(source.getparams())
                pause = 0.4 if n == 0 else 0.2
                out.writeframes(bytes(int(source.getframerate() * pause) * source.getsampwidth()))
                out.writeframes(source.readframes(source.getnframes()))
    return True

def make_speech(text, path):
    if is_arabic(text):
        if join_clips(text, path):
            return
        print("Arabic clip missing:", text, flush=True)
        text = text.replace(CLIP_BREAK, ". ")
    from piper_tts import PiperVoice, SynthesisConfig
    language = "ar" if is_arabic(text) else "en"
    if language not in voices:
        voices[language] = PiperVoice.load(VOICE_FILES[language])
    voice = voices[language]
    with wave.open(path, "wb") as out:
        started = False
        for chunk in voice.synthesize(text, SynthesisConfig(length_scale=VOICE_SPEED)):
            if not started:
                out.setnchannels(chunk.sample_channels)
                out.setsampwidth(chunk.sample_width)
                out.setframerate(chunk.sample_rate)
                out.writeframes(bytes(int(chunk.sample_rate * 0.4) * chunk.sample_width))
                started = True
            out.writeframes(chunk.audio_int16_bytes)

def speak_on_pi(text):
    path = f"/tmp/smart_cane_voice_{os.getpid()}.wav"
    with speak_lock:
        try:
            make_speech(text, path)
            subprocess.run(["pw-play", path], timeout=30, check=True)
        except Exception as e:
            print("Voice error:", e, flush=True)
            try:
                subprocess.run(["espeak-ng", "-v", "ar" if is_arabic(text) else "en-us", "-s", "140", text], timeout=20)
            except Exception as e2:
                print("Speech failed:", e2, flush=True)

def speak_later(text):
    threading.Thread(target=speak_on_pi, args=(text,), daemon=True).start()

def switch_language():
    state["language"] = "en" if state["language"] == "ar" else "ar"
    speak_later(phrase("language"))
    log(f"LANGUAGE changed to {'Arabic' if state['language'] == 'ar' else 'English'}")
    try:
        with open(SETTINGS_FILE + ".new", "w") as f:
            json.dump({"language": state["language"]}, f)
        os.replace(SETTINGS_FILE + ".new", SETTINGS_FILE)
    except Exception as e:
        print("Settings not saved:", e, flush=True)

def speaker_connected():
    out = subprocess.run(["bluetoothctl", "info", SPEAKER_MAC], capture_output=True, text=True, timeout=10).stdout
    return "Connected: yes" in out

def select_speaker():
    for _ in range(10):
        out = subprocess.run(["wpctl", "status"], capture_output=True, text=True, timeout=10).stdout
        inside = False
        for line in out.splitlines():
            if "Sinks:" in line:
                inside = True
            elif "Sources:" in line:
                inside = False
            elif inside and SPEAKER_NAME in line:
                sink = line.replace("│", " ").replace("*", " ").split(".")[0].strip()
                chosen = subprocess.run(["wpctl", "set-default", sink], timeout=10).returncode == 0
                time.sleep(1)
                subprocess.run(["wpctl", "set-volume", sink, str(SPEAKER_VOLUME)], timeout=10)
                return chosen
        time.sleep(1)
    return False

def speaker_loop():
    while True:
        try:
            if not speaker_connected():
                state["speaker"] = False
                subprocess.run(["bluetoothctl", "power", "on"], capture_output=True, timeout=10)
                subprocess.run(["bluetoothctl", "connect", SPEAKER_MAC], capture_output=True, timeout=25)
            if not state["speaker"] and speaker_connected() and select_speaker():
                state["speaker"] = True
                log("Speaker connected")
                speak_on_pi(phrase("connected"))
        except Exception as e:
            state["speaker"] = False
            print("Speaker error:", e, flush=True)
        time.sleep(10)

picam = None

def init_camera():
    global picam
    if USE_PHONE_CAMERA:
        return
    try:
        from picamera2 import Picamera2
        picam = Picamera2()
        picam.configure(picam.create_preview_configuration(main={"size": CAM_SIZE, "format": "RGB888"}, sensor={"output_size": CAM_SENSOR, "bit_depth": 10}))
        picam.start()
        time.sleep(1.5)
        log("Camera ready")
    except Exception as e:
        if picam is not None:
            picam.close()
            picam = None
        log(f"Camera failed: {e}")

def grab_frame():
    if USE_PHONE_CAMERA:
        data = urllib.request.urlopen(CAMERA_URL, timeout=5).read()
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if picam is None:
        init_camera()
    if picam is None:
        raise RuntimeError("camera not started")
    return picam.capture_array()

def walk_rank(name):
    return 0 if name in WALK_MOVING else 1 if name in WALK_STILL else 2

def side_of(x):
    return "left" if x < SIDE_LEFT else "right" if x > SIDE_RIGHT else "ahead"

class WalkWatch:
    def __init__(self):
        self.before = set()
        self.told = {}
        self.spoke = -1000

    def check(self, items, now):
        near = [i for i in items if i["size"] >= WALK_NEAR.get(i["name"], WALK_OTHER)]
        steady = [i for i in near if i["name"] in self.before]
        self.before = {i["name"] for i in near}
        if now - self.spoke < WALK_GAP:
            return []
        fresh = {}
        for i in sorted(steady, key=lambda x: (walk_rank(x["name"]), -x["size"])):
            key = (i["name"], i["side"])
            when, size = self.told.get(key, (-1000, 0))
            repeat = WALK_REPEAT if i["name"] in WALK_MOVING else WALK_REPEAT_STILL
            if key not in fresh and (now - when >= repeat or i["size"] >= size * WALK_CLOSER):
                fresh[key] = i
        chosen = list(fresh.items())[:WALK_MAX]
        for key, i in chosen:
            self.told[key] = (now, i["size"])
            self.spoke = now
        return [i for _, i in chosen]

def read_boxes(model, result):
    items = []
    for b in result.boxes:
        x, _, w, h = (float(v) for v in b.xywhn[0])
        items.append({"name": model.names[int(b.cls)], "conf": round(float(b.conf) * 100),
                      "side": side_of(x), "size": h})
    return items

def set_walk(on, reason=None):
    state["walk"] = on
    log("WALK mode on" if on else "WALK mode off")
    speak_later(phrase(reason or ("walk_on" if on else "walk_off")))

def toggle_walk():
    status = state["detect"]["status"]
    if not state["walk"] and (status.startswith("Loading") or status == "Model error"):
        speak_later(phrase("not_ready"))
    else:
        set_walk(not state["walk"])

def walk_step(model, watch):
    result = model(grab_frame(), conf=WALK_CONF, verbose=False)[0]
    items = read_boxes(model, result)
    if speak_lock.locked() or not state["walk"]:
        return
    alerts = watch.check(items, time.monotonic())
    if alerts:
        text = build_speech(alerts, conf=False, most=WALK_MAX)
        print("Walk alert:", ", ".join(where(i) for i in alerts), flush=True)
        speak_later(text)

def detect_worker():
    d = state["detect"]
    init_camera()
    try:
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(3)
        model = YOLO(MODEL_PATH)
        model(np.zeros((640, 640, 3), np.uint8), verbose=False)
    except Exception as e:
        d["status"] = "Model error"
        d["text"] = "Model error: " + str(e)
        log("AI model failed to load: " + str(e))
        return
    d["status"] = "Ready"
    log("AI model loaded")
    watch = None
    failures = 0
    while True:
        if not detect_request.wait(WALK_PAUSE):
            if not state["walk"]:
                watch = None
                failures = 0
                continue
            watch = watch or WalkWatch()
            try:
                walk_step(model, watch)
                failures = 0
            except Exception as e:
                failures += 1
                print("Walk mode error:", e, flush=True)
                if failures >= 3 and state["walk"]:
                    set_walk(False, "walk_failed")
            continue
        detect_request.clear()
        try:
            t0 = time.time()
            frame = grab_frame()
            r = model(frame, conf=MIN_CONF, verbose=False)[0]
            items = read_boxes(model, r)
            items.sort(key=lambda x: -x["conf"])
            items = items[:6]
            cv2.imwrite(LAST_IMG, r.plot())
            text = ", ".join(f"{where(i)} ({i['conf']}%)" for i in items) or "No objects detected"
            d["items"] = items
            d["text"] = text
            d["time"] = time.strftime("%H:%M:%S")
            d["stamp"] = time.time()
            d["status"] = "Ready"
            log(f"DETECT ({time.time() - t0:.1f}s): {text}")
            if SPEAK_ON_PI:
                speak_later(build_speech(items))
        except Exception as e:
            d["status"] = "Detection error"
            d["text"] = "Error: " + str(e)
            log(f"DETECT FAILED: {e}")

def telegram_send(method, fields, spoken=False):
    telegram_queue.append((time.monotonic(), method, fields, spoken))
    telegram_ready.set()

def telegram_loop():
    failures = 0
    apologised = None
    while True:
        if not telegram_queue:
            telegram_ready.wait()
            telegram_ready.clear()
            continue
        queued, method, fields, spoken = telegram_queue[0]
        fields = dict(fields)
        waited = time.monotonic() - queued
        if waited > 60 and "text" in fields:
            fields["text"] += f"\n⚠️ Delayed {int(waited // 60)} min (no internet)"
        try:
            url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/{method}"
            data = urllib.parse.urlencode(fields).encode("utf-8")
            urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10).close()
            telegram_queue.popleft()
            failures = 0
            if method == "sendMessage":
                log("Telegram alert sent successfully")
            if spoken:
                speak_later(phrase("sos_sent"))
        except Exception as e:
            code = getattr(e, "code", None)
            if code is not None and 400 <= code < 500 and code != 429:
                telegram_queue.popleft()
                log(f"Telegram rejected the alert: {e}")
                if spoken:
                    speak_later(phrase("sos_failed"))
                continue
            failures += 1
            if spoken and apologised != queued:
                apologised = queued
                speak_later(phrase("sos_waiting"))
            if failures == 1:
                log(f"Telegram failed, will keep retrying: {e}")
            time.sleep(min(30, 2 * failures))

def sb_insert(table, row):
    req = urllib.request.Request(
        f"{SUPABASE_URL}/rest/v1/{table}",
        data=json.dumps(row).encode("utf-8"),
        headers={
            "apikey": SUPABASE_SECRET,
            "Content-Type": "application/json",
            "Prefer": "return=minimal",
        },
    )
    try:
        urllib.request.urlopen(req, timeout=5).close()
        return 201
    except urllib.error.HTTPError as e:
        print("Supabase error:", e.code, e.read()[:200], flush=True)
        return e.code
    except Exception as e:
        print("Supabase error:", e, flush=True)
        return 0

def event_loop():
    while True:
        if not event_queue:
            event_ready.wait()
            event_ready.clear()
            continue
        item = event_queue[0]
        queued, row = item
        waited = time.monotonic() - queued
        if waited > 5:
            row = {**row, "created_at": (datetime.now(timezone.utc) - timedelta(seconds=waited)).isoformat()}
        code = sb_insert("events", row)
        if code == 201 or (400 <= code < 500 and code != 429):
            try:
                event_queue.remove(item)
            except ValueError:
                pass
        else:
            time.sleep(3)

def gps_fresh():
    g = state["gps"]
    return g["fix"] and time.monotonic() - g["updated"] < GPS_FRESH

def cloud_loop():
    skip = 0
    retry_at = 0
    while True:
        if CLOUD_ON:
            row = {
                "distance": state["distance"], "tilt": state["tilt"],
                "fallen": state["fallen"], "hr": state["hr"],
                "spo2": state["spo2"], "touch": state["touch"],
            }
            g = state["gps"]
            fresh = gps_fresh()
            extras = [
                {"battery_min": state["battery_min"], "charging": state["charging"]},
                {"battery": state["battery"], "lat": g["lat"] if fresh else None, "lon": g["lon"] if fresh else None},
            ]
            if time.monotonic() >= retry_at:
                skip = 0
            while True:
                full = dict(row)
                for extra in extras[skip:]:
                    full.update(extra)
                if sb_insert("readings", full) != 400 or skip == len(extras):
                    break
                skip += 1
                retry_at = time.monotonic() + 60
                print("Run supabase_update.sql to store all battery and location data", flush=True)
        time.sleep(CLOUD_INTERVAL)

def nmea_ok(line):
    if not line.startswith("$") or "*" not in line:
        return False
    body, given = line[1:].rsplit("*", 1)
    total = 0
    for ch in body:
        total ^= ord(ch)
    try:
        return total == int(given[:2], 16)
    except ValueError:
        return False

def nmea_to_deg(v, hemi):
    if not v:
        return None
    d = int(float(v) / 100)
    deg = d + (float(v) - d * 100) / 60
    return -deg if hemi in ("S", "W") else deg

def gps_loop():
    g = state["gps"]
    while True:
        try:
            import serial
            with serial.Serial(GPS_PORT, GPS_BAUD, timeout=1) as ser:
                while True:
                    line = ser.readline().decode("ascii", errors="ignore").strip()
                    if not nmea_ok(line):
                        continue
                    p = line.split("*")[0].split(",")
                    kind = p[0][3:]
                    if kind == "RMC" and len(p) > 6:
                        if p[2] == "A" and p[3] and p[5]:
                            g["lat"] = nmea_to_deg(p[3], p[4])
                            g["lon"] = nmea_to_deg(p[5], p[6])
                            g["fix"] = True
                            g["updated"] = time.monotonic()
                        else:
                            g["fix"] = False
                    elif kind == "GGA" and len(p) > 7 and p[7].isdigit():
                        g["sats"] = int(p[7])
        except Exception as e:
            g["fix"] = False
            print("GPS error:", e, flush=True)
            time.sleep(3)

def nmcli(*args, timeout=15):
    result = subprocess.run(["nmcli", *args], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "nmcli failed")
    return result.stdout

def saved_wifi():
    saved = {}
    for line in nmcli("-t", "-f", "UUID,TYPE", "connection", "show").splitlines():
        uuid, kind = line.split(":", 1)
        if kind == "802-11-wireless":
            saved[nmcli("-e", "no", "-g", "802-11-wireless.ssid", "connection", "show", uuid).strip()] = uuid
    return saved

def visible_wifi(rescan):
    signals = {}
    current = None
    out = nmcli("-t", "-e", "no", "-f", "IN-USE,SIGNAL,SSID", "device", "wifi", "list", "--rescan", "yes" if rescan else "no", timeout=30)
    for line in out.splitlines():
        used, signal_now, ssid = line.split(":", 2)
        if used == "*":
            current = (ssid, int(signal_now))
        if ssid:
            signals[ssid] = max(signals.get(ssid, 0), int(signal_now))
    return signals, current

def internet_works():
    for host in ("1.1.1.1", "8.8.8.8"):
        try:
            socket.create_connection((host, 443), timeout=4).close()
            return True
        except OSError:
            pass
    return False

class WifiPicker:
    def __init__(self):
        self.avoid = {}
        self.online = time.monotonic()
        self.weak = 0

    def choices(self, signals, saved, now, skip=None):
        found = [ssid for ssid in signals if ssid in saved and ssid != skip and self.avoid.get(ssid, 0) <= now]
        return sorted(found, key=lambda ssid: -signals[ssid])

    def join(self, names, saved, now):
        for ssid in names:
            print(f"Wi-Fi: trying {ssid}", flush=True)
            try:
                nmcli("--wait", "25", "connection", "up", "uuid", saved[ssid], timeout=35)
                self.online = time.monotonic()
                self.weak = 0
                print(f"Wi-Fi: connected to {ssid}", flush=True)
                return True
            except Exception as e:
                if "authorized" in str(e).lower():
                    raise PermissionError("run setup_permissions.sh once to let the cane change Wi-Fi")
                self.avoid[ssid] = now + 60
                print(f"Wi-Fi: {ssid} failed:", e, flush=True)
        return False

    def step(self):
        now = time.monotonic()
        signals, current = visible_wifi(False)
        if current is None:
            signals, current = visible_wifi(True)
            if current is None:
                saved = saved_wifi()
                self.join(self.choices(signals, saved, now) or [s for s in signals if s in saved], saved, now)
                return
        ssid, strength = current
        if internet_works():
            self.online = now
        self.weak = self.weak + 1 if strength < WIFI_WEAK else 0
        no_internet = now - self.online > WIFI_NO_INTERNET
        if not no_internet and self.weak < 3:
            return
        signals, _ = visible_wifi(True)
        saved = saved_wifi()
        others = self.choices(signals, saved, now, skip=ssid)
        if no_internet:
            self.avoid[ssid] = now + WIFI_AVOID
        else:
            others = [s for s in others if signals[s] >= strength + WIFI_BETTER]
        self.weak = 0
        if others and not self.join(others, saved, now) and ssid in saved:
            self.avoid.pop(ssid, None)
            self.join([ssid], saved, now)
        self.online = time.monotonic()

def wifi_loop():
    picker = WifiPicker()
    while True:
        pause = WIFI_CHECK
        try:
            picker.step()
        except PermissionError as e:
            print("Wi-Fi:", e, flush=True)
            pause = 300
        except Exception as e:
            print("Wi-Fi error:", e, flush=True)
        time.sleep(pause)

def location_text():
    g = state["gps"]
    if g["lat"] is None:
        return "No GPS fix yet", None
    age = int(time.monotonic() - g["updated"])
    note = "" if gps_fresh() else f" (last known, {age}s ago)"
    link = f"https://maps.google.com/?q={g['lat']:.6f},{g['lon']:.6f}"
    return f"{g['lat']:.6f}, {g['lon']:.6f}{note}", link

def show(value, unit=""):
    return "--" if value is None else f"{value}{unit}"

def send_alert(title, snap, spoken=False):
    place, link = location_text()
    telegram_send("sendMessage", {"chat_id": TELEGRAM_CHAT_ID, "text": (
        f"{title}\n"
        f"⏰ Time: {time.strftime('%H:%M:%S')}\n"
        f"📐 Tilt Angle: {show(snap['tilt'], '°')} (Fallen: {'yes' if snap['fallen'] else 'no'})\n"
        f"📏 Obstacle Distance: {show(snap['distance'], ' cm')}\n"
        f"❤️ Heart Rate: {show(snap['hr'], ' bpm')}\n"
        f"🩸 Blood Oxygen: {show(snap['spo2'], '%')}\n"
        f"🔋 Battery: {show(snap['battery'], '%')}\n"
        f"📍 Location: {place}\n"
        f"🗺 Map: {link or 'not available'}"
    )}, spoken)
    g = state["gps"]
    if g["lat"] is not None:
        telegram_send("sendLocation", {"chat_id": TELEGRAM_CHAT_ID, "latitude": g["lat"], "longitude": g["lon"]})

def snapshot():
    return {k: state[k] for k in ("distance", "tilt", "fallen", "hr", "spo2", "battery")}

def describe(snap):
    return (f"Tilt {show(snap['tilt'], '°')}, distance {show(snap['distance'], ' cm')}, "
            f"heart {show(snap['hr'], ' bpm')}, oxygen {show(snap['spo2'], '%')}, location {location_text()[0]}")

def telegram_call(method, fields, timeout=10):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/{method}"
    data = urllib.parse.urlencode(fields).encode("utf-8")
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=timeout) as r:
        return json.loads(r.read())["result"]

def battery_text():
    if state["battery"] is None:
        return "not available"
    if state["charging"]:
        return f"{state['battery']}% (charging)"
    left = state["battery_min"]
    return f"{state['battery']}%" + ("" if left is None else f" (about {left // 60} h {left % 60} min left)")

def pulse_text(value, unit):
    return f"{value}{unit}" if value is not None else "no finger on the sensor" if not state["finger"] else "measuring..."

def where_text():
    place, link = location_text()
    return f"📍 Location: {place}\n🗺 Map: {link or 'not available'}\n🔋 Battery: {battery_text()}\n❤️ Heart Rate: {pulse_text(state['hr'], ' bpm')}"

def status_text():
    place, link = location_text()
    cane = "⚠️ has fallen" if state["fallen"] else "upright" if state["tilt"] is not None else "tilt not available"
    sos = state["sos"]["time"] if state["sos"] else "none since the cane started"
    return (
        f"🦯 Smart Cane at {time.strftime('%H:%M:%S')}\n"
        f"📐 Cane: {cane}\n"
        f"❤️ Heart Rate: {pulse_text(state['hr'], ' bpm')}\n"
        f"🩸 Blood Oxygen: {pulse_text(state['spo2'], '%')}\n"
        f"🔋 Battery: {battery_text()}\n"
        f"📏 Obstacle Distance: {show(state['distance'], ' cm')}\n"
        f"🚨 Last SOS: {sos}\n"
        f"📍 Location: {place}\n"
        f"🗺 Map: {link or 'not available'}"
    )

HELP_TEXT = "/where - location, battery and heart rate\n/status - everything about the cane\n/find - make the cane beep until it is found\n/stop - stop the beeping"

def start_finding():
    state["finding"] = time.monotonic()
    log("FIND the cane is beeping")

def stop_finding(reason):
    if state["finding"]:
        state["finding"] = False
        log(f"FIND stopped: {reason}")
        return True
    return False

def cane_found(reason):
    if stop_finding(reason):
        telegram_send("sendMessage", {"chat_id": TELEGRAM_CHAT_ID, "text": f"✅ Beeping stopped: {reason}"})

def answer_command(text, age=0):
    command = text.split()[0].split("@")[0].lower() if text.strip() else ""
    if command == "/where":
        reply = where_text()
    elif command == "/status":
        reply = status_text()
    elif command == "/find" and age > 120:
        reply = "The cane was offline when you sent /find. Send it again if you still need it."
    elif command == "/find":
        start_finding()
        reply = f"🔊 The cane is beeping now. It stops when someone touches the sensor or picks the cane up, when you send /stop, or after {FIND_LIMIT // 60} minutes."
    elif command == "/stop":
        reply = "🔇 Beeping stopped" if stop_finding("stopped from Telegram") else "The cane is not beeping"
    elif command in ("/start", "/help"):
        reply = HELP_TEXT
    else:
        return
    telegram_call("sendMessage", {"chat_id": TELEGRAM_CHAT_ID, "text": reply})
    g = state["gps"]
    if command == "/where" and g["lat"] is not None:
        telegram_call("sendLocation", {"chat_id": TELEGRAM_CHAT_ID, "latitude": g["lat"], "longitude": g["lon"]})
    log(f"COMMAND {command} answered")

def command_loop():
    offset = None
    while True:
        try:
            if offset is None:
                telegram_call("setMyCommands", {"commands": json.dumps([
                    {"command": "where", "description": "Location, battery and heart rate"},
                    {"command": "status", "description": "Everything about the cane"},
                    {"command": "find", "description": "Make the cane beep until it is found"},
                    {"command": "stop", "description": "Stop the beeping"},
                ])})
                old = telegram_call("getUpdates", {"offset": -1, "timeout": 0})
                offset = old[-1]["update_id"] + 1 if old else 0
            updates = telegram_call("getUpdates", {
                "offset": offset, "timeout": 25, "allowed_updates": json.dumps(["message"]),
            }, timeout=35)
            for update in updates:
                offset = update["update_id"] + 1
                message = update.get("message", {})
                if str(message.get("chat", {}).get("id")) == TELEGRAM_CHAT_ID:
                    answer_command(message.get("text", ""), time.time() - message.get("date", time.time()))
        except Exception as e:
            print("Telegram command error:", e, flush=True)
            time.sleep(5)

def trigger_sos():
    snap = snapshot()
    state["sos"] = {
        "time": time.strftime("%H:%M:%S"),
        "data": snap,
        "location": location_text()[0],
    }
    log(f"SOS TRIGGERED! {describe(snap)}")
    send_alert("🚨 EMERGENCY SOS ALERT from Smart Cane! 🚨", snap, spoken=True)
    for _ in range(3):
        buzzer.on(); time.sleep(0.1)
        buzzer.off(); time.sleep(0.1)

def trigger_fall_alert():
    log("FALL ALERT triggered")
    send_alert("⚠️ FALL ALERT: the Smart Cane has fallen and was not picked up", snapshot())

def buzzer_level(dist):
    near = (OBSTACLE_CM - dist) / (OBSTACLE_CM - BUZZER_FULL_CM)
    near = max(0.0, min(1.0, near))
    return BUZZER_MIN + (1 - BUZZER_MIN) * near ** 2

class Every:
    def __init__(self, gap):
        self.gap, self.last = gap, -1000
    def ready(self):
        if time.monotonic() - self.last < self.gap:
            return False
        self.last = time.monotonic()
        return True

class TouchPad:
    def __init__(self):
        self.contacts = []
        self.error = None
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            try:
                if touch.value == calibration["touch"]["active"]:
                    now = time.monotonic()
                    if self.contacts and now - self.contacts[-1][1] <= TAP_BREAK:
                        self.contacts[-1][1] = now
                    else:
                        self.contacts.append([now, now])
                self.error = None
            except Exception as e:
                self.error = e
            time.sleep(0.005)

def only_taps(contacts):
    return all(end - start <= TAP_LONGEST for start, end in contacts)

def main_loop():
    tilt_since = None
    fall_since = None
    fall_sent = False
    tilt_ready = False
    tilt_ok = time.monotonic()
    pad = TouchPad()
    latched = hinted = switched = False
    obstacle = False
    level = 0.0
    dist = None
    last_sos = last_detect = -1000
    obstacle_log = Every(OBSTACLE_LOG_GAP)
    tilt_retry = Every(2)
    errors = {name: Every(2) for name in ("distance", "tilt", "touch", "buzzer")}

    def report(name, e):
        if errors[name].ready():
            print(f"{name} error:", e, flush=True)

    while True:
        now = time.monotonic()

        try:
            dist = true_distance(sensor.distance * 100)
            state["distance"] = round(dist, 1)
            was = obstacle
            obstacle = dist < (OBSTACLE_CLEAR_CM if was else OBSTACLE_CM)
            state["obstacle"] = obstacle
            if obstacle and not was and obstacle_log.ready():
                log(f"OBSTACLE detected at {dist:.0f} cm")
        except Exception as e:
            dist = None
            obstacle = False
            state["distance"] = None
            state["obstacle"] = False
            report("distance", e)

        try:
            if tilt_ready or tilt_retry.ready():
                if not tilt_ready:
                    mpu_init()
                    time.sleep(0.05)
                angle = tilt_angle()
                tilt_ready = True
                tilt_ok = now
                state["tilt"] = round(angle, 1)
                if angle > TILT_LIMIT:
                    if tilt_since is None:
                        tilt_since = now
                    if now - tilt_since >= TILT_SECONDS and not state["fallen"]:
                        state["fallen"] = True
                        fall_since = now
                        fall_sent = False
                        log(f"CANE FALLEN (tilt {angle:.0f} deg)")
                else:
                    tilt_since = None
                    if state["fallen"] and angle < TILT_RESET:
                        state["fallen"] = False
                        log("Cane picked up")
                        cane_found("the cane was picked up")
        except Exception as e:
            tilt_ready = False
            tilt_since = None
            state["tilt"] = None
            if now - tilt_ok > 10:
                state["fallen"] = False
            report("tilt", e)

        try:
            if state["fallen"] and not fall_sent and now - fall_since >= FALL_ALERT_DELAY:
                fall_sent = True
                trigger_fall_alert()

            if state["finding"] and now - state["finding"] > FIND_LIMIT:
                cane_found("nobody found it in time")

            if pad.error:
                raise pad.error
            contacts = list(pad.contacts)
            held = contacts[-1][1] - contacts[0][0] if contacts else 0
            grace = TAP_GRACE if only_taps(contacts) else TOUCH_GRACE
            touched = bool(contacts) and now - contacts[-1][1] < grace
            state["touch"] = touched
            if touched:
                if state["finding"]:
                    latched = True
                    cane_found("someone touched the cane")
                if not latched:
                    if held >= SOS_HOLD and not hinted:
                        hinted = True
                        speak_later(phrase("hold_hint"))
                    if held >= LANGUAGE_HOLD and not switched:
                        switched = True
                        switch_language()
                    if held >= SOS_FORCE_HOLD and now - last_sos > 30:
                        latched = True
                        last_sos = now
                        trigger_sos()
            elif contacts:
                if not latched and not switched:
                    if held >= SOS_HOLD:
                        if now - last_sos > 30:
                            last_sos = now
                            trigger_sos()
                    elif only_taps(contacts) and len(contacts) >= TAPS_FOR_WALK:
                        toggle_walk()
                    elif held >= DETECT_HOLD and now - last_detect > DETECT_COOLDOWN:
                        last_detect = now
                        st = state["detect"]["status"]
                        if st.startswith("Loading"):
                            log("AI model still loading, try again in a few seconds")
                        elif st == "Model error":
                            log("AI model is not available")
                        elif st != "Detecting...":
                            state["detect"]["status"] = "Detecting..."
                            detect_request.set()
                            buzzer.on(); time.sleep(0.15); buzzer.off()
                del pad.contacts[:len(contacts)]
                latched = hinted = switched = False
        except Exception as e:
            report("touch", e)

        try:
            if state["finding"]:
                level = 1.0 if (now - state["finding"]) % 0.6 < 0.35 else 0.0
            elif state["fallen"]:
                level = 1.0
            elif obstacle and dist is not None:
                target = buzzer_level(dist)
                level = target if level == 0 else level + BUZZER_SMOOTH * (target - level)
            else:
                level = 0.0
            if abs(buzzer.value - level) > 0.01 or (level in (0.0, 1.0) and buzzer.value != level):
                buzzer.value = level
        except Exception as e:
            report("buzzer", e)
        time.sleep(0.03)

app = Flask(__name__)

PAGE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smart Cane</title>
<style>
  body { font-family: Arial; background: #f2f2f2; margin: 0; padding: 20px; text-align: center; }
  .grid { display: flex; flex-wrap: wrap; gap: 15px; justify-content: center; }
  .card { background: #2e9e4f; color: white; border-radius: 16px; padding: 20px 30px; min-width: 220px; }
  .card.bad { background: #d32f2f; }
  .card.off { background: #777; }
  .big { font-size: 42px; margin: 8px 0; }
  #sos { background: #b71c1c; color: white; padding: 15px; border-radius: 12px; margin: 15px auto; max-width: 700px; display: none; }
  #c_det { max-width: 640px; margin: 20px auto; }
  #shot { display: none; max-width: 100%; border-radius: 12px; margin-top: 12px; }
  #log { text-align: left; background: white; max-width: 700px; margin: 20px auto; padding: 15px;
         border-radius: 12px; font-family: monospace; font-size: 14px; min-height: 100px; }
</style>
</head>
<body>
<h1>Smart Cane</h1>
<div id="sos"></div>
<div class="grid">
  <div class="card" id="c_dist"><div>Distance</div><div class="big" id="dist">--</div><div id="dist_msg"></div></div>
  <div class="card" id="c_tilt"><div>Tilt</div><div class="big" id="tilt">--</div><div id="tilt_msg"></div></div>
  <div class="card" id="c_hr"><div>Heart / Oxygen</div><div class="big" id="hr">--</div><div id="hr_msg"></div></div>
  <div class="card" id="c_bat"><div>Battery</div><div class="big" id="bat">--</div><div id="bat_msg"></div></div>
  <div class="card off" id="c_touch"><div>Touch (1s = photo | 3 taps = walking mode | 5s = SOS | 10s = language)</div><div class="big" id="touch">--</div></div>
</div>
<div class="card off" id="c_det">
  <div>AI Detection</div>
  <div class="big" style="font-size:28px" id="det_text">--</div>
  <div id="det_meta"></div>
  <img id="shot">
</div>
<h3>Event Log</h3>
<div id="log"></div>
<script>
let lastStamp = 0;
function cls(id, bad) { document.getElementById(id).className = 'card' + (bad ? ' bad' : ''); }
async function update() {
  try {
    const s = await (await fetch('/data')).json();
    document.getElementById('dist').innerText = s.distance === null ? '--' : s.distance + ' cm';
    document.getElementById('dist_msg').innerText = s.obstacle ? 'OBSTACLE!' : 'Path clear';
    cls('c_dist', s.obstacle);
    document.getElementById('tilt').innerText = (s.tilt ?? '--') + '°';
    document.getElementById('tilt_msg').innerText = s.fallen ? 'CANE FALLEN!' : 'Upright';
    cls('c_tilt', s.fallen);
    document.getElementById('hr').innerText = (s.hr ?? '--') + ' bpm / ' + (s.spo2 ?? '--') + '%';
    document.getElementById('hr_msg').innerText = s.hr_status;
    cls('c_hr', s.hr_status !== 'Normal' && s.finger);
    document.getElementById('bat').innerText = (s.battery ?? '--') + '%';
    document.getElementById('bat_msg').innerText = s.charging ? 'Charging' : s.battery_min === null ? '' : 'about ' + Math.floor(s.battery_min / 60) + ' h ' + s.battery_min % 60 + ' min left';
    cls('c_bat', s.battery !== null && s.battery <= 20);
    document.getElementById('touch').innerText = s.touch ? 'TOUCHED' : 'idle';
    document.getElementById('c_touch').className = 'card' + (s.touch ? '' : ' off');
    const d = s.detect;
    document.getElementById('det_text').innerText = d.text || '--';
    document.getElementById('det_meta').innerText = d.status + (d.time ? '  |  last: ' + d.time : '');
    document.getElementById('c_det').className = 'card' + (d.items.length ? '' : ' off');
    if (d.stamp && d.stamp !== lastStamp) {
      lastStamp = d.stamp;
      const im = document.getElementById('shot');
      im.src = '/last.jpg?t=' + d.stamp;
      im.style.display = 'block';
    }
    const sos = document.getElementById('sos');
    if (s.sos) {
      sos.style.display = 'block';
      sos.innerText = 'SOS at ' + s.sos.time + ' | ' + JSON.stringify(s.sos.data) + ' | ' + s.sos.location;
    }
    document.getElementById('log').innerText = s.events.join('\\n');
  } catch (e) {}
}
setInterval(update, 300);
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return PAGE

@app.route("/data")
def data():
    return jsonify({**state, "events": events})

@app.route("/last.jpg")
def last_img():
    return send_file(LAST_IMG, mimetype="image/jpeg")

def stop(*_):
    raise SystemExit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    for loop in (main_loop, max_loop, battery_loop, detect_worker, cloud_loop, event_loop, telegram_loop, command_loop, gps_loop, speaker_loop, wifi_loop):
        threading.Thread(target=loop, daemon=True).start()
    log("System started")
    try:
        app.run(host="0.0.0.0", port=5000)
    finally:
        buzzer.close()
