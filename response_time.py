import csv, os, statistics, sys, threading, time
from collections import deque

import smart_cane as cane

RESULTS = os.path.join(cane.BASE_DIR, "response_time.csv")
TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
LIMITS = {"obstacle": 3.0, "voice": 5.0, "sos": 10.0}
NAMES = {
    "obstacle": "Obstacle under 50 cm to buzzer",
    "voice": "End of short touch to spoken result",
    "sos": "End of long touch to Telegram message",
}


class FakeTouch:
    value = 0


class WatchedEchoes(deque):
    first_near = None

    def append(self, cm):
        super().append(cm)
        if cane.true_distance(cm) >= cane.OBSTACLE_CM:
            WatchedEchoes.first_near = None
        elif WatchedEchoes.first_near is None:
            WatchedEchoes.first_near = time.perf_counter()


def wait_for(check, seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if check():
            return time.perf_counter()
        time.sleep(0.001)
    return None


def test_obstacle():
    print("Keep the space in front clear ...", flush=True)
    clear_since = time.perf_counter()
    while time.perf_counter() - clear_since < 1:
        if cane.state["obstacle"] or cane.buzzer.value > 0:
            clear_since = time.perf_counter()
        time.sleep(0.01)
    WatchedEchoes.first_near = None
    print("Now put your hand in front of the sensor", flush=True)
    done = wait_for(lambda: cane.buzzer.value > 0 and WatchedEchoes.first_near, 30)
    return done - WatchedEchoes.first_near if done else None


def test_voice():
    speech_started.clear()
    cane.touch.value = 1
    time.sleep(1.3)
    cane.touch.value = 0
    start = time.perf_counter()
    if not speech_started.wait(20):
        return None
    seconds = speech_time[0] - start
    with cane.speak_lock:
        pass
    time.sleep(3)
    return seconds


def test_sos():
    start = time.perf_counter()
    sos_accepted.clear()
    threading.Thread(target=cane.trigger_sos, daemon=True).start()
    done = accepted_time[0] if sos_accepted.wait(60) else None
    time.sleep(2)
    return done - start + cane.TOUCH_GRACE if done else None


speech_started = threading.Event()
speech_time = [0]
sos_accepted = threading.Event()
accepted_time = [0]
real_run = cane.subprocess.run
real_send = cane.telegram_send


class WatchedQueue(deque):
    def popleft(self):
        accepted_time[0] = time.perf_counter()
        sos_accepted.set()
        return super().popleft()


def watched_run(command, *args, **kwargs):
    if command[0] == "pw-play":
        speech_time[0] = time.perf_counter()
        speech_started.set()
    return real_run(command, *args, **kwargs)


def test_send(method, fields, spoken=False):
    if method == "sendMessage":
        real_send(method, {**fields, "text": "TEST - response time\n" + fields["text"]})


def summary(name, times):
    if not times:
        print(f"{NAMES[name]}: no result")
        return
    spread = statistics.stdev(times) if len(times) > 1 else 0
    verdict = "PASS" if statistics.mean(times) <= LIMITS[name] else "FAIL"
    print(f"{NAMES[name]}: average {statistics.mean(times):.3f} s, SD {spread:.3f} s, "
          f"maximum {max(times):.3f} s, trials {len(times)}, limit {LIMITS[name]:.0f} s, {verdict}")


def main():
    tests = {"obstacle": test_obstacle, "voice": test_voice, "sos": test_sos}
    chosen = sys.argv[1] if len(sys.argv) > 1 else "all"
    if chosen != "all" and chosen not in tests:
        print("Use: response_time.py [all | obstacle | voice | sos] [number of trials]")
        return
    cane.CLOUD_ON = False
    cane.touch = FakeTouch()
    cane.calibration["touch"]["active"] = 1
    cane.subprocess.run = watched_run
    cane.telegram_send = test_send
    cane.telegram_queue = WatchedQueue(maxlen=100)
    cane.sensor.recent = WatchedEchoes(maxlen=7)
    for loop in (cane.main_loop, cane.max_loop, cane.battery_loop, cane.detect_worker, cane.telegram_loop, cane.gps_loop):
        threading.Thread(target=loop, daemon=True).start()
    print("Loading the camera and the AI model ...", flush=True)
    if not wait_for(lambda: cane.state["detect"]["status"] in ("Ready", "Model error"), 60):
        print("The AI model did not load")
    results = {}
    with open(RESULTS, "w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["test", "trial", "seconds"])
        for name in tests if chosen == "all" else [chosen]:
            results[name] = []
            for trial in range(1, TRIALS + 1):
                seconds = tests[name]()
                if seconds is None:
                    print(f"{name} {trial}: no answer", flush=True)
                    table.writerow([name, trial, ""])
                    continue
                results[name].append(seconds)
                table.writerow([name, trial, f"{seconds:.4f}"])
                f.flush()
                print(f"{name} {trial}: {seconds:.3f} s", flush=True)
    print()
    for name, times in results.items():
        summary(name, times)
    print("Saved in", RESULTS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        cane.buzzer.off()
        cane.buzzer.close()
        os._exit(0)
