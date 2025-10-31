import threading
import time
import sqlite3
import datetime
import requests
import numpy as np
import cv2
from flask import Flask, render_template, jsonify

# Konfigurasi utama
STREAM_SNAPSHOT_URL = "http://192.168.43.1:8080/photo.jpg"  # Ganti dengan IP kamera HP
DB_PATH = "people.db"
DETECT_INTERVAL = 5
CASCADE_PATH = "haarcascade_frontalface_default.xml"
MAX_HISTORY = 100

app = Flask(__name__)

state_lock = threading.Lock()
latest_count = 0
latest_time = "Belum ada data"

def setup_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS count (id INTEGER PRIMARY KEY AUTOINCREMENT, jumlah INTEGER, waktu TEXT)")
    conn.commit()
    conn.close()

def insert_count(jumlah, waktu):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("INSERT INTO count (jumlah, waktu) VALUES (?, ?)", (jumlah, waktu))
    conn.commit()
    cur.execute("SELECT COUNT(*) FROM count")
    total = cur.fetchone()[0]
    if total > MAX_HISTORY:
        to_delete = total - MAX_HISTORY
        cur.execute("DELETE FROM count WHERE id IN (SELECT id FROM count ORDER BY id ASC LIMIT ?)", (to_delete,))
        conn.commit()
    conn.close()

def fetch_frame(url, timeout=5):
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        img_array = np.array(bytearray(resp.content), dtype=np.uint8)
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    except Exception as e:
        print("Gagal mengambil frame:", e)
        return None

def detection_loop():
    global latest_count, latest_time
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        print("Gagal memuat cascade! Pastikan file ada:", CASCADE_PATH)
        return

    while True:
        frame = fetch_frame(STREAM_SNAPSHOT_URL)
        if frame is None:
            time.sleep(DETECT_INTERVAL)
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30,30))
        jumlah = len(faces)
        waktu = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{waktu}] Teridentifikasi: {jumlah} orang")

        insert_count(jumlah, waktu)

        with state_lock:
            latest_count = jumlah
            latest_time = waktu

        time.sleep(DETECT_INTERVAL)

@app.route("/")
def index():
    with state_lock:
        jml = latest_count
        waktu = latest_time
    return render_template("index.html", jumlah=jml, waktu=waktu)

@app.route("/api/data")
def api_data():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT jumlah, waktu FROM count ORDER BY id DESC LIMIT 20")
    data = [{"jumlah": r[0], "waktu": r[1]} for r in cur.fetchall()]
    conn.close()
    return jsonify(data)

if __name__ == "__main__":
    setup_db()
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=5000)
