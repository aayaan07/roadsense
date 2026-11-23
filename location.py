"""
Location sources for RoadSense.

All sources expose the same interface as GPSReader:
    start(), stop(), get_coordinates() -> dict with
    latitude, longitude, altitude_m, speed_kmh, satellites, has_fix, timestamp, raw_status

Sources:
    - GPSReader (gps_reader.py)   : NEO-6M module on the Pi's UART
    - PhoneLocationReader         : reads the position a phone page writes to Firestore
    - AutoLocation                : module when it has a fix, otherwise the phone
Use create_location_source(Config) to pick one from the GPS_SOURCE / ENABLE_GPS settings.
"""

import time
import threading
import logging
from typing import Dict, Any, Optional

import requests

from gps_reader import GPSReader

logger = logging.getLogger("Location")


def _field_value(field: Dict[str, Any]) -> Any:
    """Converts one Firestore REST value ({"doubleValue": 1.2}) to a Python value."""
    for key in ("doubleValue", "integerValue", "stringValue", "timestampValue", "booleanValue"):
        if key in field:
            val = field[key]
            if key in ("doubleValue", "integerValue"):
                return float(val)
            return val
    return None


class PhoneLocationReader:
    """
    Polls the Firestore document written by the phone page (web/index.html).
    The phone's position counts as a valid fix only while it keeps being updated:
    freshness is measured by when THIS device last saw the document change, so it does not
    depend on the phone's and the Pi's clocks agreeing.
    """

    def __init__(self, project_id: str, api_key: str, collection: str, doc_id: str,
                 poll_interval: float = 2.0, max_age: float = 30.0, max_accuracy_m: float = 100.0):
        self.url = (
            f"https://firestore.googleapis.com/v1/projects/{project_id}/"
            f"databases/(default)/documents/{collection}/{doc_id}"
        )
        self.api_key = api_key
        self.doc_path = f"{collection}/{doc_id}"
        self.poll_interval = poll_interval
        self.max_age = max_age
        self.max_accuracy_m = max_accuracy_m

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_update_token: Optional[str] = None
        self._last_change_mono: Optional[float] = None
        self._last_error_logged = 0.0

        self.data: Dict[str, Any] = {
            "latitude": None,
            "longitude": None,
            "altitude_m": 0.0,
            "speed_kmh": 0.0,
            "satellites": 0,
            "has_fix": False,
            "timestamp": None,
            "raw_status": "phone_waiting",
            "source": "phone",
        }

    def start(self):
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True, name="PhoneLocationThread")
        self._thread.start()
        logger.info(f"Phone location reader started (Firestore document: {self.doc_path})")

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=self.poll_interval + 11.0)
        logger.info("Phone location reader stopped.")

    def get_coordinates(self) -> Dict[str, Any]:
        with self._lock:
            data = dict(self.data)
            # Re-evaluate freshness on every read, not only on every poll
            if data["has_fix"] and self._last_change_mono is not None:
                if time.monotonic() - self._last_change_mono > self.max_age:
                    data.update(self._no_fix("phone_stale"))
            return data

    @staticmethod
    def _no_fix(status: str) -> Dict[str, Any]:
        return {"latitude": None, "longitude": None, "speed_kmh": 0.0, "has_fix": False,
                "raw_status": status}

    def _log_throttled(self, msg: str):
        now = time.monotonic()
        if now - self._last_error_logged > 30.0:
            self._last_error_logged = now
            logger.warning(msg)

    def _worker(self):
        while not self._stop_event.is_set():
            try:
                self._poll_once()
            except Exception as e:
                self._log_throttled(f"Phone location poll failed: {e}")
            self._stop_event.wait(self.poll_interval)

    def _poll_once(self):
        resp = requests.get(self.url, params={"key": self.api_key}, timeout=10.0)
        if resp.status_code == 404:
            with self._lock:
                self.data.update(self._no_fix("phone_waiting"))
            self._log_throttled(f"No phone location yet at {self.doc_path}. Open the phone page and tap Start.")
            return
        if resp.status_code != 200:
            self._log_throttled(f"Firestore returned {resp.status_code} reading {self.doc_path}: {resp.text[:200]}")
            return

        doc = resp.json()
        fields = {k: _field_value(v) for k, v in doc.get("fields", {}).items()}
        lat, lon = fields.get("latitude"), fields.get("longitude")
        if lat is None or lon is None:
            return

        # "updateTime" changes every time the phone writes, so it is a change token
        token = doc.get("updateTime") or str(fields.get("updated_at"))
        with self._lock:
            if token != self._last_update_token:
                self._last_update_token = token
                self._last_change_mono = time.monotonic()

            fresh = (time.monotonic() - self._last_change_mono) <= self.max_age
            accuracy = fields.get("accuracy_m")
            accurate = accuracy is None or accuracy <= self.max_accuracy_m

            if fresh and accurate:
                self.data.update({
                    "latitude": lat,
                    "longitude": lon,
                    "altitude_m": fields.get("altitude_m") or 0.0,
                    "speed_kmh": fields.get("speed_kmh") or 0.0,
                    "has_fix": True,
                    "timestamp": fields.get("updated_at"),
                    "raw_status": "phone_fix",
                    "accuracy_m": accuracy,
                })
            else:
                self.data.update(self._no_fix("phone_stale" if not fresh else "phone_inaccurate"))


class AutoLocation:
    """Uses the GPS module while it has a fix; otherwise falls back to the phone."""

    def __init__(self, module: GPSReader, phone: PhoneLocationReader):
        self.module = module
        self.phone = phone

    def start(self):
        self.module.start()
        self.phone.start()

    def stop(self):
        self.module.stop()
        self.phone.stop()

    def get_coordinates(self) -> Dict[str, Any]:
        m = self.module.get_coordinates()
        if m.get("has_fix"):
            m["source"] = "module"
            return m
        p = self.phone.get_coordinates()
        if p.get("has_fix"):
            return p
        m["source"] = "module"
        return m


def create_location_source(config):
    """Builds the location source selected by ENABLE_GPS and GPS_SOURCE."""
    def module():
        return GPSReader(port=config.GPS_PORT, baudrate=config.GPS_BAUDRATE,
                         timeout=config.GPS_TIMEOUT, enabled=config.ENABLE_GPS)

    def phone():
        return PhoneLocationReader(
            project_id=config.FIREBASE_PROJECT_ID,
            api_key=config.FIREBASE_API_KEY,
            collection=config.LOCATION_COLLECTION,
            doc_id=config.LOCATION_DOC_ID,
            poll_interval=config.LOCATION_POLL_INTERVAL,
            max_age=config.LOCATION_MAX_AGE,
            max_accuracy_m=config.LOCATION_MAX_ACCURACY_M,
        )

    if not config.ENABLE_GPS:
        return module()  # disabled reader: start() is a no-op
    source = config.GPS_SOURCE
    if source == "phone":
        return phone()
    if source == "auto":
        return AutoLocation(module(), phone())
    if source != "module":
        logger.warning(f"Unknown GPS_SOURCE '{source}', using 'module'.")
    return module()
