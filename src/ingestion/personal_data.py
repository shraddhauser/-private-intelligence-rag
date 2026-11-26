"""
Personal context data models and loaders for on-device context indexing.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ContextDocument(BaseModel):
    """Normalized personal document chunk for on-device vector indexing."""
    doc_id: str
    text: str
    source_type: str  # "calendar", "notification", "note"
    timestamp: Optional[str] = None
    sensitivity: str = "HIGH"  # "CONFIDENTIAL", "HIGH", "MEDIUM", "LOW"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PersonalContextLoader:
    """Loads and normalizes personal data records from local sandboxed storage."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or (Path(__file__).resolve().parent.parent.parent / "data" / "synthetic_personal_data")

    def load_calendar(self) -> List[ContextDocument]:
        cal_path = self.data_dir / "calendar.json"
        if not cal_path.exists():
            return []

        with open(cal_path, "r", encoding="utf-8") as f:
            raw_events = json.load(f)

        docs = []
        for event in raw_events:
            text = (
                f"Calendar Event: {event.get('title')}\n"
                f"Time: {event.get('start_time')} to {event.get('end_time')}\n"
                f"Location: {event.get('location', 'N/A')}\n"
                f"Attendees: {', '.join(event.get('attendees', []))}\n"
                f"Notes: {event.get('notes', '')}"
            )
            docs.append(
                ContextDocument(
                    doc_id=event["id"],
                    text=text.strip(),
                    source_type="calendar",
                    timestamp=event.get("start_time"),
                    sensitivity=event.get("sensitivity", "HIGH"),
                    metadata=event
                )
            )
        return docs

    def load_notifications(self) -> List[ContextDocument]:
        notif_path = self.data_dir / "notifications.json"
        if not notif_path.exists():
            return []

        with open(notif_path, "r", encoding="utf-8") as f:
            raw_notifs = json.load(f)

        docs = []
        for notif in raw_notifs:
            text = (
                f"Notification from [{notif.get('app')}]:\n"
                f"Sender: {notif.get('sender')}\n"
                f"Message: {notif.get('preview')}\n"
                f"Timestamp: {notif.get('timestamp')}"
            )
            docs.append(
                ContextDocument(
                    doc_id=notif["id"],
                    text=text.strip(),
                    source_type="notification",
                    timestamp=notif.get("timestamp"),
                    sensitivity=notif.get("sensitivity", "HIGH"),
                    metadata=notif
                )
            )
        return docs

    def load_notes(self) -> List[ContextDocument]:
        notes_path = self.data_dir / "notes.json"
        if not notes_path.exists():
            return []

        with open(notes_path, "r", encoding="utf-8") as f:
            raw_notes = json.load(f)

        docs = []
        for note in raw_notes:
            text = (
                f"Personal Note: {note.get('title')}\n"
                f"Content: {note.get('content')}\n"
                f"Last Modified: {note.get('last_modified')}"
            )
            docs.append(
                ContextDocument(
                    doc_id=note["id"],
                    text=text.strip(),
                    source_type="note",
                    timestamp=note.get("last_modified"),
                    sensitivity=note.get("sensitivity", "HIGH"),
                    metadata=note
                )
            )
        return docs

    def load_all(self) -> List[ContextDocument]:
        """Aggregate all local sandbox records."""
        return self.load_calendar() + self.load_notifications() + self.load_notes()
