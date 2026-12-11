"""
tracker.py  (Phase 4 — Enterprise Face Tracker with Identity Locking)
----------------------------------------------------------------------
ENTERPRISE IMPROVEMENTS in Phase 4 vs Phase 3:

  ENH-T1  Track State Machine: TENTATIVE → CONFIRMED → LOST
           - TENTATIVE: newly appeared track, not yet stable enough to trigger attendance
           - CONFIRMED: identity locked after N consecutive detections (configurable)
           - LOST: track disappeared, being aged out
           Attendance logging is only triggered for CONFIRMED tracks.

  ENH-T2  Identity Locking with Hysteresis
           - Once a track is CONFIRMED with emp_code X, that identity is LOCKED.
           - Requires M consecutive contradicting frames before a locked identity
             can switch. This prevents transient misdetections from changing
             a confirmed person's identity mid-recognition event.

  ENH-T3  Configurable Track Parameters per Camera Zone
           - Entry gates: fast disappear (3 frames) — people pass quickly
           - Lobbies / offices: slow disappear (20 frames) — people sit/stand
           FaceTracker accepts max_disappeared as a constructor arg.

  ENH-T4  Confidence-Weighted History Voting
           - History now stores (emp_code, similarity) tuples.
           - Voting weights higher-similarity detections more heavily.
           - Prevents a series of low-confidence detections from overriding
             a small number of high-confidence confirmed detections.

  ENH-T5  Track Statistics for Monitoring
           - Each track exposes: age (frames), last similarity, state, history
           - Used by monitoring dashboard to show active tracking IDs.

PRESERVED from Phase 3:
  - IoU-based track matching
  - max_disappeared aging
  - emp_code temporal voting via Counter
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# pyrefly: ignore [missing-import]
import numpy as np

logger = logging.getLogger(__name__)


def compute_iou(box1: tuple, box2: tuple) -> float:
    """Calculate Intersection over Union (IoU) between two bounding boxes (x, y, w, h)."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)

    intersection = 0.0
    if xb >= xa and yb >= ya:
        intersection = (xb - xa) * (yb - ya)

    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - intersection

    iou = float(intersection / union) if union > 0 else 0.0
    return iou


class TrackState(str, Enum):
    """ENH-T1: Track state machine states."""
    TENTATIVE = 'TENTATIVE'    # New track, awaiting confirmation
    CONFIRMED = 'CONFIRMED'    # Stable track, identity trusted for attendance
    LOST = 'LOST'              # No longer active (being cleaned up)


@dataclass
class Track:
    """
    Represents one tracked face across frames.

    ENH-T2: Identity is locked once confirmed.
    ENH-T4: History stores (emp_code, similarity) tuples for weighted voting.
    """
    track_id: int
    box: tuple                           # Current (x, y, w, h)
    state: TrackState = TrackState.TENTATIVE
    disappeared: int = 0                 # Frames since last detection
    age: int = 0                         # Total frames this track has existed
    identity_frames: int = 0             # Frames the current identity has been verified (P1-13)
    history: list = field(default_factory=list)  # [(emp_code, similarity), ...]
    locked_identity: Optional[str] = None         # ENH-T2: locked after confirmation
    locked_similarity: float = 0.0
    lock_contradiction_count: int = 0            # Frames contradicting locked identity
    velocity: tuple = (0.0, 0.0)                 # ENH-T6: Coasting velocity
    post_coast_frames: int = 0                   # ENH-T7: Frames since last coast

    # Configurable lock parameters
    confirm_after_n_frames: int = 3      # Frames to reach CONFIRMED
    unlock_after_m_contradictions: int = 5  # Contradictions needed to unlock

    def add_detection(self, emp_code: Optional[str], similarity: float = 0.0):
        """Record a new detection for this track."""
        if self.disappeared > 0:
            self.post_coast_frames = 2  # Window of high sensitivity after a coast
        elif self.post_coast_frames > 0:
            self.post_coast_frames -= 1

        self.history.append((emp_code, similarity))
        self.disappeared = 0
        self.age += 1
        self.identity_frames += 1
        self._update_state(emp_code, similarity)

    def _update_state(self, emp_code: Optional[str], similarity: float):
        """ENH-T1 & ENH-T2: Update state machine and identity lock."""
        if self.state == TrackState.TENTATIVE:
            # Fast-Latch: High-confidence single-frame confirmation!
            # Elite matches (similarity >= 0.48) confirm immediately on Frame 1 to prevent transit drops.
            # Normal/borderline matches (0.40 - 0.47) still require confirm_after_n_frames (3 frames).
            is_fast_latch = (emp_code is not None and similarity >= 0.48)
            if self.identity_frames >= self.confirm_after_n_frames or is_fast_latch:
                self.state = TrackState.CONFIRMED
                self.locked_identity = self._voted_identity()
                self.locked_similarity = self._get_max_similarity(self.locked_identity)
                self.lock_contradiction_count = 0
                logger.info(
                    "Track #%d CONFIRMED (%s): identity=%s (sim=%.2f) after %d frames",
                    self.track_id, "FAST-LATCH" if is_fast_latch else "MULTI-FRAME",
                    self.locked_identity, self.locked_similarity, self.age
                )


        elif self.state == TrackState.CONFIRMED:
            # ENH-T2: Identity Locking with Hysteresis
            # If the current frame contradicts the locked identity (including None/Unknown)
            if emp_code != self.locked_identity:
                self.lock_contradiction_count += 1
                
                # Dynamic threshold: tighter after a coasting gap
                # 2 contradictions means Guard is mislabeled for 1 frame max,
                # while Employee survives a 1-frame blur post-coast without dropping.
                threshold = 2 if self.post_coast_frames > 0 else self.unlock_after_m_contradictions
                
                # FIX: If the track is currently locked to None (Unknown), it should immediately adopt a valid identity
                # if one is detected, rather than waiting for N consecutive frames of recognition.
                if self.locked_identity is None and emp_code is not None:
                    threshold = 1
                
                if self.lock_contradiction_count >= threshold:
                    logger.info(
                        "Track #%d switched identity: %s -> %s after %d contradictions",
                        self.track_id, self.locked_identity, emp_code, self.lock_contradiction_count
                    )
                    self.locked_identity = emp_code
                    self.lock_contradiction_count = 0
                    
                    if self.post_coast_frames > 0:
                        # Clear history and reset confidence so it must re-earn CONFIRMED status
                        self.state = TrackState.TENTATIVE
                        self.history = [(emp_code, similarity)]
                        self.identity_frames = 1  # Reset identity confidence, leave physical age intact
                        logger.info("Track #%d reverted to TENTATIVE (history/confidence cleared) due to post-coast switch.", self.track_id)
            else:
                self.lock_contradiction_count = 0
                
            # Always update the similarity to the latest highest seen for this person
            if self.locked_identity is not None:
                self.locked_similarity = max(self.locked_similarity, self._get_max_similarity(self.locked_identity))

    def _get_max_similarity(self, target_emp: Optional[str]) -> float:
        if target_emp is None:
            # FIX: For unknown faces, return the maximum similarity among ALL history, so we don't return 0.0
            # which breaks the MIN_UNKNOWN_TOP_SIM check in _handle_detection.
            sims = [sim for code, sim in self.history[-20:]]
            return max(sims) if sims else 0.0
        sims = [sim for code, sim in self.history[-20:] if code == target_emp]
        return max(sims) if sims else 0.0

    def _voted_identity(self) -> Optional[str]:
        """
        ENH-T4: Confidence-weighted majority voting over history.
        Higher similarity detections get proportionally more voting weight.
        'None' votes (Unknown) are ignored if there is ANY legitimate employee match in the window,
        because 19 frames of 'too far to tell' should not overpower 1 frame of 'definitely him'.
        """
        if not self.history:
            return None

        # Only consider recent history (last 20 entries) for responsiveness
        recent = self.history[-20:]
        weighted_votes: dict[Optional[str], float] = {}

        for emp_code, sim in recent:
            if emp_code is None:
                continue # Ignore 'I don't know' votes so they don't overpower real matches
                
            weight = max(sim, 0.1)
            weighted_votes[emp_code] = weighted_votes.get(emp_code, 0.0) + weight

        if not weighted_votes:
            return None

        return max(weighted_votes.items(), key=lambda x: x[1])[0]

    @property
    def current_emp_code(self) -> Optional[str]:
        """Return the best current identity: locked if CONFIRMED, voted otherwise."""
        if self.state == TrackState.CONFIRMED and self.locked_identity:
            return self.locked_identity
        return self._voted_identity()

    @property
    def is_confirmed(self) -> bool:
        return self.state == TrackState.CONFIRMED

    @property
    def stats(self) -> dict:
        """ENH-T5: Track statistics for monitoring dashboard."""
        return {
            'track_id': self.track_id,
            'state': self.state.value,
            'age': self.age,
            'emp_code': self.current_emp_code,
            'locked_similarity': round(self.locked_similarity, 3),
            'history_len': len(self.history),
        }


class FaceTracker:
    """
    Enterprise face tracker with state machine, identity locking, and weighted voting.

    Usage:
        tracker = FaceTracker(iou_threshold=0.35, max_disappeared=10,
                              confirm_after_n=3, unlock_after_m=5)
        updated = tracker.update(detections)  # detections: [{box, emp_code, similarity, ...}]
    """

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_disappeared: int = 15,
        confirm_after_n: int = 3,
        unlock_after_m: int = 5,
    ):
        self.next_track_id = 1
        self.tracks: dict[int, Track] = {}
        self.iou_threshold = iou_threshold
        self.max_disappeared = max_disappeared
        self.confirm_after_n = confirm_after_n
        self.unlock_after_m = unlock_after_m

    def update(self, detections: list[dict]) -> list[dict]:
        """
        Takes list of raw frame detections: [{'box': (x,y,w,h), 'emp_code': str, 'similarity': float, ...}]
        Returns updated detections augmented with 'track_id', 'emp_code' (stabilized), 'track_state'.
        """
        if not detections:
            self._age_all_tracks()
            return []

        if not self.tracks:
            updated = []
            for det in detections:
                tid = self._new_track(det)
                det = dict(det)  # Copy to avoid mutation
                det['track_id'] = tid
                track = self.tracks[tid]
                det['track_state'] = track.state.value
                det['track_confirmed'] = track.is_confirmed
                det['track_similarity'] = track.locked_similarity if track.is_confirmed else det.get('similarity', 0.0)
                updated.append(det)
            return updated

        # Build IoU matrix
        track_ids = list(self.tracks.keys())
        track_boxes = [self.tracks[tid].box for tid in track_ids]
        det_boxes = [d['box'] for d in detections]

        iou_matrix = np.zeros((len(track_boxes), len(det_boxes)), dtype=np.float32)
        for i, tbox in enumerate(track_boxes):
            for j, dbox in enumerate(det_boxes):
                iou_matrix[i, j] = compute_iou(tbox, dbox)

        matched_tracks = set()
        matched_dets = set()
        matched_pairs = {}

        # Greedy matching (highest IoU first)
        while True:
            if iou_matrix.size == 0 or iou_matrix.max() < self.iou_threshold:
                break
            i, j = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            if iou_matrix[i, j] < self.iou_threshold:
                break

            tid = track_ids[i]
            track = self.tracks[tid]
            det = detections[j]
            sim = det.get('similarity', 0.0)

            # Update track with this detection
            old_box = track.box
            track.box = det['box']
            track.velocity = (track.box[0] - old_box[0], track.box[1] - old_box[1])
            track.add_detection(det.get('emp_code'), sim)

            matched_tracks.add(tid)
            matched_dets.add(j)
            matched_pairs[j] = tid
            iou_matrix[i, :] = -1.0
            iou_matrix[:, j] = -1.0

        # Age out unmatched tracks
        for tid in track_ids:
            if tid not in matched_tracks:
                track = self.tracks[tid]
                track.disappeared += 1
                track.age += 1
                # Coast box using velocity for motion prediction
                vx, vy = track.velocity
                x, y, w, h = track.box
                track.box = (x + vx, y + vy, w, h)

        # Remove dead tracks
        dead = [tid for tid, t in self.tracks.items() if t.disappeared > self.max_disappeared]
        for tid in dead:
            del self.tracks[tid]

        # Create new tracks for unmatched detections
        new_tids = {}
        for j, det in enumerate(detections):
            if j not in matched_dets:
                new_tids[j] = self._new_track(det)

        # Build output: augment detections with track info
        output = []
        for j, det in enumerate(detections):
            det = dict(det)  # Copy
            if j in matched_dets:
                tid = matched_pairs[j]
                track = self.tracks[tid]
                det['track_id'] = tid
                # ENH-T1: Use stabilized identity from track
                det['emp_code'] = track.current_emp_code
                det['track_state'] = track.state.value
                det['track_confirmed'] = track.is_confirmed
                det['track_similarity'] = track.locked_similarity
            else:
                tid = new_tids[j]
                track = self.tracks[tid]
                det['track_id'] = tid
                det['track_state'] = track.state.value
                det['track_confirmed'] = track.is_confirmed
                det['track_similarity'] = track.locked_similarity if track.is_confirmed else det.get('similarity', 0.0)
            output.append(det)

        return output

    def _new_track(self, det: dict) -> int:
        tid = self.next_track_id
        self.next_track_id += 1
        track = Track(
            track_id=tid,
            box=det['box'],
            confirm_after_n_frames=self.confirm_after_n,
            unlock_after_m_contradictions=self.unlock_after_m,
        )
        sim = det.get('similarity', 0.0)
        track.add_detection(det.get('emp_code'), sim)
        self.tracks[tid] = track
        return tid

    def _age_all_tracks(self):
        """Age all tracks when a frame has no detections."""
        dead = []
        for tid, track in self.tracks.items():
            track.disappeared += 1
            track.age += 1
            vx, vy = track.velocity
            x, y, w, h = track.box
            track.box = (x + vx, y + vy, w, h)
            if track.disappeared > self.max_disappeared:
                dead.append(tid)
        for tid in dead:
            del self.tracks[tid]

    @property
    def active_track_stats(self) -> list[dict]:
        """ENH-T5: Get statistics for all active tracks (for monitoring dashboard)."""
        return [track.stats for track in self.tracks.values()]

    @property
    def confirmed_tracks(self) -> list[Track]:
        """Return only CONFIRMED tracks (for attendance decisions)."""
        return [t for t in self.tracks.values() if t.is_confirmed]
