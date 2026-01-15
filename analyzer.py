#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import mido


@dataclass(frozen=True)
class NoteEvent:
    start: int  # ticks
    end: int  # ticks
    duration: int  # ticks
    note: int  # 0-127
    channel: int  # 0-15
    velocity: int  # 1-127 (note_on時の値)


PC_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def log2(x: float) -> float:
    return math.log(x, 2)


def entropy_from_counts(counts: Dict, total: int) -> float:
    """H = - sum p log2 p"""
    if total <= 0:
        return 0.0
    H = 0.0
    for c in counts.values():
        if c <= 0:
            continue
        p = c / total
        H -= p * log2(p)
    return H


def iter_merged_messages(mid: mido.MidiFile) -> Iterable[Tuple[int, mido.Message]]:
    """
    全トラックを時間順にマージし、(absolute_time_ticks, msg) を返す。
    """
    merged = mido.merge_tracks(mid.tracks)
    t = 0
    for msg in merged:
        t += msg.time  # delta -> absolute
        yield t, msg


def extract_note_events(
    mid: mido.MidiFile,
    include_drums: bool = False,
    respect_sustain: bool = True,
    flush_unclosed: bool = True,
) -> List[NoteEvent]:
    """
    MIDIから note_on/off をペアリングして NoteEvent を作る。
    - note_on velocity=0 は note_off扱い
    - 同一(ch,note)の多重発音はスタックで管理
    - sustain(CC64) を respect_sustain=True で反映（簡易）
    """
    # active: (ch, note) -> stack[(start, vel)]
    active: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    # sustained: (ch, note) -> stack[(start, vel)]  (キー離したがペダルで保持)
    sustained: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    sustain_on = [False] * 16

    events: List[NoteEvent] = []
    last_time = 0

    def is_drum_channel(ch: int) -> bool:
        return ch == 9  # MIDI channel 10

    def close_sustained(ch: int, end_time: int):
        # ペダル解除時に、保持していたノートを一斉に end_time で閉じる
        for note in range(128):
            key = (ch, note)
            stack = sustained.get(key)
            if not stack:
                continue
            while stack:
                start, vel = stack.pop()
                dur = end_time - start
                if dur > 0:
                    events.append(NoteEvent(start, end_time, dur, note, ch, vel))
            # 空になったので掃除
            if not sustained[key]:
                sustained.pop(key, None)

    for t, msg in iter_merged_messages(mid):
        last_time = max(last_time, t)

        if msg.type == "control_change" and respect_sustain:
            # sustain pedal: CC64 (>=64 on, <64 off)
            if msg.control == 64:
                ch = msg.channel
                new_on = msg.value >= 64
                if sustain_on[ch] and (not new_on):
                    # on -> off: sustained を閉じる
                    close_sustained(ch, t)
                sustain_on[ch] = new_on
            continue

        if msg.type not in ("note_on", "note_off"):
            continue

        ch = msg.channel
        if (not include_drums) and is_drum_channel(ch):
            continue

        note = msg.note
        vel = getattr(msg, "velocity", 0)

        # note_off 判定
        is_off = (msg.type == "note_off") or (msg.type == "note_on" and vel == 0)

        key = (ch, note)

        if not is_off:
            # note_on
            active[key].append((t, vel))
        else:
            # note_off
            if active[key]:
                start, on_vel = active[key].pop()
                if respect_sustain and sustain_on[ch]:
                    sustained[key].append((start, on_vel))
                else:
                    dur = t - start
                    if dur > 0:
                        events.append(NoteEvent(start, t, dur, note, ch, on_vel))
            else:
                # 対応する note_on が無い: 無視
                pass

    if flush_unclosed:
        # 終端時刻で閉じる（厳密ではないが集計用途で便利）
        end_time = last_time
        # sustainがONのままなら解除扱いで閉じる
        if respect_sustain:
            for ch in range(16):
                if sustain_on[ch]:
                    close_sustained(ch, end_time)
        # active も閉じる
        for (ch, note), stack in list(active.items()):
            while stack:
                start, on_vel = stack.pop()
                dur = end_time - start
                if dur > 0:
                    events.append(NoteEvent(start, end_time, dur, note, ch, on_vel))

    # 念のため duration<=0 排除
    events = [e for e in events if e.duration > 0]
    return events


def analyze(
    midi_path: str,
    ornament_threshold_ticks: Optional[int] = None,
    ornament_threshold_beats: Optional[float] = None,
    pitch_mode: str = "pc",  # "pc" or "midi"
    include_drums: bool = False,
    respect_sustain: bool = True,
) -> None:
    mid = mido.MidiFile(midi_path)
    tpq = mid.ticks_per_beat

    # 装飾音の閾値
    if ornament_threshold_beats is not None:
        thr = int(round(ornament_threshold_beats * tpq))
    elif ornament_threshold_ticks is not None:
        thr = int(ornament_threshold_ticks)
    else:
        # デフォルト: 0.25拍（480なら120ticks）
        thr = max(1, tpq // 4)

    events = extract_note_events(
        mid,
        include_drums=include_drums,
        respect_sustain=respect_sustain,
        flush_unclosed=True,
    )

    total_all = len(events)
    events_main = [e for e in events if e.duration >= thr]
    total = len(events_main)
    ornaments = total_all - total

    # 集計
    pitch_counts = Counter()
    dur_counts = Counter()

    for e in events_main:
        if pitch_mode == "pc":
            key = e.note % 12
        elif pitch_mode == "midi":
            key = e.note
        else:
            raise ValueError("pitch_mode must be 'pc' or 'midi'")
        pitch_counts[key] += 1
        dur_counts[e.duration] += 1

    H_pitch = entropy_from_counts(pitch_counts, total)
    H_dur = entropy_from_counts(dur_counts, total)

    # 出力
    print(f"File: {midi_path}")
    print(f"Type: {mid.type}, ticks_per_beat: {tpq}")
    print(f"Ornament threshold: {thr} ticks (~{thr/tpq:.4f} beats)")
    print()
    print("Note Count")
    print(f"  Total note events (paired): {total_all}")
    print(f"  Notes analyzed (ornaments removed): {total}")
    print(f"  Ornaments excluded: {ornaments}")
    print()

    # Pitch table
    print("Pitch distribution")
    if pitch_mode == "pc":
        print("  (Pitch Class; 12 bins)")
        print("  Pitch | Count | Probability")
        for pc in range(12):
            c = pitch_counts.get(pc, 0)
            p = (c / total) if total else 0.0
            print(f"  {PC_NAMES[pc]:>3}  | {c:>5} | {p:>9.6f}")
    else:
        print("  (MIDI note number)")
        print("  Note | Count | Probability")
        for note in sorted(pitch_counts.keys()):
            c = pitch_counts[note]
            p = c / total
            print(f"  {note:>4} | {c:>5} | {p:>9.6f}")
    print()
    print(f"Pitch entropy H = {H_pitch:.12f} bits")
    print()

    # Duration table
    print("Duration distribution (ticks)")
    print("  DurTicks | Beats(≈) | Count | Probability")
    for d in sorted(dur_counts.keys()):
        c = dur_counts[d]
        p = c / total
        beats = d / tpq
        print(f"  {d:>7} | {beats:>8.3f} | {c:>5} | {p:>9.6f}")
    print()
    print(f"Duration entropy H = {H_dur:.12f} bits")
    print()


def main():
    ap = argparse.ArgumentParser(
        description="Compute average information (entropy) of pitch and duration from a MIDI file."
    )
    ap.add_argument("midi", help="Path to .mid file")
    ap.add_argument(
        "--pitch-mode",
        choices=["pc", "midi"],
        default="pc",
        help="pc: pitch class (note%%12), midi: absolute MIDI note number",
    )
    ap.add_argument(
        "--ornament-threshold-ticks",
        type=int,
        default=None,
        help="Treat notes shorter than this (ticks) as ornaments and exclude",
    )
    ap.add_argument(
        "--ornament-threshold-beats",
        type=float,
        default=None,
        help="Treat notes shorter than this (beats) as ornaments and exclude (overrides ticks)",
    )
    ap.add_argument(
        "--include-drums",
        action="store_true",
        help="Include MIDI channel 10 (drums). Default: excluded.",
    )
    ap.add_argument(
        "--no-sustain",
        action="store_true",
        help="Ignore sustain pedal (CC64). Default: respected.",
    )
    args = ap.parse_args()

    analyze(
        midi_path=args.midi,
        ornament_threshold_ticks=args.ornament_threshold_ticks,
        ornament_threshold_beats=args.ornament_threshold_beats,
        pitch_mode=args.pitch_mode,
        include_drums=args.include_drums,
        respect_sustain=(not args.no_sustain),
    )


if __name__ == "__main__":
    main()
