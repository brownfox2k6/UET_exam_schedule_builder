# Capacitated Examination Timetabling Problem (CETP)

Domain language for the UET examination timetabling solver and scheduling software, covering time-slot assignment, room allocation, and feasibility/quality evaluation.

## Language

**Exam**:
A course examination scheduled as one atomic time unit; all of its sections take place in the exact same time slot.
_Avoid_: Course, subject, test

**Exam Section**:
A student cohort and its set of eligible rooms belonging to one exam; a section's students must be seated within a single campus.
_Avoid_: Class, group, sub-exam

**Room**:
A physical examination venue characterized by a seat capacity and a campus location; at most one exam section may occupy a room in a given time slot.
_Avoid_: Hall, venue, classroom

**Campus**:
A distinct physical site grouping rooms; multi-section exams penalize spanning more than one campus.
_Avoid_: Location, site, building

**Time Slot**:
A candidate examination period identified by its timestamp; each exam defines its own subset of eligible time slots.
_Avoid_: Period, session, shift

**Student Conflict**:
A hard constraint between two exams sharing at least one enrolled student, forbidding them from occupying the same time slot.
_Avoid_: Clash, overlap

**Room Pool**:
An equivalence class of sections sharing the exact same eligible room subset (with pool 0 representing all rooms globally), used to enforce aggregate seat and room-count bounds per time slot.
_Avoid_: Room group, room bucket

**Stage-1 Feasibility**:
The relaxed feasibility regime checked during slot scheduling: every exam is in an eligible time slot, no student conflicts exist in any slot, and every room pool's aggregate seat and minimum-room limits are respected.
_Avoid_: Pre-room feasibility, relaxed validity

**Slot Schedule**:
A complete assignment mapping every exam to an eligible time slot, satisfying Stage-1 feasibility before exact room bin-packing.
_Avoid_: Time assignment, partial timetable

**Proximity Penalty**:
The weighted soft objective measuring how closely conflicting exams are scheduled in time, decaying exponentially with day gap and scaled by shared students and exam credit sums.
_Avoid_: Soft cost, spacing score

**Incumbent**:
The best feasible slot schedule discovered so far during a search run, tracked alongside its elapsed discovery time.
_Avoid_: Global best, champion

**Room Assignment**:
The Stage-2 allocation placing each scheduled exam section into one or more eligible rooms on a single campus, minimizing opened rooms, campus splits, and unused seats.
_Avoid_: Room packing, room matching

**Timetable**:
The complete two-stage solution pairing a slot schedule with its corresponding room assignment (when room packing succeeds).
_Avoid_: Master schedule, full plan
