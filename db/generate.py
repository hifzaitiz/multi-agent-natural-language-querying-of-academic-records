"""
Generate synthetic academic records.

Deterministic: a fixed seed means the database is identical on every run, so a
reference query written today returns the same rows in week 9.

Everything is computed, never invented. A student's final grade comes from
their actual assessment marks, and their CGPA from their actual final grades.
If stored values disagreed with the underlying rows, no reference query could
be trusted.

The six data-quality traps are planted here, in the rows:

  1. Soft deletes      some students and enrolments carry deleted_at
  2. NULL vs zero      absent students have NULL marks, not 0
  3. Casing            attendance status is written three ways
  4. Misleading names  stu_xref holds advisors, rec_hist holds withdrawals
  5. Reused codes      the same course runs in several semesters
  6. Withdrawals       withdrawn enrolments still look active in enrolments

Usage:
    python db/generate.py              # apply schema, then fill it
    python db/generate.py --no-schema  # fill only, assumes tables exist
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import random
import sys
from decimal import Decimal
from pathlib import Path

try:
    import psycopg
except ImportError:
    sys.exit("psycopg is not installed. Run: pip install -r requirements.txt")

try:
    from faker import Faker
except ImportError:
    sys.exit("faker is not installed. Run: pip install -r requirements.txt")


# ---------------------------------------------------------------------------
# Configuration
#
# SCALE is frozen once the test set is written. Changing it changes every
# expected row count in evals/questions.yaml.
# ---------------------------------------------------------------------------

SEED = 42

N_DEPARTMENTS = 5
N_PROGRAMMES = 8
N_TEACHERS = 25
N_STUDENTS = 150
N_COURSES = 50   # derived from COURSE_TITLES_BY_DEPT; kept for reporting
N_ROOMS = 20
N_SCHOLARSHIPS = 5

SESSIONS_PER_SECTION = 12
SECTION_CAPACITY = (18, 28)
COURSES_PER_STUDENT_PER_SEMESTER = (4, 6)

# trap rates
RATE_STUDENT_SOFT_DELETED = 0.04
RATE_ENROLMENT_SOFT_DELETED = 0.03
RATE_WITHDRAWN = 0.05
RATE_REINSTATED_AFTER_WITHDRAWAL = 0.20

# Absence is far more likely for a quiz than for a final. A flat rate made too
# many students miss high-weight exams, which dragged the whole cohort onto
# academic probation.
RATE_ABSENT_BY_TYPE = {
    "quiz": 0.10,
    "assignment": 0.07,
    "project": 0.03,
    "midterm": 0.02,
    "final": 0.01,
}

# mean and spread of a student's hidden ability, as a fraction of max marks
ABILITY_MEAN = 0.76
ABILITY_SPREAD = 0.11

# share of students enrolled on a BS rather than an MS programme
SHARE_BS = 0.85

ATTENDANCE_THRESHOLD = 75  # percent, for reference only

DSN = os.environ.get(
    "DATABASE_URL", "postgresql://academic:academic@localhost:5433/academic"
)

ROOT = Path(__file__).resolve().parent

rng = random.Random(SEED)
fake = Faker("en_US")
Faker.seed(SEED)


# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

GRADE_SCALE = [
    ("A",  Decimal("85"), Decimal("4.00")),
    ("A-", Decimal("80"), Decimal("3.70")),
    ("B+", Decimal("75"), Decimal("3.30")),
    ("B",  Decimal("70"), Decimal("3.00")),
    ("B-", Decimal("65"), Decimal("2.70")),
    ("C+", Decimal("60"), Decimal("2.30")),
    ("C",  Decimal("55"), Decimal("2.00")),
    ("D",  Decimal("50"), Decimal("1.00")),
    ("F",  Decimal("0"),  Decimal("0.00")),
]

DEPARTMENTS = [
    ("Computer Science", "Faculty of Computing and Information Technology"),
    ("Software Engineering", "Faculty of Computing and Information Technology"),
    ("Information Technology", "Faculty of Computing and Information Technology"),
    ("Data Science", "Faculty of Computing and Information Technology"),
    ("Mathematics", "Faculty of Science"),
]

PROGRAMMES = [
    ("BS Computer Science", 1, "BS", 8),
    ("MS Computer Science", 1, "MS", 4),
    ("BS Software Engineering", 2, "BS", 8),
    ("MS Software Engineering", 2, "MS", 4),
    ("BS Information Technology", 3, "BS", 8),
    ("BS Data Science", 4, "BS", 8),
    ("MS Data Science", 4, "MS", 4),
    ("BS Mathematics", 5, "BS", 8),
]

DEPT_PREFIX = {1: "CS", 2: "SE", 3: "IT", 4: "DS", 5: "MATH"}

# Titles are grouped by department so a course code always matches its
# subject. A MATH-prefixed course called "Game Development" would look wrong
# in a demo and would mislead anything doing semantic search over the
# catalogue. Keys are dept_id, matching DEPARTMENTS above.
COURSE_TITLES_BY_DEPT = {
    1: [  # Computer Science
        "Programming Fundamentals", "Object Oriented Programming",
        "Data Structures", "Algorithms", "Operating Systems",
        "Computer Networks", "Computer Graphics", "Compiler Construction",
        "Theory of Automata", "Digital Logic Design", "Computer Architecture",
        "Artificial Intelligence", "Parallel Computing", "Game Development",
    ],
    2: [  # Software Engineering
        "Software Engineering", "Software Testing", "Requirements Engineering",
        "Software Design and Architecture", "Project Management",
        "Human Computer Interaction", "Professional Practices",
        "Technical Writing", "Entrepreneurship", "Final Year Project",
    ],
    3: [  # Information Technology
        "Database Systems", "Web Technologies",
        "Mobile Application Development", "Information Security",
        "Cloud Computing", "Distributed Systems", "Internet of Things",
        "Blockchain Technology", "Embedded Systems",
    ],
    4: [  # Data Science
        "Machine Learning", "Data Warehousing", "Data Mining",
        "Big Data Analytics", "Natural Language Processing", "Deep Learning",
        "Computer Vision", "Research Methodology",
    ],
    5: [  # Mathematics
        "Statistical Inference", "Linear Algebra",
        "Calculus and Analytic Geometry", "Discrete Structures",
        "Probability and Statistics", "Numerical Computing",
        "Differential Equations", "Operations Research", "Graph Theory",
    ],
}

DESIGNATIONS = [
    "Lecturer", "Assistant Professor", "Associate Professor", "Professor",
]

SCHOLARSHIP_NAMES = [
    ("Merit Scholarship", Decimal("50.00")),
    ("Need-Based Grant", Decimal("35.00")),
    ("Sports Scholarship", Decimal("25.00")),
    ("HEC Need-Based", Decimal("100.00")),
    ("Dean's Honour Award", Decimal("20.00")),
]

# TRAP 3: attendance status written inconsistently
PRESENT_FORMS = ["Present", "present", "PRESENT"]
ABSENT_FORMS = ["Absent", "absent", "ABSENT"]
LEAVE_FORMS = ["Leave"]

# Eight consecutive terms, so a BS student can have a complete degree history.
# semester_id is the 1-based position in this list, in chronological order.
SEMESTERS = [
    ("Spring", 2023, dt.date(2023, 2, 6),  dt.date(2023, 6, 16)),
    ("Fall",   2023, dt.date(2023, 9, 4),  dt.date(2024, 1, 12)),
    ("Spring", 2024, dt.date(2024, 2, 5),  dt.date(2024, 6, 14)),
    ("Fall",   2024, dt.date(2024, 9, 2),  dt.date(2025, 1, 10)),
    ("Spring", 2025, dt.date(2025, 2, 3),  dt.date(2025, 6, 13)),
    ("Fall",   2025, dt.date(2025, 9, 1),  dt.date(2026, 1, 9)),
    ("Spring", 2026, dt.date(2026, 2, 2),  dt.date(2026, 6, 12)),
    ("Fall",   2026, dt.date(2026, 9, 1),  dt.date(2027, 1, 8)),
]
CURRENT_SEMESTER_ID = len(SEMESTERS)  # Fall 2026


def letter_for(percent: Decimal) -> tuple[str, Decimal]:
    """Map a percentage onto the grade scale."""
    for letter, minimum, points in GRADE_SCALE:
        if percent >= minimum:
            return letter, points
    return "F", Decimal("0.00")


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate(conn) -> None:
    cur = conn.cursor()

    # -- departments --------------------------------------------------------
    departments = [(i + 1, name, faculty) for i, (name, faculty) in enumerate(DEPARTMENTS)]
    cur.executemany(
        "INSERT INTO departments (dept_id, name, faculty) VALUES (%s, %s, %s)",
        departments,
    )

    # -- programmes ---------------------------------------------------------
    programmes = [
        (i + 1, dept_id, title, level, duration)
        for i, (title, dept_id, level, duration) in enumerate(PROGRAMMES)
    ]
    cur.executemany(
        "INSERT INTO programmes (programme_id, dept_id, title, degree_level,"
        " duration_semesters) VALUES (%s, %s, %s, %s, %s)",
        programmes,
    )

    # -- semesters ----------------------------------------------------------
    # Inserted before students, which reference their admission term.
    semesters = [
        (i + 1, term, year, start, end)
        for i, (term, year, start, end) in enumerate(SEMESTERS)
    ]
    cur.executemany(
        "INSERT INTO semesters (semester_id, term, year, start_date, end_date)"
        " VALUES (%s, %s, %s, %s, %s)",
        semesters,
    )

    # -- teachers -----------------------------------------------------------
    teachers = []
    used_emails: set[str] = set()
    for tid in range(1, N_TEACHERS + 1):
        name = fake.name()
        dept_id = rng.randint(1, N_DEPARTMENTS)
        slug = name.lower().replace(" ", ".").replace("'", "")
        email = f"{slug}@university.edu.pk"
        while email in used_emails:
            email = f"{slug}{tid}@university.edu.pk"
        used_emails.add(email)
        teachers.append((tid, name, dept_id, rng.choice(DESIGNATIONS), email))
    cur.executemany(
        "INSERT INTO teachers (teacher_id, name, dept_id, designation, email)"
        " VALUES (%s, %s, %s, %s, %s)",
        teachers,
    )

    # -- students -----------------------------------------------------------
    # batch_year decides how many semesters a student has attended, so the
    # database contains both fresh students and ones with full history.
    bs_ids = [i + 1 for i, p in enumerate(PROGRAMMES) if p[2] == "BS"]
    ms_ids = [i + 1 for i, p in enumerate(PROGRAMMES) if p[2] != "BS"]
    position_cycle: dict[int, int] = {}   # duration -> next degree position

    students = []
    student_meta: dict[int, dict] = {}
    for sid in range(1, N_STUDENTS + 1):
        # BS cohorts are much larger than MS ones, as in a real university
        pool = bs_ids if rng.random() < SHARE_BS else ms_ids
        programme_id = rng.choice(pool)
        duration = PROGRAMMES[programme_id - 1][3]

        # Cycle through degree positions rather than drawing at random, so
        # every semester of every degree has a comparable number of students.
        # Random draws left some positions with too few to query usefully.
        position = position_cycle.get(duration, 0) % duration + 1
        position_cycle[duration] = position_cycle.get(duration, 0) + 1
        admission_semester_id = CURRENT_SEMESTER_ID - position + 1
        first_sem = admission_semester_id
        batch_year = SEMESTERS[admission_semester_id - 1][1]

        # semester of their own degree they are currently in
        current_semester_number = CURRENT_SEMESTER_ID - admission_semester_id + 1
        prefix = "BCSF" if duration == 8 else "MCSF"
        roll_no = f"{prefix}{str(batch_year)[2:]}M{sid:03d}"

        # TRAP 1: soft delete
        deleted_at = None
        if rng.random() < RATE_STUDENT_SOFT_DELETED:
            deleted_at = dt.datetime(2026, rng.randint(1, 10), rng.randint(1, 28))
            status = "dropped"
        else:
            status = rng.choices(
                ["active", "graduated", "suspended"], weights=[94, 4, 2]
            )[0]

        students.append((sid, roll_no, fake.name(), programme_id, batch_year,
                         admission_semester_id, status, deleted_at))
        student_meta[sid] = {
            "programme_id": programme_id,
            "duration": duration,
            "admission_semester_id": admission_semester_id,
            "first_sem": first_sem,
            "current_semester_number": current_semester_number,
            "deleted": deleted_at is not None,
        }
    # Removed students stay in the students table, where the soft-delete trap
    # applies to counting and listing students. Their activity records are
    # generated as normal, so the random sequence and therefore every other
    # student's data are unchanged, but are not inserted: a student removed
    # from the register has no live enrolments, marks, attendance, results,
    # fees, scholarships or advisor. Without this, aggregates silently
    # included them, contradicting the schema's own instruction that removed
    # students be excluded from counts and averages.
    removed = {sid for sid, m in student_meta.items() if m["deleted"]}

    cur.executemany(
        "INSERT INTO students (student_id, roll_no, name, programme_id,"
        " batch_year, admission_semester_id, status, deleted_at)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
        students,
    )

    # -- app_users ----------------------------------------------------------
    users = []
    uid = 1
    for sid in range(1, N_STUDENTS + 1):
        users.append((uid, f"student{sid:03d}", "student", sid, None))
        uid += 1
    for tid in range(1, N_TEACHERS + 1):
        users.append((uid, f"teacher{tid:03d}", "teacher", None, tid))
        uid += 1
    for n in range(1, 3):
        users.append((uid, f"admin{n}", "admin", None, None))
        uid += 1
    cur.executemany(
        "INSERT INTO app_users (user_id, username, role, student_id, teacher_id)"
        " VALUES (%s, %s, %s, %s, %s)",
        users,
    )

    # -- grade scale --------------------------------------------------------
    cur.executemany(
        "INSERT INTO grade_scale (letter_grade, min_percent, grade_points)"
        " VALUES (%s, %s, %s)",
        GRADE_SCALE,
    )

    # -- courses ------------------------------------------------------------
    courses = []
    course_codes: list[str] = []
    course_dept: dict[str, int] = {}
    for dept_id in range(1, N_DEPARTMENTS + 1):
        titles = COURSE_TITLES_BY_DEPT[dept_id]
        for n, title in enumerate(titles, start=1):
            # course number rises with position, so lower numbers are the
            # earlier courses and prerequisites point backwards sensibly
            level = 100 * (1 + (n - 1) // 4)
            code = f"{DEPT_PREFIX[dept_id]}-{level + ((n - 1) % 4) + 1:03d}"
            credits = rng.choices([2, 3, 4], weights=[15, 70, 15])[0]
            courses.append((code, title, credits, dept_id))
            course_codes.append(code)
            course_dept[code] = dept_id
    cur.executemany(
        "INSERT INTO courses (course_code, title, credit_hours, dept_id)"
        " VALUES (%s, %s, %s, %s)",
        courses,
    )

    # -- prerequisites ------------------------------------------------------
    prereqs = set()
    for code in course_codes:
        if rng.random() < 0.45:
            same_dept = [c for c in course_codes
                         if course_dept[c] == course_dept[code] and c < code]
            if same_dept:
                prereqs.add((code, rng.choice(same_dept)))
    cur.executemany(
        "INSERT INTO course_prerequisites (course_code, prereq_code)"
        " VALUES (%s, %s)",
        sorted(prereqs),
    )

    # -- rooms --------------------------------------------------------------
    rooms = []
    for rid in range(1, N_ROOMS + 1):
        building = rng.choice(["Main Block", "CS Block", "Science Block"])
        rooms.append((rid, building, rng.randint(25, 60), f"R-{rid:03d}"))
    cur.executemany(
        "INSERT INTO rooms (room_id, building, capacity, room_code)"
        " VALUES (%s, %s, %s, %s)",
        rooms,
    )

    # -- offerings and sections --------------------------------------------
    # TRAP 5: most courses run in several semesters, so course_code alone
    # never identifies a class.
    offerings = []
    sections = []
    section_teachers = []
    timetable = []
    offering_id = 0
    section_id = 0
    slot_id = 0
    section_meta: dict[int, dict] = {}

    for code in course_codes:
        running_in = sorted(rng.sample(range(1, len(SEMESTERS) + 1),
                                       k=rng.choice([2, 2, 3, 4])))
        for semester_id in running_in:
            offering_id += 1
            offerings.append((offering_id, code, semester_id))
            for label in ["A", "B"][: rng.choice([1, 1, 2])]:
                section_id += 1
                capacity = rng.randint(*SECTION_CAPACITY)
                sections.append((section_id, offering_id, label, capacity))

                dept_teachers = [t[0] for t in teachers if t[2] == course_dept[code]]
                pool = dept_teachers or [t[0] for t in teachers]
                teacher_id = rng.choice(pool)
                section_teachers.append((section_id, teacher_id, "instructor"))

                slot_id += 1
                start_hour = rng.choice([8, 9, 11, 13, 14])
                timetable.append((
                    slot_id, section_id, rng.randint(1, N_ROOMS),
                    rng.randint(1, 5), dt.time(start_hour, 0),
                    dt.time(start_hour + 1, 20),
                ))

                section_meta[section_id] = {
                    "course_code": code,
                    "semester_id": semester_id,
                    "offering_id": offering_id,
                    "capacity": capacity,
                    "teacher_id": teacher_id,
                }

    cur.executemany(
        "INSERT INTO course_offerings (offering_id, course_code, semester_id)"
        " VALUES (%s, %s, %s)",
        offerings,
    )
    cur.executemany(
        "INSERT INTO sections (section_id, offering_id, section_label, capacity)"
        " VALUES (%s, %s, %s, %s)",
        sections,
    )
    cur.executemany(
        "INSERT INTO section_teachers (section_id, teacher_id, role)"
        " VALUES (%s, %s, %s)",
        section_teachers,
    )
    cur.executemany(
        "INSERT INTO timetable_slots (slot_id, section_id, room_id, weekday,"
        " start_time, end_time) VALUES (%s, %s, %s, %s, %s, %s)",
        timetable,
    )

    # -- enrolments ---------------------------------------------------------
    sections_by_semester: dict[int, list[int]] = {}
    for sec_id, meta in section_meta.items():
        sections_by_semester.setdefault(meta["semester_id"], []).append(sec_id)

    enrolments = []
    enrolment_meta: dict[int, dict] = {}
    enrolment_id = 0
    seats_used = {sec_id: 0 for sec_id in section_meta}

    for sid in range(1, N_STUDENTS + 1):
        meta = student_meta[sid]
        for semester_id in range(meta["first_sem"], len(SEMESTERS) + 1):
            # Group the term's sections by offering, so a student is never
            # placed in two sections of the same course. Picking sections
            # directly allowed exactly that, and the duplicate showed up as
            # the same course listed twice in one semester.
            by_offering: dict[int, list[int]] = {}
            for s in sections_by_semester.get(semester_id, []):
                if seats_used[s] < section_meta[s]["capacity"]:
                    by_offering.setdefault(section_meta[s]["offering_id"],
                                           []).append(s)
            if not by_offering:
                continue

            n_courses = rng.randint(*COURSES_PER_STUDENT_PER_SEMESTER)
            offerings_chosen = rng.sample(
                sorted(by_offering), k=min(n_courses, len(by_offering))
            )
            chosen = [rng.choice(by_offering[o]) for o in offerings_chosen]

            for sec_id in chosen:
                enrolment_id += 1
                seats_used[sec_id] += 1
                sem_start = SEMESTERS[semester_id - 1][2]
                enrolled_on = sem_start + dt.timedelta(days=rng.randint(0, 10))

                # TRAP 1: soft-deleted enrolment
                deleted_at = None
                if rng.random() < RATE_ENROLMENT_SOFT_DELETED:
                    deleted_at = dt.datetime.combine(
                        enrolled_on + dt.timedelta(days=rng.randint(5, 20)),
                        dt.time(12, 0),
                    )

                enrolments.append((enrolment_id, sid, sec_id, enrolled_on, deleted_at))
                enrolment_meta[enrolment_id] = {
                    "student_id": sid,
                    "section_id": sec_id,
                    "semester_id": semester_id,
                    "course_code": section_meta[sec_id]["course_code"],
                    "enrolled_on": enrolled_on,
                    "soft_deleted": deleted_at is not None,
                    "withdrawn": False,
                }

    cur.executemany(
        "INSERT INTO enrolments (enrolment_id, student_id, section_id,"
        " enrolled_on, deleted_at) VALUES (%s, %s, %s, %s, %s)",
        [r for r in enrolments if r[1] not in removed],
    )

    # -- withdrawals (TRAP 6) ----------------------------------------------
    # A withdrawn enrolment keeps deleted_at NULL, so it still looks active.
    rec_hist = []
    rec_id = 0
    for eid, meta in enrolment_meta.items():
        if meta["soft_deleted"]:
            continue
        if rng.random() >= RATE_WITHDRAWN:
            continue
        rec_id += 1
        withdrew_on = meta["enrolled_on"] + dt.timedelta(days=rng.randint(20, 60))
        rec_hist.append((rec_id, eid, "withdrawn", withdrew_on,
                         rng.choice(["medical", "workload", "personal", None])))
        meta["withdrawn"] = True

        if rng.random() < RATE_REINSTATED_AFTER_WITHDRAWAL:
            rec_id += 1
            rec_hist.append((rec_id, eid, "reinstated",
                             withdrew_on + dt.timedelta(days=rng.randint(5, 15)),
                             "appeal accepted"))
            meta["withdrawn"] = False

    cur.executemany(
        "INSERT INTO rec_hist (rec_id, enrolment_id, action, action_date, reason)"
        " VALUES (%s, %s, %s, %s, %s)",
        [r for r in rec_hist if enrolment_meta[r[1]]["student_id"] not in removed],
    )

    # -- assessments --------------------------------------------------------
    assessments = []
    assessment_id = 0
    assessments_by_section: dict[int, list[tuple[int, Decimal, Decimal]]] = {}

    plan = [("quiz", Decimal("10"), Decimal("20")),
            ("assignment", Decimal("15"), Decimal("50")),
            ("midterm", Decimal("25"), Decimal("50")),
            ("project", Decimal("10"), Decimal("100")),
            ("final", Decimal("40"), Decimal("100"))]

    for sec_id, meta in section_meta.items():
        sem_start = SEMESTERS[meta["semester_id"] - 1][2]
        for offset, (atype, weight, max_marks) in enumerate(plan):
            assessment_id += 1
            held_on = sem_start + dt.timedelta(days=20 + offset * 22)
            assessments.append((assessment_id, sec_id, atype,
                                f"{atype.title()} - {meta['course_code']}",
                                weight, max_marks, held_on))
            assessments_by_section.setdefault(sec_id, []).append(
                (assessment_id, weight, max_marks)
            )

    cur.executemany(
        "INSERT INTO assessments (assessment_id, section_id, type, title,"
        " weight, max_marks, held_on) VALUES (%s, %s, %s, %s, %s, %s, %s)",
        assessments,
    )

    # -- marks (TRAP 2: NULL means absent, not zero) -----------------------
    marks = []
    final_grades = []
    # per student a hidden ability, so results look like a real cohort
    ability = {sid: rng.gauss(ABILITY_MEAN, ABILITY_SPREAD)
               for sid in range(1, N_STUDENTS + 1)}
    assessment_type = {a[0]: a[2] for a in assessments}

    for eid, meta in enrolment_meta.items():
        if meta["soft_deleted"]:
            continue

        sid = meta["student_id"]
        earned = Decimal("0")
        total_weight = Decimal("0")

        for a_id, weight, max_marks in assessments_by_section[meta["section_id"]]:
            absent_rate = RATE_ABSENT_BY_TYPE[assessment_type[a_id]]
            if rng.random() < absent_rate:
                marks.append((a_id, sid, None))       # absent
                obtained = Decimal("0")               # counts as 0 in the grade
            else:
                frac = min(1.0, max(0.0, rng.gauss(ability[sid], 0.11)))
                obtained = (Decimal(str(round(frac, 4))) * max_marks
                            ).quantize(Decimal("0.01"))
                marks.append((a_id, sid, obtained))

            earned += (obtained / max_marks) * weight
            total_weight += weight

        # withdrawn enrolments never receive a final grade
        if meta["withdrawn"]:
            continue

        percentage = (earned / total_weight * 100).quantize(Decimal("0.01"))
        letter, points = letter_for(percentage)
        sem_end = SEMESTERS[meta["semester_id"] - 1][3]
        final_grades.append((eid, percentage, letter, points, sem_end))

    cur.executemany(
        "INSERT INTO assessment_marks (assessment_id, student_id, marks_obtained)"
        " VALUES (%s, %s, %s)",
        [r for r in marks if r[1] not in removed],
    )
    cur.executemany(
        "INSERT INTO final_grades (enrolment_id, percentage, letter_grade,"
        " grade_points, finalised_on) VALUES (%s, %s, %s, %s, %s)",
        [r for r in final_grades if enrolment_meta[r[0]]["student_id"] not in removed],
    )

    # -- semester results: computed from the grades just inserted ----------
    credits_of = {c[0]: c[2] for c in courses}
    grade_of = {fg[0]: fg[3] for fg in final_grades}

    by_student_semester: dict[tuple[int, int], list[tuple[int, Decimal]]] = {}
    for eid, meta in enrolment_meta.items():
        if eid not in grade_of:
            continue
        credits = credits_of[meta["course_code"]]
        key = (meta["student_id"], meta["semester_id"])
        by_student_semester.setdefault(key, []).append((credits, grade_of[eid]))

    semester_results = []
    for sid in range(1, N_STUDENTS + 1):
        cum_points = Decimal("0")
        cum_credits = 0
        for semester_id in range(1, len(SEMESTERS) + 1):
            rows = by_student_semester.get((sid, semester_id))
            if not rows:
                continue
            sem_points = sum(Decimal(c) * p for c, p in rows)
            sem_credits = sum(c for c, _ in rows)
            cum_points += sem_points
            cum_credits += sem_credits

            sgpa = (sem_points / sem_credits).quantize(Decimal("0.01"))
            cgpa = (cum_points / cum_credits).quantize(Decimal("0.01"))
            standing = ("good" if cgpa >= Decimal("2.50")
                        else "warning" if cgpa >= Decimal("2.00")
                        else "probation")
            semester_number = (semester_id
                               - student_meta[sid]["admission_semester_id"] + 1)
            semester_results.append((sid, semester_id, semester_number, sgpa,
                                     cgpa, cum_credits, standing))

    cur.executemany(
        "INSERT INTO semester_results (student_id, semester_id, semester_number,"
        " sgpa, cgpa, credits_earned, standing)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s)",
        [r for r in semester_results if r[0] not in removed],
    )

    # -- class sessions and attendance (TRAP 3: casing) --------------------
    class_sessions = []
    attendance = []
    session_id = 0

    enrolled_in_section: dict[int, list[int]] = {}
    for eid, meta in enrolment_meta.items():
        if meta["soft_deleted"]:
            continue
        enrolled_in_section.setdefault(meta["section_id"], []).append(
            meta["student_id"]
        )

    for sec_id, meta in section_meta.items():
        sem_start = SEMESTERS[meta["semester_id"] - 1][2]
        roster = enrolled_in_section.get(sec_id, [])
        if not roster:
            continue
        for week in range(SESSIONS_PER_SECTION):
            session_id += 1
            session_date = sem_start + dt.timedelta(days=7 * week + 2)
            class_sessions.append((session_id, sec_id, session_date))
            for sid in roster:
                roll = rng.random()
                if roll < 0.80:
                    status = rng.choice(PRESENT_FORMS)
                elif roll < 0.95:
                    status = rng.choice(ABSENT_FORMS)
                else:
                    status = rng.choice(LEAVE_FORMS)
                attendance.append((session_id, sid, status))

    cur.executemany(
        "INSERT INTO class_sessions (session_id, section_id, session_date)"
        " VALUES (%s, %s, %s)",
        class_sessions,
    )
    cur.executemany(
        "INSERT INTO attendance (session_id, student_id, status)"
        " VALUES (%s, %s, %s)",
        [r for r in attendance if r[1] not in removed],
    )

    # -- finance ------------------------------------------------------------
    fee_structures = []
    fee_for: dict[tuple[int, int], Decimal] = {}
    for programme_id, (_, _, level, duration) in enumerate(PROGRAMMES, start=1):
        base = 75000 if level == "BS" else 95000
        for semester_number in range(1, duration + 1):
            amount = Decimal(base + (semester_number - 1) * 2500)
            fee_structures.append((programme_id, semester_number, amount))
            fee_for[(programme_id, semester_number)] = amount
    cur.executemany(
        "INSERT INTO fee_structures (programme_id, semester_number,"
        " tuition_amount) VALUES (%s, %s, %s)",
        fee_structures,
    )

    invoices = []
    payments = []
    invoice_id = 0
    payment_id = 0
    for sid in range(1, N_STUDENTS + 1):
        meta = student_meta[sid]
        for semester_id in range(meta["first_sem"], len(SEMESTERS) + 1):
            semester_number = semester_id - meta["first_sem"] + 1
            # invoice matches the published fee structure for that programme
            amount = fee_for[(meta["programme_id"], semester_number)]
            sem_start = SEMESTERS[semester_id - 1][2]
            due_date = sem_start + dt.timedelta(days=30)
            invoice_id += 1
            invoices.append((invoice_id, sid, semester_id, amount, due_date))

            roll = rng.random()
            if roll < 0.70:                      # paid in full
                payment_id += 1
                payments.append((payment_id, invoice_id, amount,
                                 due_date - dt.timedelta(days=rng.randint(1, 20)),
                                 rng.choice(["bank", "online", "cash"])))
            elif roll < 0.90:                    # paid in two instalments
                half = (amount / 2).quantize(Decimal("0.01"))
                for n in range(2):
                    payment_id += 1
                    payments.append((
                        payment_id, invoice_id, half,
                        due_date + dt.timedelta(days=n * 30 - 10),
                        rng.choice(["bank", "online"]),
                    ))
            # remaining 10%: unpaid, so outstanding dues questions have answers

    invoice_student = {r[0]: r[1] for r in invoices}
    cur.executemany(
        "INSERT INTO fee_invoices (invoice_id, student_id, semester_id, amount,"
        " due_date) VALUES (%s, %s, %s, %s, %s)",
        [r for r in invoices if r[1] not in removed],
    )
    cur.executemany(
        "INSERT INTO fee_payments (payment_id, invoice_id, amount_paid, paid_on,"
        " method) VALUES (%s, %s, %s, %s, %s)",
        [r for r in payments if invoice_student[r[1]] not in removed],
    )

    cur.executemany(
        "INSERT INTO scholarships (scholarship_id, name, discount_percent)"
        " VALUES (%s, %s, %s)",
        [(i + 1, name, pct) for i, (name, pct) in enumerate(SCHOLARSHIP_NAMES)],
    )

    student_scholarships = set()
    for sid in range(1, N_STUDENTS + 1):
        if rng.random() < 0.18:
            scholarship_id = rng.randint(1, N_SCHOLARSHIPS)
            meta = student_meta[sid]
            for semester_id in range(meta["first_sem"], len(SEMESTERS) + 1):
                if rng.random() < 0.75:
                    student_scholarships.add((sid, scholarship_id, semester_id))
    cur.executemany(
        "INSERT INTO student_scholarships (student_id, scholarship_id,"
        " semester_id) VALUES (%s, %s, %s)",
        sorted(r for r in student_scholarships if r[0] not in removed),
    )

    # -- advisors (TRAP 4: stu_xref is not a teaching relationship) --------
    advisors = []
    for sid in range(1, N_STUDENTS + 1):
        programme_dept = PROGRAMMES[student_meta[sid]["programme_id"] - 1][1]
        pool = [t[0] for t in teachers if t[2] == programme_dept] or \
               [t[0] for t in teachers]
        advisors.append((sid, rng.choice(pool), dt.date(2025, 9, 15)))
    cur.executemany(
        "INSERT INTO stu_xref (student_id, teacher_id, assigned_on)"
        " VALUES (%s, %s, %s)",
        [r for r in advisors if r[0] not in removed],
    )

    # -- reset sequences so the serial columns continue correctly ----------
    for table, column in [
        ("departments", "dept_id"), ("programmes", "programme_id"),
        ("students", "student_id"), ("teachers", "teacher_id"),
        ("app_users", "user_id"), ("semesters", "semester_id"),
        ("course_offerings", "offering_id"), ("sections", "section_id"),
        ("rooms", "room_id"), ("timetable_slots", "slot_id"),
        ("enrolments", "enrolment_id"), ("assessments", "assessment_id"),
        ("class_sessions", "session_id"), ("fee_invoices", "invoice_id"),
        ("fee_payments", "payment_id"), ("scholarships", "scholarship_id"),
        ("rec_hist", "rec_id"),
    ]:
        cur.execute(
            f"SELECT setval(pg_get_serial_sequence('{table}', '{column}'),"
            f" COALESCE((SELECT MAX({column}) FROM {table}), 1))"
        )

    conn.commit()


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def report(conn) -> None:
    cur = conn.cursor()

    print("\nRow counts")
    print("-" * 46)
    cur.execute("""
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
        ORDER BY table_name
    """)
    for (table,) in cur.fetchall():
        cur.execute(f"SELECT count(*) FROM {table}")
        print(f"  {table:<24} {cur.fetchone()[0]:>8,}")

    print("\nTraps planted")
    print("-" * 46)
    checks = [
        ("soft-deleted students",
         "SELECT count(*) FROM students WHERE deleted_at IS NOT NULL"),
        ("soft-deleted enrolments",
         "SELECT count(*) FROM enrolments WHERE deleted_at IS NOT NULL"),
        ("NULL marks (absent)",
         "SELECT count(*) FROM assessment_marks WHERE marks_obtained IS NULL"),
        ("distinct attendance spellings",
         "SELECT count(DISTINCT status) FROM attendance"),
        ("withdrawn enrolments",
         "SELECT count(*) FROM rec_hist WHERE action = 'withdrawn'"),
        ("reinstated after withdrawal",
         "SELECT count(*) FROM rec_hist WHERE action = 'reinstated'"),
        ("courses run in >1 semester",
         "SELECT count(*) FROM (SELECT course_code FROM course_offerings"
         " GROUP BY course_code HAVING count(*) > 1) x"),
    ]
    for label, sql in checks:
        cur.execute(sql)
        print(f"  {label:<32} {cur.fetchone()[0]:>6,}")

    print("\nConsistency checks")
    print("-" * 46)
    cur.execute("""
        SELECT count(*) FROM final_grades fg
        JOIN enrolments e ON e.enrolment_id = fg.enrolment_id
        WHERE e.deleted_at IS NOT NULL
    """)
    print(f"  grades on deleted enrolments     {cur.fetchone()[0]:>6}  (want 0)")

    cur.execute("""
        SELECT count(*) FROM final_grades fg
        WHERE EXISTS (
            SELECT 1 FROM rec_hist r
            WHERE r.enrolment_id = fg.enrolment_id
              AND r.action = 'withdrawn'
              AND NOT EXISTS (
                  SELECT 1 FROM rec_hist r2
                  WHERE r2.enrolment_id = r.enrolment_id
                    AND r2.action = 'reinstated'
                    AND r2.action_date > r.action_date))
    """)
    print(f"  grades on withdrawn enrolments   {cur.fetchone()[0]:>6}  (want 0)")

    cur.execute("SELECT round(avg(cgpa), 2), min(cgpa), max(cgpa)"
                " FROM semester_results")
    avg, lo, hi = cur.fetchone()
    print(f"  CGPA  avg {avg}  min {lo}  max {hi}")

    cur.execute("SELECT status, count(*) FROM attendance GROUP BY status"
                " ORDER BY count(*) DESC")
    spellings = ", ".join(f"{s}={c:,}" for s, c in cur.fetchall())
    print(f"\n  attendance spellings: {spellings}")

    print("\nStudents by semester of their degree")
    print("-" * 46)
    cur.execute(f"""
        SELECT {CURRENT_SEMESTER_ID} - admission_semester_id + 1 AS semester_number,
               count(*)
        FROM students
        WHERE deleted_at IS NULL
        GROUP BY 1 ORDER BY 1
    """)
    for number, count in cur.fetchall():
        print(f"  semester {number}{'':<22} {count:>6}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-schema", action="store_true",
                        help="skip applying schema.sql; assumes tables exist")
    args = parser.parse_args()

    print(f"Connecting to {DSN}")
    with psycopg.connect(DSN) as conn:
        if not args.no_schema:
            print("Applying schema.sql")
            conn.execute((ROOT / "schema.sql").read_text(encoding="utf-8"))
            conn.commit()

        print(f"Generating data (seed {SEED})")
        generate(conn)
        # schema.sql drops and recreates the schema, which removes the
        # row-level security policies; re-apply them after loading data
        rls = ROOT / "rls.sql"
        if rls.exists():
            print("Applying rls.sql")
            conn.execute(rls.read_text(encoding="utf-8"))
            conn.commit()
        report(conn)

    print("\nDone.")


if __name__ == "__main__":
    main()
