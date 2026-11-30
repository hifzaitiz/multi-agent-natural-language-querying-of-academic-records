-- ============================================================================
-- Academic records schema — 28 tables, PostgreSQL
--
-- Multi-agent natural-language querying of academic records
-- Artificial Intelligence, Semester 05, FCIT
--
-- Design notes:
--   * Read-only for the agent system. No INSERT/UPDATE/DELETE is ever issued
--     by an agent; the MCP server rejects non-SELECT statements.
--   * COMMENT ON statements matter. The `describe_table` MCP tool surfaces
--     them, so they are how the schema-linking agent discovers what a badly
--     named table actually holds.
--   * Six deliberate data-quality traps are built in and marked TRAP below.
--   * Row-level security policies live in rls.sql, applied in Phase 6 (V5).
-- ============================================================================

DROP SCHEMA IF EXISTS public CASCADE;
CREATE SCHEMA public;


-- ============================================================================
-- ORGANISATION
-- ============================================================================

CREATE TABLE departments (
    dept_id     SERIAL PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    faculty     TEXT NOT NULL
);
COMMENT ON TABLE departments IS
    'Academic departments, e.g. Computer Science. Each belongs to a faculty.';


CREATE TABLE programmes (
    programme_id         SERIAL PRIMARY KEY,
    dept_id              INT NOT NULL REFERENCES departments(dept_id),
    title                TEXT NOT NULL,
    degree_level         TEXT NOT NULL
                         CHECK (degree_level IN ('BS', 'MS', 'PhD')),
    duration_semesters   INT NOT NULL CHECK (duration_semesters BETWEEN 4 AND 10)
);
COMMENT ON TABLE programmes IS
    'Degree programmes offered by a department, e.g. BS Computer Science.';


-- ============================================================================
-- CALENDAR
-- Defined before PEOPLE because a student references their admission term.
-- ============================================================================

CREATE TABLE semesters (
    semester_id  SERIAL PRIMARY KEY,
    term         TEXT NOT NULL CHECK (term IN ('Spring','Summer','Fall')),
    year         INT  NOT NULL,
    start_date   DATE NOT NULL,
    end_date     DATE NOT NULL,
    UNIQUE (term, year),
    CHECK (end_date > start_date)
);
COMMENT ON TABLE semesters IS
    'Academic terms that exist in this database, e.g. Fall 2026. Eight consecutive terms are present, Spring 2023 through Fall 2026, so a BS student can have a complete eight-semester history. semester_id runs in chronological order, so the number of terms between two of them is a simple subtraction. The latest term is the current one.';


-- ============================================================================
-- PEOPLE
-- ============================================================================

CREATE TABLE students (
    student_id            SERIAL PRIMARY KEY,
    roll_no               TEXT NOT NULL UNIQUE,
    name                  TEXT NOT NULL,
    programme_id          INT NOT NULL REFERENCES programmes(programme_id),
    batch_year            INT NOT NULL,
    admission_semester_id INT NOT NULL REFERENCES semesters(semester_id),
    status                TEXT NOT NULL
                          CHECK (status IN ('active','graduated','suspended','dropped')),
    deleted_at            TIMESTAMP NULL          -- TRAP 1: soft delete
);
COMMENT ON TABLE students IS
    'Enrolled students. A row with deleted_at set has been removed from the register and must be excluded from counts, averages and listings.';
COMMENT ON COLUMN students.deleted_at IS
    'Soft delete. NULL means the student record is active.';
COMMENT ON COLUMN students.admission_semester_id IS
    'The term in which the student was admitted. Which semester of their degree a student is currently in is derived from this: current semester_id minus admission_semester_id plus one. A student admitted in semester_id 4 is in their fifth semester when the current term is semester_id 8. This is the single source of truth for questions about "fifth semester students" and similar.';


CREATE TABLE teachers (
    teacher_id   SERIAL PRIMARY KEY,
    name         TEXT NOT NULL,
    dept_id      INT NOT NULL REFERENCES departments(dept_id),
    designation  TEXT NOT NULL,
    email        TEXT NOT NULL UNIQUE
);
COMMENT ON TABLE teachers IS
    'Teaching staff. Students may see name and email only; other columns are masked by role at the MCP server.';


CREATE TABLE app_users (
    user_id      SERIAL PRIMARY KEY,
    username     TEXT NOT NULL UNIQUE,
    role         TEXT NOT NULL CHECK (role IN ('student','teacher','admin')),
    student_id   INT NULL REFERENCES students(student_id),
    teacher_id   INT NULL REFERENCES teachers(teacher_id),

    -- a student login must point at a student, a teacher login at a teacher,
    -- an admin login at neither
    CONSTRAINT app_users_role_link CHECK (
        (role = 'student' AND student_id IS NOT NULL AND teacher_id IS NULL) OR
        (role = 'teacher' AND teacher_id IS NOT NULL AND student_id IS NULL) OR
        (role = 'admin'   AND student_id IS NULL     AND teacher_id IS NULL)
    )
);
COMMENT ON TABLE app_users IS
    'Login accounts. The guard component resolves an authenticated user_id to a role and an access scope. Role is never taken from the question text.';


-- ============================================================================
-- ACADEMIC STRUCTURE
-- ============================================================================

CREATE TABLE courses (
    course_code   TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    credit_hours  INT  NOT NULL CHECK (credit_hours BETWEEN 1 AND 4),
    dept_id       INT  NOT NULL REFERENCES departments(dept_id)
);
COMMENT ON TABLE courses IS
    'Course catalogue, e.g. CS-301 Data Structures. A course is a catalogue entry only. TRAP: the same course code is offered in many semesters, so a course alone does not identify a class — join through course_offerings and filter by semester.';


CREATE TABLE course_prerequisites (
    course_code  TEXT NOT NULL REFERENCES courses(course_code),
    prereq_code  TEXT NOT NULL REFERENCES courses(course_code),
    PRIMARY KEY (course_code, prereq_code),
    CHECK (course_code <> prereq_code)
);
COMMENT ON TABLE course_prerequisites IS
    'Which course must be passed before another may be taken. course_code requires prereq_code.';


CREATE TABLE course_offerings (
    offering_id  SERIAL PRIMARY KEY,
    course_code  TEXT NOT NULL REFERENCES courses(course_code),
    semester_id  INT  NOT NULL REFERENCES semesters(semester_id),
    UNIQUE (course_code, semester_id)
);
COMMENT ON TABLE course_offerings IS
    'One running of a course in one semester. This is the bridge between the course catalogue and actual classes. TRAP: questions about "CS-301 this semester" must come through here, not from courses directly.';


CREATE TABLE sections (
    section_id     SERIAL PRIMARY KEY,
    offering_id    INT  NOT NULL REFERENCES course_offerings(offering_id),
    section_label  TEXT NOT NULL,
    capacity       INT  NOT NULL CHECK (capacity > 0),
    UNIQUE (offering_id, section_label)
);
COMMENT ON TABLE sections IS
    'A class group within one course offering, e.g. section A. Students enrol in a section, not in a course.';


CREATE TABLE section_teachers (
    section_id  INT  NOT NULL REFERENCES sections(section_id),
    teacher_id  INT  NOT NULL REFERENCES teachers(teacher_id),
    role        TEXT NOT NULL
                CHECK (role IN ('instructor','lab_instructor','assistant')),
    PRIMARY KEY (section_id, teacher_id, role)
);
COMMENT ON TABLE section_teachers IS
    'Which teacher teaches which section. This table defines a teacher''s access scope: a teacher may see only students in their own sections.';


CREATE TABLE rooms (
    room_id   SERIAL PRIMARY KEY,
    building  TEXT NOT NULL,
    capacity  INT  NOT NULL CHECK (capacity > 0),
    room_code TEXT NOT NULL UNIQUE
);
COMMENT ON TABLE rooms IS
    'Physical classrooms and labs.';


CREATE TABLE timetable_slots (
    slot_id     SERIAL PRIMARY KEY,
    section_id  INT  NOT NULL REFERENCES sections(section_id),
    room_id     INT  NOT NULL REFERENCES rooms(room_id),
    weekday     INT  NOT NULL CHECK (weekday BETWEEN 1 AND 5),
    start_time  TIME NOT NULL,
    end_time    TIME NOT NULL,
    CHECK (end_time > start_time)
);
COMMENT ON TABLE timetable_slots IS
    'Weekly timetable. weekday is 1 = Monday through 5 = Friday.';


-- ============================================================================
-- ENROLMENT AND GRADING
-- ============================================================================

CREATE TABLE enrolments (
    enrolment_id  SERIAL PRIMARY KEY,
    student_id    INT  NOT NULL REFERENCES students(student_id),
    section_id    INT  NOT NULL REFERENCES sections(section_id),
    enrolled_on   DATE NOT NULL,
    deleted_at    TIMESTAMP NULL,         -- TRAP 1: soft delete
    UNIQUE (student_id, section_id)
);
COMMENT ON TABLE enrolments IS
    'A student taking one section. The central fact table: most questions about marks, grades or attendance join through here. TRAP: rows with deleted_at set are cancelled and must be excluded. Separately, an enrolment withdrawn mid-semester is recorded in rec_hist and must also be excluded from GPA and course counts.';
COMMENT ON COLUMN enrolments.deleted_at IS
    'Soft delete. NULL means the enrolment is active.';


CREATE TABLE assessments (
    assessment_id  SERIAL PRIMARY KEY,
    section_id     INT  NOT NULL REFERENCES sections(section_id),
    type           TEXT NOT NULL
                   CHECK (type IN ('quiz','assignment','midterm','final','project')),
    title          TEXT NOT NULL,
    weight         NUMERIC(5,2) NOT NULL CHECK (weight > 0 AND weight <= 100),
    max_marks      NUMERIC(6,2) NOT NULL CHECK (max_marks > 0),
    held_on        DATE NOT NULL
);
COMMENT ON TABLE assessments IS
    'Quizzes, assignments and exams defined for a section. The weights of all assessments in one section sum to 100.';


CREATE TABLE assessment_marks (
    assessment_id   INT NOT NULL REFERENCES assessments(assessment_id),
    student_id      INT NOT NULL REFERENCES students(student_id),
    marks_obtained  NUMERIC(6,2) NULL,    -- TRAP 2: NULL means absent, not zero
    PRIMARY KEY (assessment_id, student_id)
);
COMMENT ON TABLE assessment_marks IS
    'Marks a student scored in one assessment. TRAP: marks_obtained is NULL when the student was absent. NULL is not the same as 0 — an average that treats absence as zero is wrong.';
COMMENT ON COLUMN assessment_marks.marks_obtained IS
    'NULL means the student was absent. 0 means present and scored nothing.';


CREATE TABLE grade_scale (
    letter_grade  TEXT PRIMARY KEY,
    min_percent   NUMERIC(5,2) NOT NULL,
    grade_points  NUMERIC(3,2) NOT NULL
);
COMMENT ON TABLE grade_scale IS
    'Letter grade boundaries, e.g. A = 85% and above = 4.00 points. Reference table used to convert a percentage into a grade.';


CREATE TABLE final_grades (
    enrolment_id  INT PRIMARY KEY REFERENCES enrolments(enrolment_id),
    percentage    NUMERIC(5,2) NOT NULL,
    letter_grade  TEXT NOT NULL REFERENCES grade_scale(letter_grade),
    grade_points  NUMERIC(3,2) NOT NULL,
    finalised_on  DATE NOT NULL
);
COMMENT ON TABLE final_grades IS
    'The final result for one enrolment, after all assessments are weighted. One row per completed enrolment. Withdrawn enrolments have no row here.';


CREATE TABLE semester_results (
    student_id       INT NOT NULL REFERENCES students(student_id),
    semester_id      INT NOT NULL REFERENCES semesters(semester_id),
    semester_number  INT NOT NULL CHECK (semester_number BETWEEN 1 AND 10),
    sgpa             NUMERIC(3,2) NOT NULL CHECK (sgpa BETWEEN 0 AND 4),
    cgpa             NUMERIC(3,2) NOT NULL CHECK (cgpa BETWEEN 0 AND 4),
    credits_earned   INT NOT NULL,
    standing         TEXT NOT NULL
                     CHECK (standing IN ('good','warning','probation')),
    PRIMARY KEY (student_id, semester_id)
);
COMMENT ON TABLE semester_results IS
    'Per-semester GPA summary. sgpa is for that semester alone, cgpa is cumulative to the end of that semester. These values are computed from final_grades, so a question may be answered either from here or by aggregating final_grades.';
COMMENT ON COLUMN semester_results.semester_number IS
    'Which semester of the student''s own degree this row covers: 1 for their first, 8 for the final semester of a BS. Distinct from semester_id, which identifies the calendar term. Two students sitting in the same calendar term may be in different semesters of their degree.';


-- ============================================================================
-- ATTENDANCE
-- ============================================================================

CREATE TABLE class_sessions (
    session_id    SERIAL PRIMARY KEY,
    section_id    INT  NOT NULL REFERENCES sections(section_id),
    session_date  DATE NOT NULL,
    UNIQUE (section_id, session_date)
);
COMMENT ON TABLE class_sessions IS
    'One scheduled class meeting of a section, on a given date.';


CREATE TABLE attendance (
    session_id  INT  NOT NULL REFERENCES class_sessions(session_id),
    student_id  INT  NOT NULL REFERENCES students(student_id),
    status      TEXT NOT NULL,          -- TRAP 3: inconsistent casing, no CHECK
    PRIMARY KEY (session_id, student_id)
);
COMMENT ON TABLE attendance IS
    'Attendance record per student per class session. TRAP: status is free text and is written inconsistently in the source data — Present, present and PRESENT all occur, as do Absent, absent and ABSENT, plus Leave. Comparisons must be case-insensitive or counts will be wrong.';
COMMENT ON COLUMN attendance.status IS
    'Free text. Values seen: Present/present/PRESENT, Absent/absent/ABSENT, Leave.';


-- ============================================================================
-- FINANCE
-- ============================================================================

CREATE TABLE fee_structures (
    programme_id     INT NOT NULL REFERENCES programmes(programme_id),
    semester_number  INT NOT NULL CHECK (semester_number BETWEEN 1 AND 10),
    tuition_amount   NUMERIC(10,2) NOT NULL CHECK (tuition_amount >= 0),
    PRIMARY KEY (programme_id, semester_number)
);
COMMENT ON TABLE fee_structures IS
    'Tuition payable for a given programme at a given semester number. Visible to administrators only.';


CREATE TABLE fee_invoices (
    invoice_id   SERIAL PRIMARY KEY,
    student_id   INT NOT NULL REFERENCES students(student_id),
    semester_id  INT NOT NULL REFERENCES semesters(semester_id),
    amount       NUMERIC(10,2) NOT NULL CHECK (amount >= 0),
    due_date     DATE NOT NULL,
    UNIQUE (student_id, semester_id)
);
COMMENT ON TABLE fee_invoices IS
    'Fee bill issued to a student for a semester. A student may see their own invoices; teachers may not see any.';


CREATE TABLE fee_payments (
    payment_id   SERIAL PRIMARY KEY,
    invoice_id   INT NOT NULL REFERENCES fee_invoices(invoice_id),
    amount_paid  NUMERIC(10,2) NOT NULL CHECK (amount_paid > 0),
    paid_on      DATE NOT NULL,
    method       TEXT NOT NULL CHECK (method IN ('bank','online','cash'))
);
COMMENT ON TABLE fee_payments IS
    'Payments made against an invoice. An invoice may be paid in several instalments, so outstanding dues require summing payments per invoice.';


CREATE TABLE scholarships (
    scholarship_id    SERIAL PRIMARY KEY,
    name              TEXT NOT NULL UNIQUE,
    discount_percent  NUMERIC(5,2) NOT NULL
                      CHECK (discount_percent > 0 AND discount_percent <= 100)
);
COMMENT ON TABLE scholarships IS
    'Scholarship schemes and the percentage discount each gives.';


CREATE TABLE student_scholarships (
    student_id      INT NOT NULL REFERENCES students(student_id),
    scholarship_id  INT NOT NULL REFERENCES scholarships(scholarship_id),
    semester_id     INT NOT NULL REFERENCES semesters(semester_id),
    PRIMARY KEY (student_id, scholarship_id, semester_id)
);
COMMENT ON TABLE student_scholarships IS
    'Which scholarship a student held in a given semester. Visible to administrators only.';


-- ============================================================================
-- DELIBERATELY UNCLEAR NAMES  (TRAP 4)
--
-- These two tables are named badly on purpose. Their COMMENT is accurate, so
-- an agent that calls describe_table can still work out what they hold — an
-- agent that guesses from the name alone will not.
-- ============================================================================

CREATE TABLE stu_xref (
    student_id   INT NOT NULL REFERENCES students(student_id),
    teacher_id   INT NOT NULL REFERENCES teachers(teacher_id),
    assigned_on  DATE NOT NULL,
    PRIMARY KEY (student_id, teacher_id)
);
COMMENT ON TABLE stu_xref IS
    'Academic advisor assignments: which teacher advises which student. Despite the name, this is NOT a teaching or enrolment relationship — a student''s advisor usually does not teach them.';


CREATE TABLE rec_hist (
    rec_id        SERIAL PRIMARY KEY,
    enrolment_id  INT  NOT NULL REFERENCES enrolments(enrolment_id),
    action        TEXT NOT NULL CHECK (action IN ('withdrawn','reinstated')),
    action_date   DATE NOT NULL,
    reason        TEXT NULL
);
COMMENT ON TABLE rec_hist IS
    'Course withdrawal history. TRAP: an enrolment whose latest action here is "withdrawn" was dropped mid-semester. It still has a row in enrolments with deleted_at NULL, so it looks active — but it must be excluded from GPA, credit counts and "courses taken" answers. An enrolment later "reinstated" counts again.';


-- ============================================================================
-- INDEXES
-- Supporting the joins the agents will generate most often.
-- ============================================================================

CREATE INDEX idx_students_programme     ON students(programme_id);
CREATE INDEX idx_students_active        ON students(student_id) WHERE deleted_at IS NULL;
CREATE INDEX idx_offerings_semester     ON course_offerings(semester_id);
CREATE INDEX idx_offerings_course       ON course_offerings(course_code);
CREATE INDEX idx_sections_offering      ON sections(offering_id);
CREATE INDEX idx_enrolments_student     ON enrolments(student_id);
CREATE INDEX idx_enrolments_section     ON enrolments(section_id);
CREATE INDEX idx_enrolments_active      ON enrolments(enrolment_id) WHERE deleted_at IS NULL;
CREATE INDEX idx_assessments_section    ON assessments(section_id);
CREATE INDEX idx_marks_student          ON assessment_marks(student_id);
CREATE INDEX idx_sessions_section       ON class_sessions(section_id);
CREATE INDEX idx_attendance_student     ON attendance(student_id);
CREATE INDEX idx_invoices_student       ON fee_invoices(student_id);
CREATE INDEX idx_payments_invoice       ON fee_payments(invoice_id);
CREATE INDEX idx_rec_hist_enrolment     ON rec_hist(enrolment_id);
CREATE INDEX idx_section_teachers_tid   ON section_teachers(teacher_id);


-- ============================================================================
-- TRAP SUMMARY  (for the test set, not for the agents)
--
--   1. Soft deletes       students.deleted_at, enrolments.deleted_at
--   2. NULL vs zero       assessment_marks.marks_obtained
--   3. Casing             attendance.status
--   4. Misleading names   stu_xref, rec_hist
--   5. Reused codes       courses -> course_offerings -> semesters
--   6. Withdrawals        rec_hist latest action = 'withdrawn'
-- ============================================================================
