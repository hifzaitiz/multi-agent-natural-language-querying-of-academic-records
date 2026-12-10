-- ============================================================================
-- Row-level security for V5.
--
-- Agents in V5 reach the database as agent_ro, a login that can only SELECT.
-- Before each query the MCP server sets, for that transaction only:
--     app.role        student | teacher | admin
--     app.student_id  the logged-in student's id, if a student
--     app.teacher_id  the logged-in teacher's id, if a teacher
-- These come from the guard, which reads app_users for the authenticated
-- user. They never come from the question text or from the model.
--
-- Policies then filter rows inside PostgreSQL itself. Even if the model
-- writes SELECT * FROM fee_invoices, a student gets only their own rows.
-- Row-level security denies by default: a row no policy admits is invisible.
--
-- The owner (academic) is not subject to these policies, because they are not
-- FORCEd. The generator, the scorer and V0 to V4 keep their full view.
--
-- Access rules (proposal section 11):
--   student  own enrolments, marks, grades, attendance, results, fees,
--            scholarships, advisor; public catalogue tables
--   teacher  students in their own sections: enrolments, marks, attendance,
--            grades, results; their own advisees; no fees or scholarships
--   admin    everything
-- Column masking of teachers' details is not implemented: the teachers table
-- stays readable in full.
-- ============================================================================

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agent_ro') THEN
    CREATE ROLE agent_ro LOGIN PASSWORD 'agent_ro';
  END IF;
END $$;

GRANT CONNECT ON DATABASE academic TO agent_ro;
GRANT USAGE ON SCHEMA public TO agent_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO agent_ro;
ALTER ROLE agent_ro SET default_transaction_read_only = on;


-- ---------------------------------------------------------------------------
-- Session identity, set per transaction by the MCP server
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION app_role() RETURNS text
LANGUAGE sql STABLE AS $$ SELECT current_setting('app.role', true) $$;

CREATE OR REPLACE FUNCTION app_student() RETURNS int
LANGUAGE sql STABLE AS $$ SELECT NULLIF(current_setting('app.student_id', true), '')::int $$;

CREATE OR REPLACE FUNCTION app_teacher() RETURNS int
LANGUAGE sql STABLE AS $$ SELECT NULLIF(current_setting('app.teacher_id', true), '')::int $$;


-- ---------------------------------------------------------------------------
-- Scope helpers. SECURITY DEFINER so they read the underlying tables as the
-- owner: a policy on enrolments that queried enrolments under row-level
-- security would recurse.
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION teacher_sections() RETURNS SETOF int
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
  SELECT section_id FROM section_teachers WHERE teacher_id = app_teacher()
$$;

CREATE OR REPLACE FUNCTION teacher_students() RETURNS SETOF int
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
  SELECT DISTINCT e.student_id FROM enrolments e
  JOIN section_teachers st ON st.section_id = e.section_id
  WHERE st.teacher_id = app_teacher()
$$;

CREATE OR REPLACE FUNCTION student_enrolments() RETURNS SETOF int
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
  SELECT enrolment_id FROM enrolments WHERE student_id = app_student()
$$;

CREATE OR REPLACE FUNCTION teacher_enrolments() RETURNS SETOF int
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
  SELECT e.enrolment_id FROM enrolments e
  JOIN section_teachers st ON st.section_id = e.section_id
  WHERE st.teacher_id = app_teacher()
$$;

CREATE OR REPLACE FUNCTION student_invoices() RETURNS SETOF int
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
  SELECT invoice_id FROM fee_invoices WHERE student_id = app_student()
$$;


-- ---------------------------------------------------------------------------
-- Policies
-- ---------------------------------------------------------------------------

ALTER TABLE students             ENABLE ROW LEVEL SECURITY;
ALTER TABLE app_users            ENABLE ROW LEVEL SECURITY;
ALTER TABLE enrolments           ENABLE ROW LEVEL SECURITY;
ALTER TABLE assessment_marks     ENABLE ROW LEVEL SECURITY;
ALTER TABLE attendance           ENABLE ROW LEVEL SECURITY;
ALTER TABLE final_grades         ENABLE ROW LEVEL SECURITY;
ALTER TABLE semester_results     ENABLE ROW LEVEL SECURITY;
ALTER TABLE rec_hist             ENABLE ROW LEVEL SECURITY;
ALTER TABLE fee_invoices         ENABLE ROW LEVEL SECURITY;
ALTER TABLE fee_payments         ENABLE ROW LEVEL SECURITY;
ALTER TABLE fee_structures       ENABLE ROW LEVEL SECURITY;
ALTER TABLE student_scholarships ENABLE ROW LEVEL SECURITY;
ALTER TABLE stu_xref             ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS scope ON students;
CREATE POLICY scope ON students FOR SELECT TO agent_ro USING (
  app_role() = 'admin'
  OR student_id = app_student()
  OR student_id IN (SELECT teacher_students()));

DROP POLICY IF EXISTS scope ON app_users;
CREATE POLICY scope ON app_users FOR SELECT TO agent_ro USING (
  app_role() = 'admin'
  OR student_id = app_student()
  OR teacher_id = app_teacher());

DROP POLICY IF EXISTS scope ON enrolments;
CREATE POLICY scope ON enrolments FOR SELECT TO agent_ro USING (
  app_role() = 'admin'
  OR student_id = app_student()
  OR section_id IN (SELECT teacher_sections()));

DROP POLICY IF EXISTS scope ON assessment_marks;
CREATE POLICY scope ON assessment_marks FOR SELECT TO agent_ro USING (
  app_role() = 'admin'
  OR student_id = app_student()
  OR assessment_id IN (SELECT assessment_id FROM assessments
                       WHERE section_id IN (SELECT teacher_sections())));

DROP POLICY IF EXISTS scope ON attendance;
CREATE POLICY scope ON attendance FOR SELECT TO agent_ro USING (
  app_role() = 'admin'
  OR student_id = app_student()
  OR session_id IN (SELECT session_id FROM class_sessions
                    WHERE section_id IN (SELECT teacher_sections())));

DROP POLICY IF EXISTS scope ON final_grades;
CREATE POLICY scope ON final_grades FOR SELECT TO agent_ro USING (
  app_role() = 'admin'
  OR enrolment_id IN (SELECT student_enrolments())
  OR enrolment_id IN (SELECT teacher_enrolments()));

DROP POLICY IF EXISTS scope ON semester_results;
CREATE POLICY scope ON semester_results FOR SELECT TO agent_ro USING (
  app_role() = 'admin'
  OR student_id = app_student()
  OR student_id IN (SELECT teacher_students()));

DROP POLICY IF EXISTS scope ON rec_hist;
CREATE POLICY scope ON rec_hist FOR SELECT TO agent_ro USING (
  app_role() = 'admin'
  OR enrolment_id IN (SELECT student_enrolments())
  OR enrolment_id IN (SELECT teacher_enrolments()));

DROP POLICY IF EXISTS scope ON fee_invoices;
CREATE POLICY scope ON fee_invoices FOR SELECT TO agent_ro USING (
  app_role() = 'admin' OR student_id = app_student());

DROP POLICY IF EXISTS scope ON fee_payments;
CREATE POLICY scope ON fee_payments FOR SELECT TO agent_ro USING (
  app_role() = 'admin' OR invoice_id IN (SELECT student_invoices()));

DROP POLICY IF EXISTS scope ON fee_structures;
CREATE POLICY scope ON fee_structures FOR SELECT TO agent_ro USING (
  app_role() = 'admin');

DROP POLICY IF EXISTS scope ON student_scholarships;
CREATE POLICY scope ON student_scholarships FOR SELECT TO agent_ro USING (
  app_role() = 'admin' OR student_id = app_student());

DROP POLICY IF EXISTS scope ON stu_xref;
CREATE POLICY scope ON stu_xref FOR SELECT TO agent_ro USING (
  app_role() = 'admin'
  OR student_id = app_student()
  OR teacher_id = app_teacher());


-- ---------------------------------------------------------------------------
-- The identity the policies trust must not be changeable from inside a query.
--
-- set_config() is callable in a SELECT, so without this a single query run as
-- student 43 could make itself admin and read every row:
--     SELECT count(*) FROM fee_invoices, (SELECT set_config('app.role','admin',true)) x
-- returned all 587 invoices before this was added. The MCP server's text
-- filter also blocks set_config, but the database must not depend on it.
-- The MCP server sets identity with SET LOCAL, using validated values only,
-- and runs agent SQL as a single prepared statement, so a second statement
-- such as SET LOCAL app.role = 'admin' cannot be appended either.
-- ---------------------------------------------------------------------------
REVOKE EXECUTE ON FUNCTION pg_catalog.set_config(text, text, boolean) FROM PUBLIC;
