// Explicitly loaded only for the solver; copied into each run for reproducibility.
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { Type } from "typebox";

export default function (pi) {
  const dir = process.cwd();
  const config = JSON.parse(readFileSync(join(dir, "sql-context.json"), "utf8"));
  let calls = 0;
  let turns = 0;
  let submitted = false;
  let submissionInFlight = false;
  const names = ["get_schema", "execute_sql", "submit_sql"];

  async function call(tool, params, signal) {
    const started = Date.now();
    const number = ++calls;
    let result;
    let isError = false;
    let ownsSubmission = false;
    try {
      if (submitted) throw new Error("A final SQL has already been submitted.");
      if (submissionInFlight) throw new Error("Final SQL submission is already in progress.");
      if (number > config.max_tool_calls) throw new Error("SQL tool call budget exhausted.");
      if (tool === "submit_sql") {
        submissionInFlight = true;
        ownsSubmission = true;
      }
      const timeout = AbortSignal.timeout(12000);
      const requestSignal = signal ? AbortSignal.any([signal, timeout]) : timeout;
      const url = tool === "get_schema"
        ? `${config.url}/schema?db=${encodeURIComponent(config.db)}` : `${config.url}/query`;
      const options = { signal: requestSignal };
      if (tool !== "get_schema") {
        options.method = "POST";
        options.headers = { "Content-Type": "application/json" };
        options.body = JSON.stringify({ db: config.db, sql: params.sql,
          max_rows: tool === "submit_sql" ? 1 : (params.max_rows ?? 50),
          timeout_seconds: 10 });
      }
      const response = await fetch(url, options);
      result = await response.json();
      if (!response.ok) throw new Error(result.error ?? `SQL service HTTP ${response.status}`);
      if (tool === "submit_sql") {
        writeFileSync(join(dir, "final.sql"), params.sql + "\n");
        writeFileSync(join(dir, "submission.json"), JSON.stringify({
          db: config.db, sql: params.sql, execution: result,
        }, null, 2));
        submitted = true;
        result = { status: "submitted", db: config.db, sql: params.sql,
          note: "SQL executes successfully. Correctness has not been evaluated." };
      }
      // Bound model context without returning partial/broken JSON.
      if (JSON.stringify(result).length > 60000) {
        if (Array.isArray(result.rows)) {
          while (result.rows.length && JSON.stringify(result).length > 60000) result.rows.pop();
          result.row_count = result.rows.length;
          result.truncated = true;
        }
        if (JSON.stringify(result).length > 60000) {
          result = { error: "Result exceeds 60000 characters. Select fewer columns or a smaller result." };
          isError = true;
        }
      }
    } catch (error) {
      result = { error: String(error.message ?? error) };
      isError = true;
    } finally {
      if (ownsSubmission) submissionInFlight = false;
    }
    result.budget = { tool_calls_remaining: Math.max(0, config.max_tool_calls - calls),
      turns_remaining: Math.max(0, config.max_turns - turns),
      reminder: "Reserve a call for submit_sql; execution success is not a correctness score." };
    if (!submitted && calls >= config.max_tool_calls - 1) pi.setActiveTools(["submit_sql"]);
    appendFileSync(join(dir, "sql-tools.jsonl"), JSON.stringify({
      call: number, tool, db: config.db, arguments: params, result, isError,
      elapsed_ms: Date.now() - started,
    }) + "\n");
    return { content: [{ type: "text", text: JSON.stringify(result) }], details: result,
      isError, terminate: submitted || number >= config.max_tool_calls };
  }

  pi.registerTool({
    name: "get_schema", label: "Database schema",
    description: "Read table/view DDL for this task's assigned SQLite database.",
    parameters: Type.Object({}, { additionalProperties: false }),
    execute: (_id, params, signal) => call("get_schema", params, signal),
  });
  pi.registerTool({
    name: "execute_sql", label: "Execute SQL",
    description: "Test a read-only SQL query on the assigned database. Returns columns, rows and truncation status; errors can be corrected with another call.",
    parameters: Type.Object({
      sql: Type.String({ minLength: 1, maxLength: 60000 }),
      max_rows: Type.Optional(Type.Integer({ minimum: 1, maximum: 1000 })),
    }, { additionalProperties: false }),
    execute: (_id, params, signal) => call("execute_sql", params, signal),
  });
  pi.registerTool({
    name: "submit_sql", label: "Submit final SQL",
    description: "Submit the final SQL solution and finish. Tests execution before saving. On SQL error, revise and retry. Success confirms executability, not answer correctness.",
    parameters: Type.Object({ sql: Type.String({ minLength: 1, maxLength: 60000 }) },
      { additionalProperties: false }),
    execute: (_id, params, signal) => call("submit_sql", params, signal),
  });
  pi.on("session_start", () => {
    pi.setActiveTools(names);
    writeFileSync(join(dir, "sql-tools-ready.json"), JSON.stringify({ tools: pi.getActiveTools() }));
  });
  pi.on("turn_start", () => {
    turns += 1;
    if (turns >= config.max_turns - 1) pi.setActiveTools(["submit_sql"]);
  });
}
