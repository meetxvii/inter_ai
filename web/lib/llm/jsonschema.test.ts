import { describe, expect, it } from "vitest";
import { feedback, validate, type Schema } from "./jsonschema";

const person: Schema = {
  type: "object",
  properties: { name: { type: "string", minLength: 1 }, age: { type: "integer", minimum: 0, maximum: 130 }, role: { enum: ["a", "b"] } },
  required: ["name", "age"],
  additionalProperties: false,
};

describe("validate", () => {
  it("accepts a conforming value", () => expect(validate({ name: "A", age: 3, role: "a" }, person)).toEqual([]));
  it("reports missing required fields with their path", () => {
    expect(validate({ name: "A" }, person)).toEqual([{ path: "$.age", message: "is required" }]);
  });
  it("reports wrong types, and an integer is a number but a string is not", () => {
    expect(validate({ name: "A", age: "3" }, person)).toEqual([{ path: "$.age", message: "expected integer, got string" }]);
    expect(validate(3, { type: "number" })).toEqual([]);
    expect(validate(3.5, { type: "integer" })).toHaveLength(1);
  });
  it("checks enum, range, length and extra properties", () => {
    const errs = validate({ name: "", age: 200, role: "c", extra: 1 }, person).map((e) => e.path).sort();
    expect(errs).toEqual(["$.age", "$.extra", "$.name", "$.role"]);
  });
  it("walks arrays", () => {
    const s: Schema = { type: "array", items: { type: "integer" }, minItems: 2 };
    expect(validate([1, "x"], s)).toEqual([{ path: "$[1]", message: "expected integer, got string" }]);
    expect(validate([1], s)).toEqual([{ path: "$", message: "must have at least 2 items" }]);
  });
  it("feedback lists every error on its own line", () => {
    const msg = feedback(validate({ name: "A", age: "x" }, person));
    expect(msg).toContain("- $.age: expected integer, got string");
    expect(msg.split("\n").length).toBe(2);
  });
});
