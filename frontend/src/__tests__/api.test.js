import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  parseProfile,
  apiRequest,
  formatErrorDetail,
  validatePassword,
} from "../api.js";

describe("formatErrorDetail", () => {
  it("returns string details unchanged", () => {
    expect(formatErrorDetail("Incorrect email or password.", 401)).toBe(
      "Incorrect email or password."
    );
  });

  it("formats FastAPI validation error lists instead of [object Object]", () => {
    const detail = [
      {
        loc: ["body", "password"],
        msg: "Value error, Password must contain at least one letter and one number.",
      },
      { loc: ["body", "email"], msg: "value is not a valid email address" },
    ];
    const text = formatErrorDetail(detail, 422);
    expect(text).toContain("password: Password must contain");
    expect(text).toContain("email: value is not a valid email address");
    expect(text).not.toContain("[object Object]");
  });

  it("falls back to the status code", () => {
    expect(formatErrorDetail(undefined, 500)).toBe("Request failed (500).");
  });
});

describe("validatePassword", () => {
  it("accepts a password with letters and numbers", () => {
    expect(validatePassword("Password123")).toBe("");
  });

  it("rejects short, letter-only, number-only and over-long passwords", () => {
    expect(validatePassword("abc1")).not.toBe("");
    expect(validatePassword("onlyletters")).not.toBe("");
    expect(validatePassword("12345678")).not.toBe("");
    expect(validatePassword("ş".repeat(40) + "1")).not.toBe("");
  });
});

describe("apiRequest", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("sends JSON body and bearer token", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: () => Promise.resolve({ ok: true }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const data = await apiRequest("/predict", {
      method: "POST",
      body: { symptoms: "cough" },
      token: "abc",
    });

    expect(data).toEqual({ ok: true });
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toMatch(/\/predict$/);
    expect(options.headers.Authorization).toBe("Bearer abc");
    expect(options.headers["Content-Type"]).toBe("application/json");
    expect(JSON.parse(options.body)).toEqual({ symptoms: "cough" });
  });

  it("throws ApiError with status for error responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 401,
        json: () => Promise.resolve({ detail: "Not authenticated." }),
      })
    );

    await expect(apiRequest("/me", { token: "bad" })).rejects.toMatchObject({
      name: "ApiError",
      status: 401,
      message: "Not authenticated.",
    });
  });

  it("returns null for 204 responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({ ok: true, status: 204 })
    );
    expect(await apiRequest("/analyses/1", { method: "DELETE" })).toBeNull();
  });

  it("reports network failures clearly", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fail")));
    const error = await apiRequest("/health").catch((err) => err);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(0);
    expect(error.message).toContain("Cannot reach");
  });
});

describe("parseProfile", () => {
  const valid = { age: "30", sex: "female", height_cm: "165", weight_kg: "60" };

  it("converts a valid form to numbers", () => {
    expect(parseProfile(valid)).toEqual({
      error: "",
      profile: { age: 30, sex: "female", height_cm: 165, weight_kg: 60 },
    });
  });

  it("rejects missing or out-of-range values", () => {
    expect(parseProfile({ ...valid, age: "" }).error).toMatch(/Age/);
    expect(parseProfile({ ...valid, age: "12.5" }).error).toMatch(/Age/);
    expect(parseProfile({ ...valid, sex: "" }).error).toMatch(/sex/);
    expect(parseProfile({ ...valid, height_cm: "1.65" }).error).toMatch(/Height/);
    expect(parseProfile({ ...valid, weight_kg: "400" }).error).toMatch(/Weight/);
    expect(parseProfile({ ...valid, height_cm: "45", weight_kg: "300" }).error).toMatch(/check/);
  });
});
