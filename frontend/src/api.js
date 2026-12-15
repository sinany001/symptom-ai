export const API_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

// FastAPI returns `detail` either as a string or, for validation errors,
// as a list of { loc, msg } objects.
export function formatErrorDetail(detail, status) {
  if (typeof detail === "string" && detail) {
    return detail;
  }

  if (Array.isArray(detail) && detail.length > 0) {
    return detail
      .map((item) => {
        const field = Array.isArray(item?.loc)
          ? item.loc.filter((part) => part !== "body").join(".")
          : "";
        const message = String(item?.msg || "Invalid value").replace(
          /^Value error, /,
          ""
        );
        return field ? `${field}: ${message}` : message;
      })
      .join(" ");
  }

  return status
    ? `Request failed (${status}).`
    : "Request failed.";
}

export async function apiRequest(path, { method = "GET", body, token } = {}) {
  const headers = {};
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(
      "Cannot reach the SymptomAI server. Check that the FastAPI backend is running.",
      0
    );
  }

  if (response.status === 204) {
    return null;
  }

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new ApiError(
      formatErrorDetail(data.detail, response.status),
      response.status
    );
  }

  return data;
}

export function validatePassword(password) {
  if (password.length < 8) {
    return "Password must be at least 8 characters long.";
  }
  if (new TextEncoder().encode(password).length > 72) {
    return "Password is too long.";
  }
  if (!/[A-Za-z]/.test(password) || !/\d/.test(password)) {
    return "Password must contain at least one letter and one number.";
  }
  return "";
}

export function formatSymptom(symptom) {
  return symptom.replaceAll("_", " ");
}

export const SEX_OPTIONS = [
  { value: "female", label: "Female" },
  { value: "male", label: "Male" },
  { value: "other", label: "Other" },
];

export const EMPTY_PROFILE = { age: "", sex: "", height_cm: "", weight_kg: "" };

// Mirrors the backend ProfileRequest rules. Returns an error message
// or "" and the numeric profile ready to send.
export function parseProfile(form) {
  const age = Number(form.age);
  const height = Number(form.height_cm);
  const weight = Number(form.weight_kg);

  if (form.age === "" || !Number.isInteger(age) || age < 0 || age > 120) {
    return { error: "Age must be a whole number between 0 and 120." };
  }
  if (!SEX_OPTIONS.some((option) => option.value === form.sex)) {
    return { error: "Please select your sex." };
  }
  if (form.height_cm === "" || !(height >= 40 && height <= 250)) {
    return { error: "Height must be between 40 and 250 cm." };
  }
  if (form.weight_kg === "" || !(weight >= 2 && weight <= 350)) {
    return { error: "Weight must be between 2 and 350 kg." };
  }
  const bmi = weight / (height / 100) ** 2;
  if (bmi < 7 || bmi > 100) {
    return { error: "Please check your height (cm) and weight (kg)." };
  }

  return {
    error: "",
    profile: { age, sex: form.sex, height_cm: height, weight_kg: weight },
  };
}

export function profileToForm(user) {
  return {
    age: user?.age ?? "",
    sex: user?.sex ?? "",
    height_cm: user?.height_cm ?? "",
    weight_kg: user?.weight_kg ?? "",
  };
}

export function formatSex(value) {
  return SEX_OPTIONS.find((option) => option.value === value)?.label || "–";
}
