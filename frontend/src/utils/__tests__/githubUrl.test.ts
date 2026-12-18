import { describe, it, expect } from "vitest";
import { validateGithubUrl } from "../githubUrl";

describe("validateGithubUrl utility", () => {
  it("validates standard https GitHub repository URLs", () => {
    const res = validateGithubUrl("https://github.com/tiangolo/fastapi");
    expect(res.isValid).toBe(true);
    expect(res.repoId).toBe("tiangolo/fastapi");
    expect(res.canonicalUrl).toBe("https://github.com/tiangolo/fastapi");
    expect(res.owner).toBe("tiangolo");
    expect(res.repo).toBe("fastapi");
  });

  it("handles URLs with trailing slashes and .git extensions", () => {
    const res = validateGithubUrl("https://github.com/pallets/flask.git/");
    expect(res.isValid).toBe(true);
    expect(res.repoId).toBe("pallets/flask");
    expect(res.canonicalUrl).toBe("https://github.com/pallets/flask");
  });

  it("handles URLs without protocol (auto-prepends https)", () => {
    const res = validateGithubUrl("github.com/octocat/hello-world");
    expect(res.isValid).toBe(true);
    expect(res.repoId).toBe("octocat/hello-world");
    expect(res.canonicalUrl).toBe("https://github.com/octocat/hello-world");
  });

  it("handles http protocol", () => {
    const res = validateGithubUrl("http://github.com/facebook/react");
    expect(res.isValid).toBe(true);
    expect(res.repoId).toBe("facebook/react");
  });

  it("rejects empty or whitespace-only inputs", () => {
    expect(validateGithubUrl("").isValid).toBe(false);
    expect(validateGithubUrl("   ").isValid).toBe(false);
  });

  it("rejects non-GitHub domains", () => {
    const res = validateGithubUrl("https://gitlab.com/owner/repo");
    expect(res.isValid).toBe(false);
    expect(res.error).toContain("Only public GitHub repositories");
  });

  it("rejects URLs missing the repository name", () => {
    const res = validateGithubUrl("https://github.com/owner");
    expect(res.isValid).toBe(false);
    expect(res.error).toContain("both the repository owner and repository name");
  });

  it("rejects deep file or branch paths", () => {
    const res = validateGithubUrl("https://github.com/owner/repo/tree/main/src");
    expect(res.isValid).toBe(false);
    expect(res.error).toContain("root repository URL, not a subfolder");
  });

  it("rejects malformed URLs", () => {
    const res = validateGithubUrl("not a valid url at all");
    expect(res.isValid).toBe(false);
  });
});

