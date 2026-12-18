/**
 * GitHub repository URL validation and normalization utilities.
 */

export interface GithubUrlValidationResult {
  isValid: boolean;
  error?: string;
  repoId?: string; // Canonical "owner/repo" in lowercase
  canonicalUrl?: string; // Standardized "https://github.com/owner/repo"
  owner?: string;
  repo?: string;
}

/**
 * Validate and parse a GitHub repository URL.
 * Supports public GitHub URLs in formats:
 * - https://github.com/owner/repo
 * - http://github.com/owner/repo
 * - https://github.com/owner/repo.git
 * - github.com/owner/repo
 */
export function validateGithubUrl(rawUrl: string): GithubUrlValidationResult {
  if (!rawUrl || typeof rawUrl !== "string") {
    return { isValid: false, error: "Please enter a GitHub repository URL." };
  }

  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return { isValid: false, error: "Please enter a GitHub repository URL." };
  }

  // Prepend https:// if user entered github.com/...
  let urlToParse = trimmed;
  if (!/^https?:\/\//i.test(urlToParse)) {
    if (/^(www\.)?github\.com\//i.test(urlToParse)) {
      urlToParse = `https://${urlToParse}`;
    } else {
      return {
        isValid: false,
        error: "URL must be a public GitHub repository (e.g. https://github.com/owner/repo).",
      };
    }
  }

  let parsed: URL;
  try {
    parsed = new URL(urlToParse);
  } catch {
    return {
      isValid: false,
      error: "Malformed URL. Please enter a valid URL.",
    };
  }

  const host = parsed.hostname.toLowerCase();
  if (host !== "github.com" && host !== "www.github.com") {
    return {
      isValid: false,
      error: "Only public GitHub repositories (github.com) are currently supported.",
    };
  }

  // Split pathname, filtering out empty segments
  const pathParts = parsed.pathname.split("/").filter(Boolean);

  if (pathParts.length < 2) {
    return {
      isValid: false,
      error:
        "URL must include both the repository owner and repository name (e.g. https://github.com/owner/repo).",
    };
  }

  // Detect subpaths like /tree/main, /blob/master, /pulls, etc.
  if (pathParts.length > 2) {
    return {
      isValid: false,
      error:
        "Please provide the root repository URL, not a subfolder, branch, or file path.",
    };
  }

  const [ownerPart, repoPart] = pathParts;
  // Strip trailing .git if present
  const cleanRepoPart = repoPart.replace(/\.git$/i, "");

  if (!cleanRepoPart) {
    return {
      isValid: false,
      error: "Repository name cannot be empty.",
    };
  }

  // GitHub username and repo naming rules
  const ownerRegex = /^[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?$/;
  const repoRegex = /^[a-zA-Z0-9_.-]+$/;

  if (!ownerRegex.test(ownerPart) || !repoRegex.test(cleanRepoPart)) {
    return {
      isValid: false,
      error: "Invalid repository owner or name format.",
    };
  }

  const repoId = `${ownerPart.toLowerCase()}/${cleanRepoPart.toLowerCase()}`;
  const canonicalUrl = `https://github.com/${ownerPart}/${cleanRepoPart}`;

  return {
    isValid: true,
    repoId,
    canonicalUrl,
    owner: ownerPart,
    repo: cleanRepoPart,
  };
}

