/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        background: {
          DEFAULT: "var(--bg-main)",
          subtle: "var(--bg-subtle)",
          card: "var(--bg-card)",
          elevated: "var(--bg-elevated)",
        },
        border: {
          subtle: "var(--border-subtle)",
          DEFAULT: "var(--border-default)",
          strong: "var(--border-strong)",
        },
        primary: {
          DEFAULT: "#6366F1", // Indigo 500
          hover: "#4F46E5",   // Indigo 600
          subtle: "rgba(99, 102, 241, 0.12)",
          foreground: "#FFFFFF",
        },
        accent: {
          DEFAULT: "#818CF8", // Indigo 400
          subtle: "rgba(129, 140, 248, 0.12)",
        },
        success: {
          DEFAULT: "#10B981", // Emerald 500
          subtle: "rgba(16, 185, 129, 0.12)",
          foreground: "#D1FAE5",
        },
        warning: {
          DEFAULT: "#F59E0B", // Amber 500
          subtle: "rgba(245, 158, 11, 0.12)",
          foreground: "#FEF3C7",
        },
        danger: {
          DEFAULT: "#EF4444", // Red 500
          subtle: "rgba(239, 68, 68, 0.12)",
          foreground: "#FEE2E2",
        },
        surface: {
          50: "#F8FAFC",
          100: "#F1F5F9",
          200: "#E2E8F0",
          300: "#CBD5E1",
          400: "#94A3B8",
          500: "#64748B",
          600: "#475569",
          700: "#334155",
          800: "#1E293B",
          900: "#0F172A",
          950: "#090D16",
        },
      },
      fontFamily: {
        sans: [
          "Inter",
          "-apple-system",
          "BlinkMacSystemFont",
          "Segoe UI",
          "Roboto",
          "sans-serif",
        ],
        mono: [
          "JetBrains Mono",
          "Fira Code",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "monospace",
        ],
      },
      borderRadius: {
        sm: "0.25rem",
        DEFAULT: "0.375rem",
        md: "0.5rem",
        lg: "0.75rem",
        xl: "1rem",
      },
      boxShadow: {
        subtle: "0 1px 2px 0 rgba(0, 0, 0, 0.25)",
        card: "0 4px 6px -1px rgba(0, 0, 0, 0.3), 0 2px 4px -2px rgba(0, 0, 0, 0.25)",
        elevated: "0 10px 15px -3px rgba(0, 0, 0, 0.4), 0 4px 6px -4px rgba(0, 0, 0, 0.3)",
      },
    },
  },
  plugins: [],
};

